"""From dcm2niix outputs to a BIDS session: classification, naming, sidecars, noise volumes.

Every converted series is examined; each gets a decision (a BIDS name or a reason for
leaving it out) that is written to ``sub-X_ses-Y_conversion.tsv``. All dcm2niix outputs
are also kept under ``sourcedata/dcm2niix/sub-X/ses-Y/`` so nothing is lost when a
heuristic is wrong; a YAML config can then override any decision by SeriesNumber.
"""

from __future__ import annotations

import json
import os
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import __version__
from .niftiutil import (
    ImageInfo,
    acquisition_midpoint,
    image_info,
    pe_dir_label,
    pe_world_vector,
    same_grid,
    split_volumes,
    times_follow_series,
    trailing_noise_volumes,
)

__all__ = [
    "IngestConfig",
    "Series",
    "Decision",
    "load_series",
    "classify",
    "build_session",
    "publish_bids",
    "task_label_from_description",
]

BIDS_VERSION = "1.10.0"
_LABEL_RE = re.compile(r"^[A-Za-z0-9]+$")


# --------------------------------------------------------------------------- config
@dataclass
class IngestConfig:
    """Classification settings; every field can be set in the YAML config under 'ingest'."""

    min_bold_volumes: int = 20
    # Regexes that force an EPI series to be a field-map EPI whatever its length. Empty by
    # default: length alone separates the short reverse-PE/calibration scans from BOLD runs,
    # and name hints collide with task names (a 'wedge_reverse' retinotopy run is BOLD).
    fmap_hints: list = field(default_factory=list)
    skip: list = field(default_factory=lambda: [r"localizer", r"scout", r"aahead", r"survey"])
    tasks: dict = field(default_factory=dict)    # regex on SeriesDescription -> task label
    default_task: str | None = None              # task label of BOLD runs no rule matched
    series: dict = field(default_factory=dict)   # SeriesNumber -> "skip" | {role:, task:, ...}
    # an EPI series shorter than this fraction of a series with the same name and phase
    # encoding is an aborted run (e.g. 24 of 198 volumes) and is left out
    aborted_fraction: float = 0.5
    noise_ratio: float = 0.3
    max_noise_volumes: int = 4
    dataset_name: str = "dofmricnap BIDS dataset"

    @classmethod
    def from_dict(cls, d: dict | None) -> "IngestConfig":
        d = dict(d or {})
        known = {f for f in cls.__dataclass_fields__}
        if unknown := set(d) - known:
            raise ValueError(f"unknown 'ingest' settings: {sorted(unknown)}")
        cfg = cls(**d)
        cfg.series = {int(k): v for k, v in (cfg.series or {}).items()}
        for label in list(cfg.tasks.values()) + ([cfg.default_task] if cfg.default_task else []):
            if not _LABEL_RE.match(str(label)):
                raise ValueError(f"task label {label!r} must be letters and digits only")
        return cfg


# --------------------------------------------------------------------------- series
@dataclass
class Series:
    nifti: Path
    sidecar: Path
    meta: dict
    info: ImageInfo
    source: str            # XNAT scan label of the DICOM folder (for the log)
    bval: Path | None = None

    @property
    def series_number(self) -> int:
        try:
            return int(self.meta.get("SeriesNumber"))
        except (TypeError, ValueError):
            return 10**6

    @property
    def description(self) -> str:
        return str(self.meta.get("SeriesDescription") or self.meta.get("ProtocolName") or "")

    @property
    def protocol(self) -> str:
        return str(self.meta.get("ProtocolName") or "")

    @property
    def image_type(self) -> list[str]:
        it = self.meta.get("ImageType") or []
        if isinstance(it, str):
            it = re.split(r"[\\/ ]+", it)
        return [str(x).upper() for x in it]

    @property
    def pe_dir(self) -> str | None:
        v = self.meta.get("PhaseEncodingDirection")
        return v if v in {"i", "j", "k", "i-", "j-", "k-"} else None

    @property
    def echo_number(self) -> int | None:
        try:
            return int(self.meta["EchoNumber"])
        except (KeyError, TypeError, ValueError):
            return None

    @property
    def is_epi(self) -> bool:
        seq = str(self.meta.get("ScanningSequence", "")).upper()
        name = str(self.meta.get("SequenceName", "")).lower()
        details = str(self.meta.get("PulseSequenceDetails", "")).lower()
        return "EP" in re.split(r"[\\/_ ]+", seq) or "ep" in name.lstrip("*")[:4] or "ep2d" in details

    @property
    def is_phase(self) -> bool:
        it = self.image_type
        return "P" in it or "PHASE" in it or self.nifti.name.endswith(("_ph.nii.gz", "_ph.nii"))

    @property
    def is_scanner_product(self) -> bool:
        """Images computed by the scanner from other series (MoCo, MPR, means, t-maps)."""
        return bool({"MOCO", "MPR", "MEAN", "TTEST", "PROJECTION IMAGE", "MIP", "STDDEV"}
                    & set(self.image_type))

    @property
    def is_derived(self) -> bool:
        return "DERIVED" in self.image_type or self.is_scanner_product

    @property
    def is_sbref(self) -> bool:
        return bool(re.search(r"sbref$", self.description, re.I)) or "SBREF" in self.image_type

    def mp2rage_part(self) -> str | None:
        """'inv-1' / 'inv-2' / 'UNIT1' for MP2RAGE series (named mp2rage or mp2r_...)."""
        text = f"{self.description} {self.protocol}".lower()
        if "mp2r" not in text:
            return None
        if re.search(r"inv.?1", text):
            return "inv-1"
        if re.search(r"inv.?2", text):
            return "inv-2"
        if re.search(r"(^|[^a-z])uni", text) or "UNI" in self.image_type:
            return "UNIT1"
        return None

    @property
    def is_nd_twin(self) -> bool:
        """Siemens saves gradient-nonlinearity-uncorrected twins as '<name>_ND'."""
        return bool(re.search(r"(^|_)nd$", self.description.strip().lower()))

    @property
    def t_mid(self) -> float | None:
        """Seconds since midnight of the scan's middle (AcquisitionTime + half its duration)."""
        return acquisition_midpoint(self.meta, self.info.n_vols,
                                    self.meta.get("RepetitionTime") or self.info.tr)

    def acq_time(self) -> str:
        dt = self.meta.get("AcquisitionDateTime")
        if dt:
            return str(dt)[:19]
        return "n/a"


def _sidecar_for(nifti: Path) -> Path:
    name = nifti.name
    stem = name[:-7] if name.endswith(".nii.gz") else name[:-4]
    return nifti.with_name(stem + ".json")


def load_series(conversion_dirs: list[str | os.PathLike], sources: list[str] | None = None) -> list[Series]:
    """Every NIfTI (with its JSON sidecar) in the dcm2niix output folders."""
    out = []
    for i, d in enumerate(conversion_dirs):
        d = Path(d)
        for nii in sorted(list(d.glob("*.nii.gz")) + list(d.glob("*.nii"))):
            js = _sidecar_for(nii)
            if not js.exists():
                continue  # dcm2niix always writes a sidecar with -b y; skip strays
            with open(js) as f:
                meta = json.load(f)
            stem = js.with_suffix("")
            bval = stem.with_suffix(".bval")
            out.append(
                Series(
                    nifti=nii,
                    sidecar=js,
                    meta=meta,
                    info=image_info(nii),
                    source=(sources[i] if sources else d.name),
                    bval=bval if bval.exists() else None,
                )
            )
    out.sort(key=lambda s: (s.series_number, s.echo_number or 0, s.is_phase, s.nifti.name))
    return out


# --------------------------------------------------------------------------- labels
_SEQ_WORDS = {
    "cmrr", "mbep2d", "ep2d", "epfid", "epfid2d", "bold", "fmri", "func", "functional", "mb",
    "sms", "epi", "ge", "se", "gre", "iso", "ipat", "grappa", "ap", "pa", "lr", "rl", "hf", "fh",
    "si", "is", "sbref", "nordic", "norf", "physio", "moco", "ref", "series", "task", "run",
    "fov", "pf", "hires", "highres", "7t", "3t", "cnap", "x", "nih",
}
_NOISE_TOKENS = [
    r"^\d+$", r"^\d+(p\d+)?(mm|iso)?$", r"^mb\d+$", r"^p\d+$", r"^r\d+$", r"^run\d*$",
    r"^(tr|te)\d+", r"^\d+x\d+(x\d+)?$", r"^v\d+$", r"^s\d+$", r"^\d+(p\d+)?iso$", r"^iso\d+",
    r"^ipat\d*$", r"^grappa\d*$", r"^sms\d*$", r"^af\d+$", r"^pf\d*$", r"^\d+(p\d+)?$",
]


def task_label_from_description(description: str) -> str:
    """'cmrr_mbep2d_bold_0p8iso_retinotopy_AP' -> 'retinotopy' (letters/digits only)."""
    tokens = [t for t in re.split(r"[^A-Za-z0-9]+", description) if t]
    keep = []
    for t in tokens:
        low = t.lower()
        if low in _SEQ_WORDS or any(re.match(p, low) for p in _NOISE_TOKENS):
            continue
        keep.append(low)
    return "".join(keep) or "task"


def _matches_any(patterns: list[str], *texts: str) -> bool:
    return any(re.search(p, t, re.I) for p in patterns for t in texts if t)


# --------------------------------------------------------------------------- decisions
@dataclass
class Decision:
    series: Series
    role: str                      # bold sbref phase fmap T1w T2w MP2RAGE UNIT1 dwi skip
    reason: str = ""
    entities: dict = field(default_factory=dict)
    noise_volumes: int = 0
    noise_details: dict = field(default_factory=dict)
    sidecar_extra: dict = field(default_factory=dict)

    @property
    def datatype(self) -> str | None:
        return {
            "bold": "func", "sbref": "func", "phase": "func", "fmap": "fmap",
            "T1w": "anat", "T2w": "anat", "MP2RAGE": "anat", "UNIT1": "anat", "dwi": "dwi",
        }.get(self.role)

    @property
    def suffix(self) -> str | None:
        return {
            "bold": "bold", "sbref": "sbref", "phase": "bold", "fmap": "epi", "T1w": "T1w",
            "T2w": "T2w", "MP2RAGE": "MP2RAGE", "UNIT1": "UNIT1", "dwi": "dwi",
        }.get(self.role)

    def bids_stem(self, subject: str, session: str) -> str | None:
        if self.datatype is None:
            return None
        order = ["task", "acq", "rec", "dir", "run", "echo", "inv", "part"]
        parts = [f"sub-{subject}", f"ses-{session}"]
        for key in order:
            if key in self.entities and self.entities[key] not in (None, ""):
                parts.append(f"{key}-{self.entities[key]}")
        return "_".join(parts) + f"_{self.suffix}"

    def relpath(self, subject: str, session: str) -> str | None:
        stem = self.bids_stem(subject, session)
        return None if stem is None else f"{self.datatype}/{stem}.nii.gz"


def _override(s: Series, cfg: IngestConfig) -> Decision | None:
    rule = cfg.series.get(s.series_number)
    if rule is None:
        return None
    if rule == "skip":
        return Decision(s, "skip", "skipped by config (series override)")
    if isinstance(rule, dict) and "role" in rule:
        ent = {k: v for k, v in rule.items() if k in {"task", "acq", "dir", "run", "echo"}}
        return Decision(s, str(rule["role"]), "role set by config (series override)", ent)
    raise ValueError(f"bad series override for {s.series_number}: {rule!r}")


def classify(series: list[Series], cfg: IngestConfig) -> list[Decision]:
    """Decide the role of every series (first pass; names are assigned afterwards)."""
    decisions = []
    for s in series:
        if (d := _override(s, cfg)) is not None:
            decisions.append(d)
            continue
        desc, prot = s.description, s.protocol
        task_rule = next((lbl for pat, lbl in cfg.tasks.items() if re.search(pat, desc)), None)
        if s.bval is not None:
            decisions.append(Decision(s, "dwi", "diffusion (bval file)"))
        elif s.is_epi:
            # (skip patterns such as 'localizer' are not applied to EPI: an 'MT_localizer'
            # BOLD run is data, the scanner's localizer is a GRE series)
            if s.is_scanner_product:
                decisions.append(Decision(s, "skip", "scanner-derived image (MoCo/mean/t-map)"))
            elif s.is_sbref and s.is_phase:
                decisions.append(Decision(s, "skip", "phase image of an SBRef"))
            elif s.is_sbref:
                decisions.append(Decision(s, "sbref", "single-band reference"))
            elif s.is_phase:
                decisions.append(Decision(s, "phase", "EPI phase image"))
            elif _matches_any(cfg.fmap_hints, desc, prot):
                if s.pe_dir is None:
                    decisions.append(Decision(s, "skip", "field-map EPI without PhaseEncodingDirection"))
                else:
                    decisions.append(Decision(s, "fmap", "field-map name (config fmap_hints)"))
            elif s.info.n_vols >= cfg.min_bold_volumes:
                ent = {"task": task_rule} if task_rule is not None else {}
                why = "task rule in config" if task_rule is not None else f"EPI with {s.info.n_vols} volumes"
                decisions.append(Decision(s, "bold", why, ent))
            elif s.pe_dir is None:
                decisions.append(Decision(s, "skip", "short EPI without PhaseEncodingDirection"))
            else:
                decisions.append(Decision(
                    s, "fmap", f"short EPI ({s.info.n_vols} volumes < {cfg.min_bold_volumes})"))
        elif _matches_any(cfg.skip, desc, prot):
            decisions.append(Decision(s, "skip", "localizer/scout"))
        elif part := s.mp2rage_part():
            role = "UNIT1" if part == "UNIT1" else "MP2RAGE"
            ent = {} if role == "UNIT1" else {"inv": part.split("-")[1]}
            if s.is_nd_twin:
                ent["rec"] = "nd"
            why = "MP2RAGE part" + (" (gradient-distortion uncorrected twin)" if s.is_nd_twin else "")
            decisions.append(Decision(s, role, why, ent))
        elif s.is_derived:
            decisions.append(Decision(s, "skip", "derived image (ImageType)"))
        elif len(s.info.shape) == 3 or s.info.n_vols == 1:
            seqname = str(s.meta.get("SequenceName", "")).lower()
            text = f"{desc} {prot}".lower()
            ent = {"rec": "nd"} if s.is_nd_twin else {}
            if re.search(r"(?<![a-z0-9])(b1|rfmap|sa2rage|swi|flip)|t2.?star|t2\*|field.?map|gre_field",
                         f"{text} {seqname}"):
                decisions.append(Decision(s, "skip", "not recognised (B1/T2*/SWI/field map)"))
            elif "tfl" in seqname or re.search(r"mprage|t1w|t1_|_t1\b|^t1", text):
                decisions.append(Decision(s, "T1w", "T1-weighted (MPRAGE/tfl)", ent))
            elif re.search(r"t2w|t2_spc|spc_t2|t2_tse|tse_t2|^t2", text):
                decisions.append(Decision(s, "T2w", "T2-weighted", ent))
            else:
                decisions.append(Decision(s, "skip", "not recognised"))
        else:
            decisions.append(Decision(s, "skip", "not recognised"))
    _mark_aborted_runs(decisions, cfg)
    _assign_entities(decisions, cfg)
    return decisions


def _mark_aborted_runs(decisions: list[Decision], cfg: IngestConfig) -> None:
    """Leave out EPI series much shorter than a series with the same name and the same
    phase encoding (a false start, re-acquired): e.g. 'Run01' with 24 of 198 volumes.
    A reverse-PE scan with the BOLD's name but the opposite polarity is not affected."""
    groups: dict[tuple, list[Decision]] = {}
    for d in decisions:
        if d.role not in ("bold", "fmap") or d.series.pe_dir is None \
                or d.reason.startswith("role set by config"):
            continue
        v = pe_world_vector(d.series.pe_dir, d.series.info.affine)
        key = (_base_description(d.series.description).lower(), tuple(int(x) for x in np.round(v)))
        groups.setdefault(key, []).append(d)
    for ds in groups.values():
        longest = max(x.series.info.n_vols for x in ds)
        for d in ds:
            n = d.series.info.n_vols
            if n < cfg.aborted_fraction * longest:
                d.role = "skip"
                d.reason = (f"aborted run ({n} of {longest} volumes of a series with the same "
                            "name and phase encoding)")


def _base_description(desc: str) -> str:
    return re.sub(r"[_ ]*sbref$", "", desc, flags=re.I).strip()


def _assign_entities(decisions: list[Decision], cfg: IngestConfig | None = None) -> None:
    """Task labels, run numbers, SBRef/phase links, dir labels, echo entities."""
    default_task = cfg.default_task if cfg is not None else None
    bolds = [d for d in decisions if d.role == "bold"]
    for d in bolds:
        d.entities.setdefault("task", default_task or task_label_from_description(d.series.description))
    # runs per task, in SeriesNumber order (echoes of one series share the run)
    by_task: dict[str, list[Decision]] = {}
    for d in bolds:
        by_task.setdefault(d.entities["task"], []).append(d)
    for task, ds in by_task.items():
        numbers = sorted({d.series.series_number for d in ds})
        for d in ds:
            d.entities.setdefault("run", f"{numbers.index(d.series.series_number) + 1:02d}")
    # multi-echo: echo entity when one series produced several echoes
    for role in ("bold", "fmap"):
        groups: dict[int, list[Decision]] = {}
        for d in decisions:
            if d.role == role:
                groups.setdefault(d.series.series_number, []).append(d)
        for ds in groups.values():
            if len(ds) > 1 and all(x.series.echo_number for x in ds):
                for x in ds:
                    x.entities["echo"] = str(x.series.echo_number)
    # SBRef -> the next series with the same base description (phase images skipped); it
    # must be a BOLD run (another SBRef first means this SBRef's run was aborted)
    ordered = sorted(decisions, key=lambda x: (x.series.series_number, x.series.nifti.name))
    for d in decisions:
        if d.role != "sbref":
            continue
        base = _base_description(d.series.description)
        later = [x for x in ordered if x.series.series_number > d.series.series_number
                 and x.role != "phase" and x is not d
                 and _base_description(x.series.description) == base]
        if not later or later[0].role != "bold":
            d.role = "skip"
            d.reason = ("SBRef without a matching BOLD run" if not later else
                        f"SBRef followed by series {later[0].series.series_number} "
                        f"({later[0].role}), not by its BOLD run")
            continue
        b = later[0]
        d.entities = {k: v for k, v in b.entities.items() if k in {"task", "run", "echo"}}
        d.reason = f"SBRef of series {b.series.series_number}"
    # phase -> its magnitude BOLD (same SeriesNumber, or the one before it)
    for d in decisions:
        if d.role != "phase":
            continue
        cands = [b for b in bolds if b.series.series_number in (d.series.series_number,
                                                                d.series.series_number - 1)
                 and _base_description(b.series.description) == _base_description(d.series.description)]
        if not cands:
            d.role, d.reason = "skip", "phase image without a matching magnitude BOLD"
            continue
        b = max(cands, key=lambda b: b.series.series_number)
        d.entities = {k: v for k, v in b.entities.items() if k in {"task", "run", "echo"}}
        d.entities["part"] = "phase"
        b.entities["part"] = "mag"
        d.reason = f"phase of series {b.series.series_number}"
    # field-map EPIs: dir label from the phase-encoding vector; run per dir label
    fmaps = [d for d in decisions if d.role == "fmap"]
    for d in fmaps:
        if "dir" in d.entities:
            continue
        if d.series.pe_dir is None:
            raise ValueError(
                f"series {d.series.series_number} ({d.series.description!r}) is a field-map EPI "
                "without PhaseEncodingDirection in its sidecar; set 'dir' in the config override"
            )
        d.entities["dir"] = pe_dir_label(d.series.pe_dir, d.series.info.affine)
    by_dir: dict[str, list[int]] = {}
    for d in fmaps:
        by_dir.setdefault(d.entities["dir"], [])
        if d.series.series_number not in by_dir[d.entities["dir"]]:
            by_dir[d.entities["dir"]].append(d.series.series_number)
    for d in fmaps:
        nums = sorted(by_dir[d.entities["dir"]])
        d.entities.setdefault("run", f"{nums.index(d.series.series_number) + 1:02d}")
    # anatomical runs when repeated (an _ND twin differs by its rec entity, not by run)
    groups_anat: dict[tuple, list[Decision]] = {}
    for d in decisions:
        if d.role in ("T1w", "T2w", "UNIT1", "MP2RAGE"):
            key = (d.role, d.entities.get("inv"), d.entities.get("rec"))
            groups_anat.setdefault(key, []).append(d)
    for ds in groups_anat.values():
        if len(ds) > 1:
            for i, d in enumerate(ds):
                d.entities.setdefault("run", f"{i + 1:02d}")
    # duplicate names would overwrite each other: leave the later ones out
    seen = {}
    for d in decisions:
        if d.datatype is None:
            continue
        key = d.relpath("X", "Y")
        if key in seen:
            d.role, d.reason = "skip", f"same BIDS name as series {seen[key]}"
        else:
            seen[key] = d.series.series_number


# --------------------------------------------------------------------------- writing
def _fmap_groups(decisions: list[Decision], prefix: str = "") -> dict[int, str]:
    """B0FieldIdentifier per fmap series: opposite-polarity neighbours on one grid pair up.

    Identifiers carry ``prefix`` (the session) because BIDS wants them unique within a
    participant's tree."""
    fmaps = sorted({d.series.series_number: d for d in decisions if d.role == "fmap"}.values(),
                   key=lambda d: d.series.series_number)
    ident, used, k = {}, set(), 0
    for i, d in enumerate(fmaps):
        if d.series.series_number in used:
            continue
        k += 1
        ident[d.series.series_number] = f"{prefix}pepolar{k:02d}"
        used.add(d.series.series_number)
        if i + 1 < len(fmaps):
            e = fmaps[i + 1]
            if d.series.pe_dir is None or e.series.pe_dir is None:
                continue
            v1 = pe_world_vector(d.series.pe_dir, d.series.info.affine)
            v2 = pe_world_vector(e.series.pe_dir, e.series.info.affine)
            if float(v1 @ v2) < -0.9 and same_grid(d.series.info, e.series.info):
                ident[e.series.series_number] = ident[d.series.series_number]
                used.add(e.series.series_number)
    return ident


def _write_json(path: Path, data: dict) -> None:
    with open(path, "w") as f:
        json.dump(data, f, indent=2, sort_keys=False, default=str)
        f.write("\n")


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def build_session(
    conversion_dirs: list[str | os.PathLike],
    out_root: str | os.PathLike,
    subject: str,
    session: str,
    cfg: IngestConfig | None = None,
    sources: list[str] | None = None,
    conversion_notes: list[str] | None = None,
) -> dict:
    """Write a one-session BIDS dataset into ``out_root`` (which must not exist yet).

    Returns a summary dict (also written as JSON beside the conversion table).
    """
    cfg = cfg or IngestConfig()
    for lbl, what in ((subject, "subject"), (session, "session")):
        if not _LABEL_RE.match(lbl):
            raise ValueError(f"BIDS {what} label {lbl!r} must be letters and digits only")
    out_root = Path(out_root)
    if out_root.exists():
        raise FileExistsError(out_root)
    ses_dir = out_root / f"sub-{subject}" / f"ses-{session}"
    ses_dir.mkdir(parents=True)

    series = load_series(conversion_dirs, sources)
    decisions = classify(series, cfg)

    # trailing RF-off noise volumes, detected per EPI run; phase runs follow their magnitude
    for d in decisions:
        if d.role in ("bold", "fmap") and d.series.info.n_vols > 1:
            d.noise_volumes, d.noise_details = trailing_noise_volumes(
                d.series.nifti, max_noise=cfg.max_noise_volumes, ratio=cfg.noise_ratio
            )
    for d in decisions:
        if d.role == "phase":
            key = {k: d.entities.get(k) for k in ("task", "run", "echo")}
            mag = next((b for b in decisions if b.role == "bold"
                        and {k: b.entities.get(k) for k in ("task", "run", "echo")} == key), None)
            d.noise_volumes = mag.noise_volumes if mag else 0

    groups = _fmap_groups(decisions, prefix=f"ses{session}")
    bold_decisions = [d for d in decisions if d.role == "bold" and d.entities.get("part") != "phase"]
    fmap_by_series = {d.series.series_number: d for d in decisions if d.role == "fmap"}

    def _polarity(a: Decision, b: Decision) -> int:
        """+1 same phase-encoding direction, -1 opposite, 0 another axis or unknown."""
        if a.series.pe_dir is None or b.series.pe_dir is None:
            return 0
        d = float(pe_world_vector(a.series.pe_dir, a.series.info.affine)
                  @ pe_world_vector(b.series.pe_dir, b.series.info.affine))
        return 1 if d > 0.9 else -1 if d < -0.9 else 0

    def _compatible(a: Decision, b: Decision) -> bool:
        return _polarity(a, b) != 0

    # IntendedFor: every BOLD run whose phase-encoding axis matches the fmap's
    def _intended(fm: Decision) -> list[str]:
        if fm.series.pe_dir is None:
            return [f"ses-{session}/{b.relpath(subject, session)}" for b in bold_decisions]
        return [f"ses-{session}/{b.relpath(subject, session)}" for b in bold_decisions
                if _compatible(fm, b)]

    # A group of two opposite-polarity scans estimates a field by itself. A group of one scan
    # (a lone reverse-PE scan) needs a BOLD run of the opposite polarity: the nearest such
    # run in time (lowest echo first; between two equally near runs the one after the scan, as
    # plan.py pairs it with sdc_fields nearest) also gets the group's B0FieldIdentifier. Every
    # BOLD run gets B0FieldSource = the nearest group that can be estimated for it.
    members: dict[str, list[int]] = {}
    for sn, gid in sorted(groups.items()):
        members.setdefault(gid, []).append(sn)
    # "nearest" in time: the middles of the scans, from their AcquisitionTime when every BOLD run
    # and field-map scan has one (and the times follow the series numbers), else series numbers
    by_time = times_follow_series(
        [(d.series.series_number, d.series.t_mid) for d in bold_decisions + list(fmap_by_series.values())])

    def distance(a: Series, b: Series) -> float:
        return abs(a.t_mid - b.t_mid) if by_time else abs(a.series_number - b.series_number)

    contributes: dict[int, list[str]] = {}
    for gid in sorted(members):
        if len(members[gid]) != 1:
            continue
        fm = fmap_by_series[members[gid][0]]
        cands = sorted((distance(b.series, fm.series), b.series.echo_number or 0,
                        -b.series.series_number, i)
                       for i, b in enumerate(bold_decisions) if _polarity(b, fm) == -1)
        if cands:
            contributes.setdefault(id(bold_decisions[cands[0][3]]), []).append(gid)
    source_of: dict[int, str] = {}
    for b in bold_decisions:
        usable = []
        for gid in sorted(members):
            scans = [fmap_by_series[sn] for sn in members[gid]]
            if len(scans) == 2 and _compatible(b, scans[0]):
                ok = True
            else:
                ok = len(scans) == 1 and _polarity(b, scans[0]) == -1
            if ok:
                dist = min(distance(f.series, b.series) for f in scans)
                usable.append((dist, gid))
        if usable:
            source_of[id(b)] = min(usable)[1]

    scans_rows, table_rows = [], []
    for d in decisions:
        s = d.series
        rel = d.relpath(subject, session)
        row = {
            "source": s.source,
            "series_number": s.series_number if s.series_number < 10**6 else "n/a",
            "series_description": s.description,
            "file": s.nifti.name,
            "shape": "x".join(str(x) for x in s.info.shape),
            "role": d.role,
            "bids_name": rel or "-",
            "noise_volumes": d.noise_volumes,
            "reason": d.reason,
        }
        table_rows.append(row)
        if rel is None:
            continue
        target = ses_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        meta = dict(s.meta)
        if d.role in ("bold", "phase"):
            meta["TaskName"] = d.entities["task"]
        if d.role == "bold":
            if id(d) in source_of:
                meta["B0FieldSource"] = source_of[id(d)]
            if id(d) in contributes:
                ids = contributes[id(d)]
                meta["B0FieldIdentifier"] = ids[0] if len(ids) == 1 else ids
        if d.role == "fmap":
            meta["IntendedFor"] = _intended(d)
            meta["B0FieldIdentifier"] = groups.get(s.series_number)
        if d.noise_volumes:
            meta["NumberOfTrailingNoiseVolumesRemoved"] = d.noise_volumes
            n_keep = s.info.n_vols - d.noise_volumes
            noise_path = target.with_name(target.name.replace(f"_{d.suffix}.nii.gz", "_noRF.nii.gz"))
            split_volumes(s.nifti, n_keep, target, noise_path)
            noise_meta = dict(s.meta)
            noise_meta["NoiseVolumesOf"] = target.name
            if d.role in ("bold", "phase"):
                noise_meta["TaskName"] = d.entities["task"]
            _write_json(noise_path.with_name(noise_path.name.replace(".nii.gz", ".json")), noise_meta)
            scans_rows.append((noise_path.relative_to(ses_dir).as_posix(), s, "noise"))
        else:
            _link_or_copy(s.nifti, target)
        meta.update(d.sidecar_extra)
        _write_json(target.with_name(target.name.replace(".nii.gz", ".json")), meta)
        if d.role == "dwi" and s.bval is not None:
            for ext in (".bval", ".bvec"):
                src = s.bval.with_suffix(ext)
                if src.exists():
                    _link_or_copy(src, target.with_name(target.name.replace(".nii.gz", ext)))
        scans_rows.append((rel, s, d.role))

    # scans.tsv (BIDS) and the full conversion table (ours)
    with open(ses_dir / f"sub-{subject}_ses-{session}_scans.tsv", "w") as f:
        f.write("filename\tacq_time\tseries_number\tseries_description\tsource\n")
        for rel, s, _ in scans_rows:
            sn = s.series_number if s.series_number < 10**6 else "n/a"
            f.write(f"{rel}\t{s.acq_time()}\t{sn}\t{s.description}\t{s.source}\n")
    table = ses_dir / f"sub-{subject}_ses-{session}_conversion.tsv"
    cols = list(table_rows[0]) if table_rows else ["source", "role", "reason"]
    with open(table, "w") as f:
        f.write("\t".join(cols) + "\n")
        for r in table_rows:
            f.write("\t".join(str(r[c]).replace("\t", " ") for c in cols) + "\n")

    # every dcm2niix output, untouched
    raw = out_root / "sourcedata" / "dcm2niix" / f"sub-{subject}" / f"ses-{session}"
    raw.mkdir(parents=True, exist_ok=True)
    used: set[str] = set()
    for d in conversion_dirs:
        name, k = Path(d).name, 1
        while name in used:          # two series folders with one label stay apart
            k += 1
            name = f"{Path(d).name}_{k}"
        used.add(name)
        for p in sorted(Path(d).iterdir()):
            if p.is_file():
                _link_or_copy(p, raw / name / p.name)
    if conversion_notes:
        (raw / "dcm2niix_failures.txt").write_text("\n".join(conversion_notes) + "\n")

    versions = sorted({str(s.meta.get("ConversionSoftwareVersion")) for s in series
                       if s.meta.get("ConversionSoftwareVersion")})
    _write_json(out_root / "dataset_description.json", {
        "Name": cfg.dataset_name,
        "BIDSVersion": BIDS_VERSION,
        "DatasetType": "raw",
        "GeneratedBy": [
            {"Name": "dofmricnap", "Version": __version__},
            {"Name": "dcm2niix", "Version": ", ".join(versions) or "unknown"},
        ],
    })
    (out_root / "participants.tsv").write_text(f"participant_id\nsub-{subject}\n")
    (out_root / "README").write_text(
        "BIDS dataset written by dofmricnap from XNAT archives (dcm2niix conversions are kept "
        "under sourcedata/dcm2niix).\n"
    )
    (out_root / ".bidsignore").write_text("*_conversion.tsv\n**/fmap/*_noRF.*\n")

    summary = {
        "subject": subject,
        "session": session,
        "n_series": len(decisions),
        "roles": {r: sum(1 for d in decisions if d.role == r) for r in sorted({d.role for d in decisions})},
        "noise_volumes": {d.relpath(subject, session): d.noise_volumes
                          for d in decisions if d.noise_volumes},
        "noise_details": {d.relpath(subject, session): d.noise_details
                          for d in decisions if d.role in ("bold", "fmap") and d.noise_details},
        "conversion_table": str(table),
    }
    _write_json(ses_dir / f"sub-{subject}_ses-{session}_conversion.json", summary)
    return summary


# --------------------------------------------------------------------------- publishing
def _merge_lines(path: Path, lines: list[str]) -> None:
    have = path.read_text().splitlines() if path.exists() else []
    new = have + [ln for ln in lines if ln not in have]
    path.write_text("\n".join(new) + "\n")


def publish_bids(src_root: str | os.PathLike, bids_root: str | os.PathLike, subject: str,
                 session: str, overwrite: bool = False) -> Path:
    """Copy (hard-link when possible) one session from the work area into a BIDS root.

    The session folder must not exist yet unless ``overwrite``; dataset-level files are
    created when missing and merged (participants.tsv, .bidsignore) otherwise.
    """
    src_root, bids_root = Path(src_root), Path(bids_root)
    rel = Path(f"sub-{subject}") / f"ses-{session}"
    dst = bids_root / rel
    raw_rel = Path("sourcedata") / "dcm2niix" / rel
    if dst.exists():
        if not overwrite:
            raise FileExistsError(f"{dst} exists; use --overwrite to replace it")
        shutil.rmtree(dst)
        if (bids_root / raw_rel).exists():
            shutil.rmtree(bids_root / raw_rel)
    for sub_rel in (rel, raw_rel):
        for p in sorted((src_root / sub_rel).rglob("*")):
            if p.is_file():
                _link_or_copy(p, bids_root / sub_rel / p.relative_to(src_root / sub_rel))
    bids_root.mkdir(parents=True, exist_ok=True)
    if not (bids_root / "dataset_description.json").exists():
        shutil.copy2(src_root / "dataset_description.json", bids_root / "dataset_description.json")
    if not (bids_root / "README").exists():
        shutil.copy2(src_root / "README", bids_root / "README")
    _merge_lines(bids_root / "participants.tsv", ["participant_id", f"sub-{subject}"])
    _merge_lines(bids_root / ".bidsignore", (src_root / ".bidsignore").read_text().splitlines())
    return dst
