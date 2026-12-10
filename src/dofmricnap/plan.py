"""Planning the preprocessing of one BIDS session: runs, reference, TOPUP scheme, checks.

The plan is a JSON-serialisable dict; it is saved with the derivatives so every choice
(which scan paired with which, which readout times) can be checked afterwards.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .niftiutil import image_info, pe_world_vector, same_grid

__all__ = ["PlanError", "PreprocConfig", "plan_session", "readout_time", "PLAN_KEYS", "INTERPOLATIONS",
           "MOTION_CORRECTIONS"]

# the final resampling: bspline5 = a 5th-order B-spline (dofmricnap's own, bspline.py; the
# default since 2026-12-08); the others are FSL applywarp's
# (spline = its cubic B-spline)
INTERPOLATIONS = ("bspline5", "spline", "trilinear", "sinc", "nn")

# the motion step: FLIRT per volume + one combined warp (default), or SPM Realign & Unwarp
# (spm.py, since 2026-12-09)
MOTION_CORRECTIONS = ("flirt", "spm_unwarp")


class PlanError(ValueError):
    """The session cannot be processed as configured; the message says why."""


@dataclass
class PreprocConfig:
    """Preprocessing settings; every field can be set in the YAML config under 'preprocess'."""

    reference_run: str | None = None      # substring of the BOLD file name; default: first run
    reference_method: str = "mean"        # mean | middle | sbref
    reference_volumes: int = 50           # volumes averaged for the 'mean' reference
    sdc: bool = True                      # TOPUP distortion correction
    fmap: str | None = None               # substring selecting the reverse-PE scan
    topup_max_volumes: int = 3            # volumes per field-map scan given to TOPUP
    topup_config: str = "auto"            # auto (b02b0_7T.cnf for 7T data, else the fastest
                                          # stock config for the grid) | a config name | a path
    topup_threads: int = 0                # 0 = automatic (up to 8 if topup has --nthr)
    flirt_cost: str = "corratio"          # per-volume motion estimation
    flirt_search: bool = False            # False: -nosearch (start from identity)
    link_cost: str = "corratio"           # reference -> TOPUP volume (pair scheme)
    interpolation: str = "bspline5"       # final resampling: bspline5 | spline | trilinear | sinc | nn
    jacobian_modulation: bool = True      # multiply by TOPUP's Jacobian (signal pile-up/stretch)
    keep_warps: bool = False              # keep the per-volume combined warps (large)
    readout_tolerance: float = 0.01       # relative difference allowed between readout times
    assume_equal_readout: bool = False    # when sidecars lack readout times
    motion_correction: str = "flirt"      # flirt | spm_unwarp (SPM Realign & Unwarp, all runs
                                          # as one series, TOPUP's field as its static map)
    pe_correction: bool | str | None = None   # per-run phase-encode stretch/shears (pecorr.py),
                                          # fitted to each run's middle block. None/'auto' (the
                                          # default since 2026-12-10): on
                                          # with motion_correction flirt and a BOLD reference
                                          # (mean, middle); off with spm_unwarp (Unwarp models
                                          # the change itself) or an SBRef reference (another
                                          # contrast than the runs' means it is fitted to)
    pe_correction_volumes: int = 21       # volumes in that block
    matlab: str | None = None             # spm_unwarp: MATLAB executable (default: found)
    spm_dir: str | None = None            # spm_unwarp: SPM folder (default: found)
    spm_options: dict | None = None       # spm_unwarp: {'realign'|'unwarp'|'write': {...}}

    def __post_init__(self):
        if self.pe_correction is None or self.pe_correction == "auto":
            self.pe_correction = self.motion_correction == "flirt" and self.reference_method != "sbref"

    @classmethod
    def from_dict(cls, d: dict | None) -> "PreprocConfig":
        d = dict(d or {})
        known = set(cls.__dataclass_fields__)
        if unknown := set(d) - known:
            raise ValueError(f"unknown 'preprocess' settings: {sorted(unknown)}")
        cfg = cls(**d)
        if cfg.reference_method not in ("mean", "middle", "sbref"):
            raise ValueError("reference_method must be mean, middle or sbref")
        if cfg.interpolation not in INTERPOLATIONS:
            raise ValueError(f"interpolation must be one of {', '.join(INTERPOLATIONS)}")
        if cfg.motion_correction not in MOTION_CORRECTIONS:
            raise ValueError(f"motion_correction must be one of {', '.join(MOTION_CORRECTIONS)}")
        if not isinstance(cfg.pe_correction, bool):
            raise ValueError(f"pe_correction must be true, false or auto, not {cfg.pe_correction!r}")
        if cfg.pe_correction and cfg.motion_correction != "flirt":
            raise ValueError("pe_correction works with motion_correction: flirt (SPM's Unwarp "
                             "models the distortion's changes itself)")
        if int(cfg.pe_correction_volumes) < 1:
            raise ValueError("pe_correction_volumes must be at least 1")
        if cfg.motion_correction == "spm_unwarp":
            from .spm import SpmError, spm_options        # validates the options and the kernel
            try:
                spm_options(cfg.spm_options, cfg.interpolation)
            except SpmError as e:
                raise ValueError(str(e)) from None
        elif cfg.spm_options:
            raise ValueError("spm_options are used with motion_correction: spm_unwarp only")
        return cfg

    def as_dict(self) -> dict:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


# settings that change the plan itself (the rest only change later steps)
PLAN_KEYS = ("reference_run", "sdc", "fmap", "readout_tolerance", "assume_equal_readout",
             "motion_correction", "pe_correction")


def readout_time(meta: dict, shape=None) -> float | None:
    """TotalReadoutTime (s) from a BIDS sidecar, else EffectiveEchoSpacing x (N_PE - 1)."""
    t = meta.get("TotalReadoutTime")
    if isinstance(t, (int, float)) and t > 0:
        return float(t)
    es = meta.get("EffectiveEchoSpacing")
    pe = meta.get("PhaseEncodingDirection")
    n = meta.get("ReconMatrixPE")
    if n is None and shape is not None and pe in ("i", "j", "k", "i-", "j-", "k-"):
        n = shape["ijk".index(pe[0])]
    if isinstance(es, (int, float)) and es > 0 and n:
        return float(es) * (int(n) - 1)
    return None


def _entry(path: Path) -> dict:
    js = path.with_name(re.sub(r"\.nii(\.gz)?$", ".json", path.name))
    meta = json.loads(js.read_text()) if js.exists() else {}
    info = image_info(path)
    try:
        sn = int(meta.get("SeriesNumber"))
    except (TypeError, ValueError):
        sn = None
    tr = meta.get("RepetitionTime") or info.tr
    pe = meta.get("PhaseEncodingDirection")
    readout = readout_time(meta, info.shape)
    ok_pe = pe in ("i", "j", "k", "i-", "j-", "k-")
    pe_vox = info.zooms["ijk".index(pe[0])] if ok_pe else None
    n_pe = meta.get("ReconMatrixPE") or (info.shape["ijk".index(pe[0])] if ok_pe else None)
    es = meta.get("EffectiveEchoSpacing")
    if not (isinstance(es, (int, float)) and es > 0) and readout and n_pe and n_pe > 1:
        es = readout / (int(n_pe) - 1)
    seq = re.split(r"[\\/_ ]+", str(meta.get("ScanningSequence", "")).upper())
    te = meta.get("EchoTime")
    b0 = meta.get("MagneticFieldStrength")
    return {
        "path": str(path.resolve()),
        "name": path.name,
        "series_number": sn,
        "pe_dir": pe,
        "readout": readout,
        "field_strength": float(b0) if isinstance(b0, (int, float)) else None,
        # physical displacement per Hz of field: effective echo spacing x PE lines x voxel
        # size along PE (= the field of view's echo-spacing product), in mm
        "mm_per_hz": float(es) * int(n_pe) * pe_vox if es and n_pe and pe_vox else None,
        "echo_time": float(te) if isinstance(te, (int, float)) else None,
        "spin_echo": "SE" in seq or "epse" in str(meta.get("SequenceName", "")).lower(),
        "n_vols": info.n_vols,
        "tr": float(tr) if tr else None,
        "intended_for": meta.get("IntendedFor") or [],
        "b0_identifier": meta.get("B0FieldIdentifier"),
        "_info": info,
    }


def _same_displacement(a: dict, b: dict, tol: float) -> bool:
    """Same distortion in mm per Hz of field (true when unknown: checked elsewhere)."""
    if a["mm_per_hz"] is None or b["mm_per_hz"] is None:
        return True
    return abs(a["mm_per_hz"] - b["mm_per_hz"]) <= tol * a["mm_per_hz"]


def _same_contrast(a: dict, b: dict) -> bool:
    """Both spin echo or both gradient echo, echo times within max(2 ms, 10 %)."""
    if a["spin_echo"] != b["spin_echo"]:
        return False
    ta, tb = a["echo_time"], b["echo_time"]
    return not (ta and tb and abs(ta - tb) > max(0.002, 0.1 * max(ta, tb)))


def _contrast(e: dict) -> str:
    te = f", TE {e['echo_time'] * 1000:.1f} ms" if e["echo_time"] else ""
    return ("spin echo" if e["spin_echo"] else "gradient echo") + te


def _distance(a: dict, b: dict) -> float:
    if a["series_number"] is None or b["series_number"] is None:
        return 0.0
    return abs(a["series_number"] - b["series_number"])


def _bbox(info) -> tuple[np.ndarray, np.ndarray]:
    n = info.grid
    corners = np.array([[i, j, k, 1.0] for i in (-0.5, n[0] - 0.5) for j in (-0.5, n[1] - 0.5)
                        for k in (-0.5, n[2] - 0.5)])
    w = corners @ info.affine.T
    return w[:, :3].min(axis=0), w[:, :3].max(axis=0)


def plan_session(session_dir: str, subject: str, session: str, cfg: PreprocConfig | None = None) -> dict:
    """Inspect a BIDS session folder and decide how to process it."""
    cfg = cfg or PreprocConfig()
    ses = Path(session_dir)
    prefix = f"sub-{subject}_ses-{session}_"
    warnings: list[str] = []

    bolds = []
    for p in sorted((ses / "func").glob(prefix + "*_bold.nii*")):
        if "_part-phase_" in p.name:
            continue
        m = re.search(r"_echo-(\d+)_", p.name)
        if m and m.group(1) != "1":
            warnings.append(f"{p.name}: only the first echo is processed")
            continue
        bolds.append(_entry(p))
    if not bolds:
        raise PlanError(f"no BOLD runs (func/{prefix}*_bold.nii.gz) in {ses}")
    bolds.sort(key=lambda r: (r["series_number"] if r["series_number"] is not None else 10**6, r["name"]))

    if cfg.reference_run:
        hits = [r for r in bolds if cfg.reference_run in r["name"]]
        if len(hits) != 1:
            raise PlanError(f"reference_run {cfg.reference_run!r} matches {len(hits)} BOLD runs")
        ref = hits[0]
    else:
        ref = bolds[0]
    if ref["pe_dir"] is None:
        raise PlanError(f"{ref['name']}: no PhaseEncodingDirection in its sidecar")
    v_ref = pe_world_vector(ref["pe_dir"], ref["_info"].affine)

    for r in bolds:
        if r["n_vols"] < 2:
            raise PlanError(f"{r['name']} has a single volume")
        if r["pe_dir"] is None:
            raise PlanError(f"{r['name']}: no PhaseEncodingDirection in its sidecar")
        v = pe_world_vector(r["pe_dir"], r["_info"].affine)
        if cfg.sdc and float(v @ v_ref) < 0.99:
            raise PlanError(
                f"{r['name']} is phase-encoded differently from the reference run "
                f"{ref['name']}; one TOPUP warp cannot correct both. If it is a reverse-PE "
                "calibration scan, re-ingest with a config override "
                "(ingest: series: {<SeriesNumber>: {role: fmap}}) or a larger min_bold_volumes"
            )
        if cfg.sdc and not _same_displacement(ref, r, cfg.readout_tolerance):
            raise PlanError(
                f"{r['name']} is distorted {r['mm_per_hz']:.5f} mm/Hz, the reference run "
                f"{ref['mm_per_hz']:.5f} mm/Hz (echo spacing x PE lines x voxel size along PE); "
                "one TOPUP warp cannot correct both"
            )
        if cfg.sdc and r["mm_per_hz"] is None and r is not ref:
            warnings.append(f"{r['name']}: no echo spacing/readout time in its sidecar, so its "
                            "distortion could not be checked against the reference run's")
        if not same_grid(r["_info"], ref["_info"]):
            warnings.append(f"{r['name']}: not on the reference run's grid; resampled onto it")
        cols = ref["_info"].affine[:3, :3] / np.linalg.norm(ref["_info"].affine[:3, :3], axis=0)
        if cfg.pe_correction and float(np.max(np.abs(cols.T @ v))) < 0.99:
            # not a reason to stop the session: the run's fit writes the identity and says why
            warnings.append(
                f"{r['name']}: its phase-encode axis is not along a voxel axis of the reference "
                f"run's grid ({ref['name']}); pe_correction is not applied to it")
        if cfg.motion_correction == "spm_unwarp" and r["pe_dir"][0] != "j":
            raise PlanError(
                f"{r['name']} is phase-encoded along {r['pe_dir']}: SPM's Unwarp models "
                "displacement along the image's second (j) axis only (motion_correction: flirt "
                "works with any axis)")
        if cfg.motion_correction == "spm_unwarp" and (
                r["_info"].grid != ref["_info"].grid or float(cols[:, 1] @ (
                    r["_info"].affine[:3, 1] / np.linalg.norm(r["_info"].affine[:3, 1]))) < 0.99):
            raise PlanError(
                f"{r['name']} is not stored like the reference run {ref['name']} (matrix size or "
                "direction of j): SPM's Unwarp writes every run on the first image's matrix and "
                "applies the field along its j (motion_correction: flirt resamples any grid)")

    sbref = ses / "func" / ref["name"].replace("_part-mag_bold.nii", "_bold.nii").replace(
        "_bold.nii", "_sbref.nii")
    sbref_path = str(sbref.resolve()) if sbref.exists() else None
    if cfg.reference_method == "sbref" and sbref_path is None:
        raise PlanError(f"reference_method 'sbref' but {sbref.name} does not exist")
    if cfg.reference_method == "sbref" and cfg.pe_correction:
        warnings.append("pe_correction with an SBRef reference: each run's mean BOLD is fitted to "
                        "the SBRef, whose contrast differs from the BOLD's (untested); check the "
                        "runs' desc-pecorr.json (by default pe_correction is off with an SBRef)")

    scheme, topup = "none", None
    if cfg.sdc:
        all_fmaps = [_entry(p) for p in sorted((ses / "fmap").glob(prefix + "*_epi.nii*"))]
        intended = [f for f in all_fmaps if any(str(x).endswith(ref["name"]) for x in f["intended_for"])]
        fmaps = intended or all_fmaps
        if cfg.fmap:
            fmaps = all_fmaps   # the user's choice of reverse scan overrides IntendedFor
        same, opposite = [], []
        for f in fmaps:
            if f["pe_dir"] is None:
                warnings.append(f"{f['name']}: no PhaseEncodingDirection; ignored")
                continue
            d = float(pe_world_vector(f["pe_dir"], f["_info"].affine) @ v_ref)
            if d > 0.99:
                same.append(f)
            elif d < -0.99:
                opposite.append(f)
            else:
                warnings.append(f"{f['name']}: phase-encoded along another axis; ignored")
        if cfg.fmap:
            opposite = [f for f in opposite if cfg.fmap in f["name"]]
            if not opposite:
                raise PlanError(f"fmap {cfg.fmap!r} matches no field-map EPI with the polarity "
                                "opposite to the BOLD runs")
        if not opposite:
            raise PlanError(
                "no field-map EPI with the phase-encoding polarity opposite to the BOLD runs "
                f"in {ses / 'fmap'}; TOPUP needs one (preprocess with --no-sdc to run motion "
                "correction only)"
            )
        # TOPUP assumes one contrast in all its inputs. Pair scheme: the reverse scan and a
        # same-polarity scan on its grid, acquired alike. Reverse scheme: the reverse scan and
        # the BOLD reference itself, so the reverse scan must be on the BOLD grid, acquired
        # like the BOLD. Pairs are preferred; the reverse scan nearest the reference run wins.
        pairs = [(o, s) for o in opposite for s in same
                 if same_grid(s["_info"], o["_info"]) and _same_contrast(s, o)]
        reverse = [o for o in opposite if same_grid(o["_info"], ref["_info"]) and _same_contrast(o, ref)]
        if pairs:
            opp, same_f = min(pairs, key=lambda p: (
                _distance(p[0], ref),
                p[1]["b0_identifier"] is None or p[1]["b0_identifier"] != p[0]["b0_identifier"],
                _distance(p[1], p[0]), p[0]["name"], p[1]["name"]))
            scheme = "pair"
            if not _same_displacement(ref, same_f, cfg.readout_tolerance):
                raise PlanError(
                    f"pair scheme: the BOLD is distorted {ref['mm_per_hz']:.5f} mm/Hz but "
                    f"{same_f['name']} {same_f['mm_per_hz']:.5f} mm/Hz (echo spacing x PE lines "
                    "x voxel size along PE), so TOPUP's warp for that scan does not apply to "
                    "the BOLD"
                )
            lo_f, hi_f = _bbox(same_f["_info"])
            lo_b, hi_b = _bbox(ref["_info"])
            if np.any(lo_b < lo_f - 2.0) or np.any(hi_b > hi_f + 2.0):
                warnings.append(f"{same_f['name']} does not cover the whole BOLD field of view; "
                                "the correction is extrapolated at the edges")
        elif reverse:
            opp = min(reverse, key=lambda f: (_distance(f, ref), f["name"]))
            scheme, same_f = "reverse", None
        else:
            why = []
            for o in opposite:
                if not same_grid(o["_info"], ref["_info"]):
                    why.append(f"{o['name']}: not on the BOLD grid and no same-polarity scan with "
                               "its grid and contrast to pair it with")
                else:
                    why.append(f"{o['name']}: {_contrast(o)}, the BOLD {_contrast(ref)}, and no "
                               "same-polarity scan with its contrast to pair it with")
            raise PlanError("no usable reverse-polarity scan for TOPUP:\n  " + "\n  ".join(why)
                            + "\n(the 'fmap' setting picks a scan; --no-sdc skips distortion "
                            "correction)")
        needed = [ref, opp] + ([same_f] if same_f else [])
        if any(x["readout"] is None for x in needed):
            if not cfg.assume_equal_readout:
                missing = [x["name"] for x in needed if x["readout"] is None]
                raise PlanError(
                    f"no TotalReadoutTime/EffectiveEchoSpacing in the sidecars of {missing}; set "
                    "assume_equal_readout: true if all scans share one readout"
                )
            for x in needed:
                x["readout"] = 0.05
            warnings.append("readout times unknown: 0.05 s assumed for every scan (the field in "
                            "Hz is then not in physical units; the correction is unaffected)")
        topup = {
            "same": None if same_f is None else _public(same_f),
            "opposite": _public(opp),
        }

    return {
        "subject": subject,
        "session": session,
        "session_dir": str(ses.resolve()),
        "scheme": scheme,
        "runs": [_public(r) | {"same_grid_as_reference": same_grid(r["_info"], ref["_info"])} for r in bolds],
        "reference": _public(ref),
        "sbref": sbref_path,
        "topup": topup,
        "warnings": warnings,
    }


def _public(e: dict) -> dict:
    return {k: v for k, v in e.items() if not k.startswith("_") and k not in ("intended_for",)}
