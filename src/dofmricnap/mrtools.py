"""An mrTools session folder from dofmricnap's output (``dofmricnap mrtools``).

The folder mrInit expects, filled from a BIDS session and its dofmricnap derivatives:

Raw/TSeries/  every preprocessed BOLD run (head motion and distortion corrected, on the motion
              reference's grid), each with a motionComp-style sidecar <name>.mat
Anatomy/      the BIDS anat images (e.g. the MP2RAGE parts) and the motion reference itself
              (boldref_undistorted.nii: the image every run is now aligned to, the natural
              inplane for mrAlign)
Etc/          the blip-reverse (field-map EPI) scans, any extra files given with --etc (mrInit
              matches stimfiles in Etc/ to the scans), and dofmricnap_export.json, which
              records where every file came from

mrInit is then run in the folder as usual.

Every image is written as uncompressed NIfTI-1: mrTools' loadTSeries reads through
cbiReadNifti, which refuses .nii.gz. The images are copies, never hard links, because mrAlign
rewrites an anatomy's header in place, and that must not reach the BIDS data. Names follow a
common mrTools convention by default (the dcm2niix name with a 3-digit series number,
e.g. 006_Run01_1p8mm_MB2_iPAT3_TR1p5_198.nii; mrInit orders scans by name, so the scans keep
the acquisition order); ``names='bids'`` keeps the BIDS names instead.

The sidecar replicates motionComp's (mrLoadRet/Analysis/MotionComp/motionComp.m): evalstr,
params, transforms, tseriesFileName. mrTools finds it by name in any group (viewGet
'transforms' and 'params' load <TSeries folder>/<name>.mat): the Plots menu's motion-correction
plot (dispmotioncorrect) draws it, scanInfo lists its params, and GLM_v2's "Apply MotionComp
Transforms" can apply it to other scans. ``transforms{i}`` is FLIRT's estimate for volume i
in motionComp's convention (estMotionIter3 / warpAffine3): a 4x4 matrix taking a voxel of the
base -- the reference's grid, where the data now are -- to the position in volume i as
acquired, both as 1-based MATLAB (column, row, slice) coordinates. With FLIRT's matrix M_i
(volume i's scaled-voxel mm -> the reference's) and FSL's scaled-voxel matrices S (voxel index
-> mm, x flipped when det > 0):

    T_i = P  S_vol^-1  M_i^-1  S_ref  P^-1,      P: (i, j, k) 0-based -> (j+1, i+1, k+1)

The transforms describe the head motion: rigid, unless pe_correction added each run's
phase-encode stretch/shears and the rigid part found with them (pecorr.py: M_i becomes
F^-1 M_i, as in the data). With field groups (sdc_fields nearest) M_i goes to the run's group
reference and the group's rigid link L_g follows (L_g F^-1 M_i), so every run's transforms are
relative to the session reference. TOPUP's distortion correction is applied in the same
resampling but is not a matrix.
"""

from __future__ import annotations

import glob
import gzip
import json
import math
import os
import re
import shutil
import signal
import struct
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import nibabel as nib
import numpy as np

from . import __version__, fslxfm
from .matfile import savemat

__all__ = ["ExportError", "export_session", "mrtools_transform", "fsl_scale",
           "series_style_name", "MRTOOLS_INTERP"]


class ExportError(RuntimeError):
    """The session cannot be exported as asked; the message says why."""


# mrTools coordinates u = P @ v: (column, row, slice) 1-based from (i, j, k) 0-based
_MRT_P = np.array([[0.0, 1.0, 0.0, 1.0],
                   [1.0, 0.0, 0.0, 1.0],
                   [0.0, 0.0, 1.0, 1.0],
                   [0.0, 0.0, 0.0, 1.0]])

# params.interpMethod is what GLM_v2's applyMotionCompTransform hands to warpAffine3/interp3,
# so it must be one of interp3's methods: the nearest one to what dofmricnap used
MRTOOLS_INTERP = {"bspline5": "spline", "spline": "spline", "sinc": "spline",
                  "trilinear": "linear", "nn": "nearest"}
_INTERP_WORDS = {"bspline5": "5th-order B-spline", "spline": "cubic B-spline (FSL applywarp)",
                 "sinc": "sinc (FSL applywarp)", "trilinear": "trilinear",
                 "nn": "nearest-neighbour"}
MRTOOLS_SPM_DEGREE = {"bspline5": 5, "spline": 3, "trilinear": 1, "nn": 0}   # = spm.SPM_INTERP

_EVALSTR = ("% made by dofmricnap {version} (dofmricnap mrtools), not by motionComp: {what}"
            "{sdc} in one {interp} resampling per volume. transforms holds the motion in "
            "motionComp's convention; there is nothing here for mrTools to recompute.")


def mrtools_transform(flirt_mat, s_ref, s_vol) -> np.ndarray:
    """motionComp's 4x4 transform from a FLIRT matrix (volume -> reference, scaled-voxel mm)."""
    v = np.linalg.inv(np.asarray(s_vol, float)) @ np.linalg.inv(np.asarray(flirt_mat, float)) \
        @ np.asarray(s_ref, float)
    t = _MRT_P @ v @ np.linalg.inv(_MRT_P)
    t[3] = [0.0, 0.0, 0.0, 1.0]
    return t


def fsl_scale(img) -> np.ndarray:
    """FSL's scaled-voxel matrix of a loaded image (FSL reads the sform, else the qform)."""
    hdr = img.header
    if int(hdr["sform_code"]) > 0:
        affine = hdr.get_sform()
    elif int(hdr["qform_code"]) > 0:
        affine = hdr.get_qform()
    else:
        raise ExportError(f"{img.get_filename()}: no sform or qform, so FSL's x orientation "
                          "is unknown")
    return fslxfm.scaled_voxel_matrix(img.shape, hdr.get_zooms()[:3], affine)


# ----------------------------------------------------------------------------- names
def _safe(text: str) -> str:
    """A file-name stem mrInit accepts: no dots (it skips such files), no odd characters."""
    return re.sub(r"[^A-Za-z0-9_+-]+", "_", text).strip("_") or "image"


def _stem(name: str) -> str:
    return re.sub(r"\.nii(\.gz)?$", "", name)


def series_style_name(dcm2niix_name: str, width: int = 3) -> str:
    """'6_Run01_1p8mm.nii.gz' -> '006_Run01_1p8mm': the series number with ``width`` digits
    (3, or more when a session has series numbers of 1000 and up, so that name order stays
    series order)."""
    stem = _stem(dcm2niix_name)
    m = re.match(r"(\d+)_(.+)", stem)
    return f"{int(m.group(1)):0{width}d}_{_safe(m.group(2))}" if m else _safe(stem)


def _conversion_table(ses_dir: Path, prefix: str) -> dict[str, str]:
    """BIDS file (relative to the session) -> the dcm2niix file it came from."""
    table = ses_dir / f"{prefix}_conversion.tsv"
    if not table.exists():
        return {}
    rows = [ln.split("\t") for ln in table.read_text().splitlines() if ln.strip()]
    if not rows or not {"file", "bids_name"} <= set(rows[0]):
        return {}
    fi, bi = rows[0].index("file"), rows[0].index("bids_name")
    return {r[bi]: r[fi] for r in rows[1:] if len(r) > max(fi, bi) and r[bi] not in ("", "-")}


def _json_of(nifti: Path) -> dict:
    js = nifti.with_name(_stem(nifti.name) + ".json")
    try:
        return json.loads(js.read_text()) if js.exists() else {}
    except (OSError, ValueError):
        return {}


# ----------------------------------------------------------------------------- NIfTI files
_GZ_MAGIC = b"\x1f\x8b"


def _open_any(path: Path):
    with open(path, "rb") as f:
        gz = f.read(2) == _GZ_MAGIC
    return gzip.open(path, "rb") if gz else open(path, "rb")


def _parse_header(block: bytes, where) -> tuple[str, dict]:
    if len(block) < 348:
        raise ExportError(f"{where}: not a NIfTI image (file too short)")
    for end in "<>":
        if struct.unpack(end + "i", block[:4])[0] == 348:
            break
    else:
        raise ExportError(f"{where}: not a NIfTI-1 image (mrTools' cbiReadNifti reads NIfTI-1 only)")
    if block[344:347] != b"n+1":
        raise ExportError(f"{where}: not a single-file NIfTI-1 image (magic {block[344:348]!r})")
    dim = struct.unpack(end + "8h", block[40:56])
    return end, {
        "dim": dim,
        "bitpix": struct.unpack(end + "h", block[72:74])[0],
        "pixdim": list(struct.unpack(end + "8f", block[76:108])),
        "vox_offset": struct.unpack(end + "f", block[108:112])[0],
        "scl_slope": struct.unpack(end + "f", block[112:116])[0],
        "scl_inter": struct.unpack(end + "f", block[116:120])[0],
        "xyzt_units": block[123],
    }


def _nifti_bytes(path: Path) -> int:
    """Size of the uncompressed image, from its header."""
    with _open_any(path) as f:
        _, h = _parse_header(f.read(348), path)
    n = int(np.prod([max(1, d) for d in h["dim"][1:h["dim"][0] + 1]], dtype=np.int64))
    return int(h["vox_offset"]) + n * h["bitpix"] // 8


def _fix_header(path: Path, tr: float | None) -> list[str]:
    """Header fields mrTools needs; the fixes made, as text.

    Non-finite scl_slope/scl_inter become 0, which is how FSL and nibabel read them:
    cbiReadNifti would scale every voxel to NaN. A 4-D image gets its TR (pixdim[4]) in
    seconds unless it is already right in seconds: mrInit takes the frame period from these
    two fields, fails on a missing time unit and divides microseconds by 1e7 (mrInit.m).
    """
    fixes = []
    with open(path, "r+b") as f:
        block = bytearray(f.read(348))
        end, h = _parse_header(bytes(block), path)
        for name, off in (("scl_slope", 112), ("scl_inter", 116)):
            if not math.isfinite(h[name]):
                block[off:off + 4] = struct.pack(end + "f", 0.0)
                fixes.append(f"{name} {h[name]} -> 0 (cbiReadNifti would scale every voxel to NaN)")
        if h["dim"][0] >= 4 and h["dim"][4] > 1 and tr:
            unit = h["xyzt_units"] & 0x38
            pix = h["pixdim"][4]
            if unit != 8 or not math.isfinite(pix) or abs(pix - tr) > 0.01 * tr:
                block[123] = (h["xyzt_units"] & 0x07) | 8
                block[92:96] = struct.pack(end + "f", float(tr))
                fixes.append(f"TR {pix} (time unit code {unit}) -> {tr} s, the sidecar's "
                             "RepetitionTime (mrInit reads the frame period from the header)")
        if fixes:
            f.seek(0)
            f.write(block)
    return fixes


def _write_image(src: Path, dst: Path, tr: float | None = None) -> list[str]:
    """Uncompressed copy of a NIfTI-1 image (gunzipped if needed), header fixed for mrTools."""
    tmp = dst.with_name(f".{dst.name}.tmp")
    with _open_any(src) as fin, open(tmp, "wb") as fout:
        shutil.copyfileobj(fin, fout, 16 << 20)
    fixes = _fix_header(tmp, tr)
    os.replace(tmp, dst)
    return fixes


# ----------------------------------------------------------------------------- the export
@dataclass
class _Item:
    folder: str                    # Raw/TSeries, Anatomy or Etc
    src: Path
    series_name: str               # 3-digit series number + dcm2niix name
    bids_name: str                 # the BIDS stem (for names='bids' and for clashes)
    kind: str                      # run | anat | reference | fmap
    name: str = ""
    tr: float | None = None
    run: dict = field(default_factory=dict)


def _interpolation(meta: dict) -> str | None:
    """The interpolation setting, from the derivative sidecar (older ones: its Description)."""
    if meta.get("Interpolation"):
        return str(meta["Interpolation"])
    text = str(meta.get("Description", ""))
    for key, words in (("bspline5", "5th-order B-spline"), ("spline", "cubic B-spline"),
                       ("spline", "one spline interpolation"), ("trilinear", "trilinear"),
                       ("sinc", "sinc"), ("nn", "nearest-neighbour"), ("nn", "one nn ")):
        if words in text:
            return key
    return None


def _flirt_mats(folder: Path) -> list[Path]:
    mats = [p for p in folder.glob("MAT_*") if re.fullmatch(r"MAT_\d+", p.name)]
    return sorted(mats, key=lambda p: int(p.name[4:]))


def _resolve(groups: dict[str, list[_Item]], style: str) -> None:
    """Each item's file name; within a folder, clashing names fall back to the BIDS names."""
    for items in groups.values():
        for it in items:
            it.name = it.bids_name if style == "bids" else it.series_name
        seen: dict[str, list[_Item]] = {}
        for it in items:
            seen.setdefault(it.name.lower(), []).append(it)
        for clash in (v for v in seen.values() if len(v) > 1):
            for it in clash:
                it.name = it.bids_name
        final = [it.name.lower() for it in items]
        if len(set(final)) != len(final):
            raise ExportError(f"two files would have the same name in {items[0].folder}: "
                              f"{sorted(n for n in final if final.count(n) > 1)}")


def _check_out_dir(out: Path, protected: list[Path]) -> None:
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ExportError(f"{out} exists and is not an empty folder; give a new folder "
                          "(nothing is ever written into an existing mrTools session)")
    for p in protected:
        if out == p or p in out.parents:
            raise ExportError(f"{out} is inside {p}; give a folder outside the BIDS session "
                              "and its derivatives (re-running dofmricnap with --overwrite "
                              "deletes those folders)")


def _series_number(rel: str, nifti: Path, table: dict[str, str]) -> int | None:
    if rel in table:
        m = re.match(r"(\d+)_", table[rel])
        if m:
            return int(m.group(1))
    sn = _json_of(nifti).get("SeriesNumber")
    return int(sn) if isinstance(sn, (int, float)) else None


def export_session(bids_dir, subject: str, session: str, out_dir, deriv_dir=None,
                   names: str = "series", etc_files=(), log=print) -> dict:
    """Write an mrTools session folder (see the module docstring); returns a summary.

    The folder is built under a temporary name next to ``out_dir`` and renamed when complete,
    so a failure leaves nothing half-written. The BIDS session and the derivatives are only read.
    """
    if names not in ("series", "bids"):
        raise ValueError("names must be 'series' or 'bids'")
    bids_dir = Path(bids_dir).expanduser().resolve()
    prefix = f"sub-{subject}_ses-{session}"
    rel = Path(f"sub-{subject}") / f"ses-{session}"
    deriv_root = Path(deriv_dir).expanduser() if deriv_dir else bids_dir / "derivatives" / "dofmricnap"
    # resolved, so that a symbolic link cannot hide that the output lies inside one of them
    ses_dir = (bids_dir / rel).resolve()
    dses = (deriv_root / rel).resolve()
    out = Path(out_dir).expanduser().resolve()
    for p, what in ((ses_dir, "BIDS session"), (dses, "dofmricnap derivatives")):
        if not p.is_dir():
            raise ExportError(f"{p} does not exist (the {what})")
    plan_file = dses / f"{prefix}_desc-plan.json"
    if not plan_file.exists():
        raise ExportError(f"{plan_file} does not exist: run 'dofmricnap preprocess' first")
    # the folders 'ingest --overwrite' and 'preprocess --overwrite' delete
    _check_out_dir(out, [ses_dir, dses, (bids_dir / "sourcedata" / "dcm2niix" / rel).resolve()])
    extra = [Path(p).expanduser().resolve() for p in etc_files]
    for p in extra:
        if not p.is_file():
            raise ExportError(f"--etc {p}: not a file")
    plan = json.loads(plan_file.read_text())
    table = _conversion_table(ses_dir, prefix)
    for stale in sorted(out.parent.glob(f"{glob.escape(out.name)}.partial-*")):
        log(f"  note: {stale} is left from an interrupted export; it can be deleted")

    # the series numbers' width (3 digits, more for series 1000 and up)
    numbers = [_series_number(f"{sub}/{p.name}", p, table)
               for sub, pat in (("func", "*_bold.nii*"), ("anat", "*.nii*"), ("fmap", "*_epi.nii*"))
               for p in (ses_dir / sub).glob(pat)] if names == "series" else []
    width = max([3] + [len(str(n)) for n in numbers if n is not None])

    def series_name(rel: str, nifti: Path, fallback: str) -> str:
        """Series-style name: from the conversion table, else the sidecar's series number
        and description, else ``fallback`` (the BIDS name)."""
        if rel in table:
            return series_style_name(table[rel], width)
        meta = _json_of(nifti)
        sn, desc = meta.get("SeriesNumber"), meta.get("SeriesDescription")
        if isinstance(sn, (int, float)) and desc:
            return f"{int(sn):0{width}d}_{_safe(str(desc))}"
        return fallback

    # ---- the BOLD runs and their motion
    ref_file = dses / f"{prefix}_desc-distorted_boldref.nii.gz"
    if not ref_file.exists():
        raise ExportError(f"{ref_file} does not exist (the motion reference)")
    ref_img = nib.load(str(ref_file))
    s_ref = fsl_scale(ref_img)
    items: dict[str, list[_Item]] = {"Raw/TSeries": [], "Anatomy": [], "Etc": []}
    runs = []
    for run in plan["runs"]:
        stem = re.sub(r"_bold\.nii(\.gz)?$", "", run["name"])
        preproc = dses / "func" / f"{stem}_desc-preproc_bold.nii.gz"
        raw = ses_dir / "func" / run["name"]
        if not raw.exists() and run.get("path") and Path(run["path"]).is_file():
            raw = Path(run["path"])
        for p, what in ((preproc, "preprocessed run"), (raw, "BIDS run")):
            if not p.exists():
                raise ExportError(f"{p} does not exist (the {what})")
        # the BIDS run must still be the one that was preprocessed (not re-ingested since)
        raw_img = nib.load(str(raw))
        sn = _json_of(raw).get("SeriesNumber")
        n_raw = raw_img.shape[3] if len(raw_img.shape) == 4 else 1
        if (run.get("series_number") is not None and isinstance(sn, (int, float))
                and int(sn) != int(run["series_number"])) or \
                (run.get("n_vols") is not None and n_raw != int(run["n_vols"])):
            raise ExportError(f"{raw.name} is not the run that was preprocessed (series "
                              f"{sn}, {n_raw} volumes; the plan says series "
                              f"{run.get('series_number')}, {run.get('n_vols')} volumes): was the "
                              "session re-ingested? Run 'dofmricnap preprocess' again")
        meta = _json_of(preproc)
        pre_img = nib.load(str(preproc))
        if pre_img.shape[:3] != ref_img.shape[:3] or not np.allclose(
                pre_img.affine, ref_img.affine, atol=1e-3):
            raise ExportError(f"{preproc.name} is not on the motion reference's grid; its "
                              "transforms would not describe it")
        n_vols = pre_img.shape[3] if len(pre_img.shape) == 4 else 1
        xfm_dir = dses / "func" / f"{stem}_desc-flirt_xfm"
        if not xfm_dir.is_dir() and (dses / "func" / f"{stem}_desc-spm_xfm").is_dir():
            xfm_dir = dses / "func" / f"{stem}_desc-spm_xfm"         # motion_correction: spm_unwarp
        mats = _flirt_mats(xfm_dir)
        if len(mats) != n_vols:
            raise ExportError(f"{stem}: {len(mats)} motion matrices for {n_vols} volumes")
        s_vol = fsl_scale(raw_img)
        # pe_correction: the run's F^-1 joined every volume's premat (F^-1 @ M_i): so too here
        pe_file = dses / "func" / f"{stem}_desc-pecorr_xfm.mat"
        pe = fslxfm.read_mat(pe_file) if pe_file.exists() else np.eye(4)
        # field groups (sdc_fields nearest): M_i goes to the run's group reference, and the
        # group's rigid link L_g takes it to the session reference (L_g @ F^-1 @ M_i)
        link = np.eye(4)
        if meta.get("FieldGroup"):
            link_file = dses / "xfm" / f"{prefix}_fmapid-{meta['FieldGroup']}_desc-link_xfm.mat"
            if not link_file.exists():
                raise ExportError(f"{link_file} does not exist (field group {meta['FieldGroup']}'s "
                                  "link to the session reference)")
            link = fslxfm.read_mat(link_file)
        transforms = [mrtools_transform(link @ pe @ fslxfm.read_mat(m), s_ref, s_vol) for m in mats]
        tr = meta.get("RepetitionTime") or run.get("tr")
        bids_name = f"{stem}_desc-preproc_bold"
        it = _Item("Raw/TSeries", preproc, series_name(f"func/{run['name']}", raw, bids_name),
                   bids_name, "run", tr=float(tr) if tr else None,
                   run={"bids": run["name"], "meta": meta, "transforms": transforms,
                        "mats": str(mats[0].parent) if mats else "",
                        "reference": run["name"] == plan["reference"]["name"]})
        items["Raw/TSeries"].append(it)
        runs.append(it)

    # ---- anatomy: the BIDS anat images, then the reference
    for p in sorted((ses_dir / "anat").glob("*.nii*")) if (ses_dir / "anat").is_dir() else []:
        if re.search(r"\.nii(\.gz)?$", p.name):
            items["Anatomy"].append(_Item("Anatomy", p,
                                          series_name(f"anat/{p.name}", p, _stem(p.name)),
                                          _stem(p.name), "anat"))
    undistorted = dses / f"{prefix}_desc-undistorted_boldref.nii.gz"
    if plan.get("scheme", "none") != "none":
        if not undistorted.exists():
            raise ExportError(f"{undistorted} does not exist: the runs are distortion corrected, "
                              "so the reference for mrAlign must be too")
        items["Anatomy"].append(_Item("Anatomy", undistorted, "boldref_undistorted",
                                      f"{prefix}_desc-undistorted_boldref", "reference"))
    else:
        items["Anatomy"].append(_Item("Anatomy", ref_file, "boldref",
                                      f"{prefix}_desc-distorted_boldref", "reference"))

    # ---- Etc: the field-map EPIs (blip reverse), not the RF-off noise volumes
    for p in sorted((ses_dir / "fmap").glob("*_epi.nii*")) if (ses_dir / "fmap").is_dir() else []:
        if re.search(r"_epi\.nii(\.gz)?$", p.name):
            items["Etc"].append(_Item("Etc", p, series_name(f"fmap/{p.name}", p, _stem(p.name)),
                                      _stem(p.name), "fmap"))
    _resolve(items, names)
    taken = {it.name.lower() + ".nii" for it in items["Etc"]} | {"dofmricnap_export.json"}
    for p in extra:
        if p.name.lower() in taken:
            raise ExportError(f"--etc {p.name}: Etc/ already gets a file of that name")
        taken.add(p.name.lower())

    # ---- the scans in mrInit's order (it lists Raw/TSeries by name), and the base scan
    runs.sort(key=lambda it: it.name + ".nii")
    base = [k for k, it in enumerate(runs, 1) if it.run["reference"]]
    if len(base) != 1:
        raise ExportError(f"the reference run {plan['reference']['name']} is not among the runs")
    base_scan = base[0]

    # ---- room for it all
    need = sum(_nifti_bytes(it.src) for v in items.values() for it in v) \
        + sum(p.stat().st_size for p in extra) + 64 * len(runs) * 1024 + (64 << 20)
    out.parent.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(out.parent).free
    if free < need:
        raise ExportError(f"{out.parent} has {free / 1e9:.1f} GB free; the session needs "
                          f"{need / 1e9:.1f} GB (images are written uncompressed for mrTools)")

    first = runs[0].run["meta"]
    interp = _interpolation(first)
    scheme = plan.get("scheme", "none")
    sdc = scheme != "none"
    words = _INTERP_WORDS.get(interp or "", "single")
    ref_method = first.get("ReferenceMethod")
    ref_text = {
        "mean": (f"mean of {first['ReferenceVolumes']} volumes" if first.get("ReferenceVolumes")
                 else "mean of the volumes") + " around the middle of",
        "middle": "middle volume of", "sbref": "single-band reference of"}.get(
        ref_method, "made from")
    tseries = [it.name + ".nii" for it in runs]
    params_common = {
        # motionComp accepts 'first', 'last' and 'mean'; motionReference says exactly what it was
        "baseFrame": "mean",
        "baseScan": float(base_scan),
        "crop": None,
        "descriptions": [f"dofmricnap: {it.run['bids']} motion"
                         + (" and distortion" if sdc else "") + " corrected" for it in runs],
        "driftCorrection": 0.0,
        "gradIntensityCorrection": 0.0,
        "groupName": "Raw",
        "interpMethod": MRTOOLS_INTERP.get(interp or "", "spline"),
        "motionCompGroupName": "Raw",
        "niters": None,
        "robust": 0.0,
        "sliceTimeCorrection": 0.0,
        "sliceTimeString": "middle of TR",
        "targetScans": np.arange(1, len(runs) + 1, dtype=float),
        "tseriesfiles": tseries,
        "tSmooth": 0.0,
        # dofmricnap's own (scanInfo lists the text and number fields)
        "dofmricnap": __version__,
        "motionEstimation": (
            "SPM Realign & Unwarp: every volume realigned to one session reference, Unwarp's "
            "pitch/roll model over all runs (transforms: the rigid part)"
            if first.get("MotionCorrection") == "spm_unwarp" else
            "FSL FLIRT, 6 dof"
            + (f", cost {first['FlirtCost']}" if first.get("FlirtCost") else "")
            + (", every volume to the reference of its field group (one TOPUP field per "
               "field-map scan), the group linked rigidly to the session reference"
               if any(it.run["meta"].get("FieldGroup") for it in runs) else
               ", every volume to one session reference")
            + ("; plus each run's phase-encode stretch/shears (pecorr, in the transforms)"
               if (first.get("PhaseEncodeCorrection") or {}).get("applied") else "")),
        "motionReference": f"{ref_text} {plan['reference']['name']}"
                           + (" (undistorted in the data)" if sdc else ""),
        "distortionCorrection": f"TOPUP ({scheme} scheme)" if sdc else "none",
        "interpolation": (f"SPM B-spline (degree {MRTOOLS_SPM_DEGREE.get(interp or '', '?')}), "
                          if first.get("MotionCorrection") == "spm_unwarp" else f"{words}, ")
                         + "motion" + (" and distortion" if sdc else "")
                         + " in one resampling per volume",
        "jacobianModulation": float(bool(first.get("JacobianModulation"))),
    }
    evalstr = _EVALSTR.format(
        version=__version__, interp=words,
        what=("SPM Realign & Unwarp" if first.get("MotionCorrection") == "spm_unwarp"
              else "FSL FLIRT head motion"),
        sdc=" and TOPUP distortion correction" if sdc else " correction")

    # ---- write it all into a temporary folder (visible, so that a run killed outright leaves
    # something one can see and delete), then rename it
    tmp = Path(tempfile.mkdtemp(prefix=f"{out.name}.partial-", dir=out.parent))
    umask = os.umask(0)
    os.umask(umask)
    os.chmod(tmp, 0o777 & ~umask)          # mkdtemp's 0700 -> the usual permissions
    record = {"GeneratedBy": {"Name": "dofmricnap", "Version": __version__,
                              "Command": "dofmricnap mrtools"},
              "Created": time.strftime("%Y-%m-%d %H:%M:%S"),
              "BIDSSession": str(ses_dir), "Derivatives": str(dses), "Names": names,
              "BaseScan": base_scan, "Scans": [], "Files": []}
    # a closed terminal (SIGHUP) or a kill (SIGTERM) must also clean up: make them exceptions
    handlers = {}
    if threading.current_thread() is threading.main_thread():
        for sig in (getattr(signal, "SIGTERM", None), getattr(signal, "SIGHUP", None)):
            if sig is not None:
                handlers[sig] = signal.signal(sig, _exit_on_signal)
    try:
        for folder in items:
            (tmp / folder).mkdir(parents=True)
        for k, it in enumerate(runs, 1):
            dst = tmp / it.folder / (it.name + ".nii")
            fixes = _write_image(it.src, dst, it.tr)
            params = dict(params_common)
            params["preprocessedFile"] = str(it.src)
            params["flirtMatrices"] = it.run["mats"]
            savemat(dst.with_suffix(".mat"), {"evalstr": evalstr, "params": params,
                                              "transforms": list(it.run["transforms"]),
                                              "tseriesFileName": dst.name})
            record["Scans"].append({"scan": k, "file": f"{it.folder}/{dst.name}",
                                    "bids": it.run["bids"], "frames": len(it.run["transforms"]),
                                    "reference": it.run["reference"]})
            record["Files"].append({"file": f"{it.folder}/{dst.name}", "source": str(it.src),
                                    "sidecar": f"{it.folder}/{dst.with_suffix('.mat').name}",
                                    "header_fixes": fixes})
            log(f"  {it.folder}/{dst.name}  (+ .mat, {len(it.run['transforms'])} transforms)"
                + ("  <- base scan" if k == base_scan else ""))
        for folder in ("Anatomy", "Etc"):
            for it in items[folder]:
                dst = tmp / folder / (it.name + ".nii")
                fixes = _write_image(it.src, dst)
                record["Files"].append({"file": f"{folder}/{dst.name}", "source": str(it.src),
                                        "header_fixes": fixes})
                log(f"  {folder}/{dst.name}")
        for p in extra:
            shutil.copy2(p, tmp / "Etc" / p.name)
            record["Files"].append({"file": f"Etc/{p.name}", "source": str(p), "header_fixes": []})
            log(f"  Etc/{p.name}")
        (tmp / "Etc" / "dofmricnap_export.json").write_text(json.dumps(record, indent=2) + "\n")
        if out.exists():
            out.rmdir()            # checked above: an empty folder
        os.rename(tmp, out)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    finally:
        for sig, old in handlers.items():
            signal.signal(sig, old)
    return {"out": out, "base_scan": base_scan, "scans": tseries, "record": record}


def _exit_on_signal(signum, frame):
    raise SystemExit(128 + signum)
