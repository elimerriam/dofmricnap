"""SPM Realign & Unwarp as dofmricnap's motion step (setting ``motion_correction: spm_unwarp``).

SPM's Realign & Unwarp (Andersson et al., NeuroImage 2001) models what one rigid realignment and
one static field cannot: how the distortion changes as the head turns (by default with pitch
and roll), as smooth maps of the displacement along the phase-encode axis estimated from the
time series itself. Here:

- every volume of every run is realigned to dofmricnap's motion reference, given to SPM as the
  first image with register-to-first, so the target is FLIRT's in the default path;
- all runs form ONE series for Unwarp, so its derivative maps come from the whole range of
  head positions: on 7T test data the effect is between runs (rotations of up to 1.5 deg
  between runs, 0.1-0.5 deg within one);
- TOPUP's distortion warp on the reference grid becomes SPM's voxel displacement map (VDM: for
  each undistorted voxel, how far along the image's second axis its signal appears, in voxels;
  in alignment with the first scan -- the reference), so SPM corrects the static distortion as
  dofmricnap does, plus its own motion-dependent part. TOPUP measured that field with the head
  where the reference is, so after estimation the expansion point is moved there (ds.p0 = 0):
  the reference is unwarped by the VDM itself, not by the VDM minus the derivative fields
  times the session's average position (SPM's default 'Average' still chooses the point the
  derivative fields are estimated about);
- SPM writes every volume once (realignment + unwarping + static field in one resampling) with
  the B-spline degree of the interpolation setting (bspline5 -> 5, spline -> 3, trilinear -> 1,
  nn -> 0); SPM's own Jacobian modulation is off (in SPM26 it would add a motion-dependent
  part and take the static one from a linear spline, half a voxel off): with
  jacobian_modulation dofmricnap multiplies by TOPUP's Jacobian, exactly as in the FLIRT path;
- SPM's mask (on by default, write.mask) zeroes in every volume the voxels that some volume of
  the series does not cover: with all runs in one series, an edge slice or two.

SPM's Unwarp assumes the phase-encode axis is the image's second (j) axis; other data are
refused, as are runs not stored like the reference run (plan.py). The rigid transforms SPM
applied (after Unwarp's re-estimation of movement, mats_final.txt) become FLIRT-convention
matrices (volume -> reference), so the motion table and the mrTools export work as for FLIRT;
SPM's rp_reference.txt holds the realignment before that re-estimation.

Disk: SPM needs uncompressed float32 copies of all runs (in the task's folder), plus as much
again for its smoothed temporary copies (estimation; in MATLAB's temporary folder, which SPM
empties itself) or its output (writing; the task's folder); the space is checked before MATLAB
starts. MATLAB's environment is left as it is: R2025b finds its MathWorks Service Host through
TMPDIR, and a MATLAB started with another TMPDIR crashed at startup (R2025b on macOS;
MathWorks Answers 2181275).
"""

from __future__ import annotations

import glob
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np

from . import fslxfm

__all__ = ["SpmError", "SPM_DEFAULTS", "find_matlab", "find_spm", "spm_version", "spm_options",
           "vdm_from_warp", "flirt_from_spm", "spm_unwarp", "SPM_INTERP"]

MATLAB_DIR = Path(__file__).resolve().parent / "matlab"
SPM_INTERP = {"bspline5": 5, "spline": 3, "trilinear": 1, "nn": 0}

# SPM26's defaults (spm_defaults.m), except register-to-first: the reference is the first image
SPM_DEFAULTS = {
    "realign": {"quality": 0.95, "sep": 1.5, "fwhm": 1.0, "rtm": 0, "interp": 2,
                "wrap": [0, 0, 0]},
    "unwarp": {"basfcn": [12, 12], "regorder": 1, "lambda": 1e5, "fot": [4, 5], "sot": [],
               "fwhm": 2.0, "rem": 1, "noi": 5, "expround": "Average"},
    "write": {"mask": 1, "wrap": [0, 0, 0]},
}


class SpmError(RuntimeError):
    """MATLAB/SPM missing, or the data unsuitable for SPM's Unwarp; the message says why."""


# ----------------------------------------------------------------------------- finding them
def find_matlab(given: str | None = None) -> str:
    """The MATLAB executable: ``given``, else 'matlab' on PATH, else the newest
    /Applications/MATLAB_R20*.app on a Mac."""
    if given:
        p = Path(given).expanduser()
        if p.is_file():
            return str(p)
        raise SpmError(f"MATLAB not found at {given} (setting 'matlab')")
    found = shutil.which("matlab")
    if found:
        return found
    apps = sorted(glob.glob("/Applications/MATLAB_R20*.app/bin/matlab"))
    if apps:
        return apps[-1]
    raise SpmError("MATLAB not found: put it on PATH or give its path in the setting 'matlab'")


def spm_version(spm_dir) -> tuple[int, str]:
    """(release number, text) from SPM's Contents.m, e.g. (26, 'SPM26 26.10.01'); (0, '?')
    when it cannot be read."""
    try:
        head = (Path(spm_dir) / "Contents.m").read_text(errors="replace")[:2000]
    except OSError:
        return 0, "?"
    m = re.search(r"Version\s+(\S+)\s+\(SPM(\d+)\)", head)
    return (int(m.group(2)), f"SPM{m.group(2)} {m.group(1)}") if m else (0, "?")


def mex_extension() -> str:
    """The MEX file extension MATLAB uses on this machine."""
    if sys.platform == "darwin":
        return "mexmaca64" if platform.machine() == "arm64" else "mexmaci64"
    return "mexa64" if sys.platform.startswith("linux") else "mexw64"


def find_spm(given: str | None = None, home: Path | None = None) -> str:
    """An SPM folder (with spm_uw_estimate.m): ``given``, else among ~/proj/spm* and
    ~/Documents/MATLAB/spm*: one with MEX files for this machine (an Apple-silicon MATLAB needs
    .mexmaca64), the newest release (Contents.m) first, then the highest name. dofmricnap's
    MATLAB script was checked against SPM26's source."""
    if given:
        p = Path(given).expanduser()
        if (p / "spm_uw_estimate.m").is_file():
            return str(p)
        raise SpmError(f"{given} is not an SPM folder (no spm_uw_estimate.m; setting 'spm_dir')")
    home = Path.home() if home is None else Path(home)
    cands = []
    for base in (home / "proj", home / "Documents" / "MATLAB"):
        if base.is_dir():
            cands += sorted((p for p in base.glob("spm*") if (p / "spm_uw_estimate.m").is_file()),
                            key=lambda p: p.name, reverse=True)
    if not cands:
        raise SpmError("SPM not found in ~/proj/spm* or ~/Documents/MATLAB/spm*: give its folder "
                       "in the setting 'spm_dir'")
    want = mex_extension()
    with_mex = [p for p in cands if (p / f"spm_bsplinc.{want}").is_file()]
    best = sorted(with_mex or cands, key=lambda p: (spm_version(p)[0], p.name), reverse=True)
    return str(best[0])


def _check_option(group: str, key: str, v):
    """The value of one SPM option, checked as SPM would need it (or refused here, before
    hours of realignment)."""
    def ints(x, lo, hi, n=None):
        xs = list(x) if isinstance(x, (list, tuple)) else None
        ok = xs is not None and all(isinstance(e, int) and not isinstance(e, bool) and lo <= e <= hi
                                    for e in xs) and (n is None or len(xs) in n)
        return xs if ok else None

    def num(x, lo, hi, lo_open=False):
        ok = isinstance(x, (int, float)) and not isinstance(x, bool) and \
            (x > lo if lo_open else x >= lo) and x <= hi
        return float(x) if ok else None

    def flag(x):
        return int(x) if x in (0, 1) and not isinstance(x, float) else None

    rules = {
        ("realign", "quality"): (lambda x: num(x, 0, 1, lo_open=True), "a number in (0, 1]"),
        ("realign", "sep"): (lambda x: num(x, 0, 100, lo_open=True), "a positive number (mm)"),
        ("realign", "fwhm"): (lambda x: num(x, 0, 100), "a number >= 0 (mm)"),
        ("realign", "rtm"): (lambda x: 0 if x == 0 and not isinstance(x, bool) else None,
                             "0 (register to the reference, the first image)"),
        ("realign", "interp"): (lambda x: x if isinstance(x, int) and 1 <= x <= 7 else None,
                                "an integer 1-7 (B-spline degree)"),
        ("unwarp", "basfcn"): (lambda x: ints(x, 1, 100, (2, 3)), "2 or 3 positive integers"),
        ("unwarp", "regorder"): (lambda x: x if isinstance(x, int) and 0 <= x <= 3 else None,
                                 "an integer 0-3"),
        ("unwarp", "lambda"): (lambda x: num(x, 0, 1e12, lo_open=True), "a positive number"),
        ("unwarp", "fot"): (lambda x: ints(x, 1, 6, range(1, 7)),
                            "1 to 6 indices 1-6 (SPM turns an empty list into [4 5]; to leave the "
                            "derivative fields out use noi: 0)"),
        ("unwarp", "sot"): (lambda x: ints(x, 1, 6), "indices 1-6 (may be empty)"),
        ("unwarp", "fwhm"): (lambda x: num(x, 0, 100), "a number >= 0 (mm)"),
        ("unwarp", "rem"): (flag, "0 or 1"),
        ("unwarp", "noi"): (lambda x: x if isinstance(x, int) and 0 <= x <= 100 else None,
                            "an integer >= 0"),
        ("unwarp", "expround"): (lambda x: {"average": "Average", "first": "First", "last": "Last"}.get(
            str(x).lower()), "Average, First or Last"),
        ("write", "mask"): (flag, "0 or 1"),
    }
    if (group, key) in rules:
        fn, what = rules[(group, key)]
        out = fn(v)
        if out is None:
            raise SpmError(f"spm_options: {group}.{key} = {v!r}; give {what}")
        return out
    if key == "wrap":
        out = ints(v, 0, 1, (3,))
        if out is None:
            raise SpmError(f"spm_options: {group}.wrap = {v!r}; give three 0/1 values")
        return out
    return v


def spm_options(overrides: dict | None, interpolation: str) -> dict:
    """SPM's options: the defaults above, the user's overrides ({'realign': {...}, ...}),
    checked (_check_option), and the writing degree from ``interpolation``. SPM's Jacobian
    modulation is always off (jacobian_modulation applies TOPUP's in spm_unwarp)."""
    if interpolation not in SPM_INTERP:
        raise SpmError(f"interpolation {interpolation!r} has no SPM equivalent with spm_unwarp "
                       f"(use one of {', '.join(SPM_INTERP)})")
    opts = json.loads(json.dumps(SPM_DEFAULTS))
    for group, values in (overrides or {}).items():
        if group not in opts or not isinstance(values, dict):
            raise SpmError(f"spm_options: unknown group {group!r} (realign, unwarp, write)")
        for k, v in values.items():
            if k not in opts[group]:
                raise SpmError(f"spm_options: unknown {group} option {k!r} "
                               f"(known: {', '.join(opts[group])})")
            opts[group][k] = _check_option(group, k, v)
    opts["write"]["interp"] = SPM_INTERP[interpolation]
    return opts


# ----------------------------------------------------------------------------- conversions
def _fsl_scale(img) -> np.ndarray:
    hdr = img.header
    if int(hdr["sform_code"]) > 0:
        affine = hdr.get_sform()
    elif int(hdr["qform_code"]) > 0:
        affine = hdr.get_qform()
    else:
        raise SpmError(f"{img.get_filename()}: no sform or qform")
    return fslxfm.scaled_voxel_matrix(img.shape, hdr.get_zooms()[:3], affine)


def vdm_from_warp(sdc_warp, reference, out_file: str = "vdm5_reference.nii") -> str:
    """SPM's voxel displacement map from dofmricnap's distortion warp (FSL relative warp on the
    reference grid, mm in FSL's scaled-voxel axes): its component along j, in voxels.

    Both say, for each undistorted voxel, where its signal lies in the distorted image (FSL:
    sample at u + d(u); SPM: txyz(:,2) + def), and FSL's scaled y axis runs with j (only x is
    flipped, for det > 0), so the map is d_y / dy with the same sign.
    """
    ref = nib.load(os.fspath(reference))
    w = np.asarray(nib.load(os.fspath(sdc_warp)).dataobj, dtype=np.float64)
    if w.ndim != 4 or w.shape[:3] != ref.shape[:3] or w.shape[3] != 3:
        raise SpmError(f"{sdc_warp}: expected an x/y/z warp on the reference grid {ref.shape[:3]}")
    dy = float(ref.header.get_zooms()[1])
    img = nib.Nifti1Image((w[..., 1] / dy).astype(np.float32), ref.affine, ref.header.copy())
    img.header.set_data_dtype(np.float32)
    img.header["scl_slope"], img.header["scl_inter"] = 1.0, 0.0
    img.set_sform(ref.header.get_sform(), code=int(ref.header["sform_code"]))
    img.set_qform(ref.header.get_qform(), code=int(ref.header["qform_code"]))
    nib.save(img, out_file)
    return str(Path(out_file).resolve())


def flirt_from_spm(mat_ref, mat_src, s_ref, s_src) -> np.ndarray:
    """FLIRT matrix (source scaled mm -> reference scaled mm) from the 1-based voxel-to-world
    matrices SPM ends with: the reference voxel v (1-based) shows the anatomy that the source
    holds at inv(mat_src) @ mat_ref @ v."""
    t = np.eye(4)
    t[:3, 3] = 1.0                                     # 0-based -> 1-based
    v = np.linalg.inv(t) @ np.linalg.inv(mat_src) @ np.asarray(mat_ref, float) @ t
    return np.asarray(s_ref) @ np.linalg.inv(v) @ np.linalg.inv(np.asarray(s_src))


def _read_mats(path) -> list[np.ndarray]:
    rows = np.loadtxt(os.fspath(path), ndmin=2)
    if rows.shape[1] != 16:
        raise SpmError(f"{path}: expected 16 numbers per row")
    return [r.reshape(4, 4) for r in rows]


# ----------------------------------------------------------------------------- running SPM
def _float_copy(src, dst: Path) -> int:
    """An uncompressed float32 copy (SPM writes its output in the input's data type)."""
    img = nib.load(os.fspath(src))
    data = np.asarray(img.dataobj, dtype=np.float32)
    out = nib.Nifti1Image(data, img.affine, img.header.copy())
    out.header.set_data_dtype(np.float32)
    out.header["scl_slope"], out.header["scl_inter"] = 1.0, 0.0
    out.set_sform(img.header.get_sform(), code=int(img.header["sform_code"]))
    out.set_qform(img.header.get_qform(), code=int(img.header["qform_code"]))
    nib.save(out, os.fspath(dst))
    return data.shape[3] if data.ndim == 4 else 1


def run_matlab(matlab: str, cfg_file: Path, log_file: Path) -> None:
    """MATLAB -batch on the config, in this process's environment (TMPDIR untouched: see the
    module's docstring)."""
    def q(p) -> str:
        return str(p).replace("'", "''")
    code = f"addpath('{q(MATLAB_DIR)}'); dofmricnap_spm_unwarp('{q(cfg_file)}');"
    with open(log_file, "w") as log:
        proc = subprocess.run([matlab, "-nodisplay", "-nosplash", "-batch", code],
                              stdout=log, stderr=subprocess.STDOUT, cwd=cfg_file.parent)
    if proc.returncode != 0:
        tail = "\n".join(Path(log_file).read_text(errors="replace").splitlines()[-30:])
        raise SpmError(f"MATLAB/SPM failed (exit {proc.returncode}); end of {log_file}:\n{tail}")


def _data_bytes(runs: list[dict], reference) -> int:
    """Bytes of the float32 copies SPM gets: every run and the reference."""
    voxels = 0
    for f in [reference] + [r["path"] for r in runs]:
        shape = nib.load(os.fspath(f)).shape
        voxels += int(np.prod(shape[:3])) * (int(shape[3]) if len(shape) > 3 else 1)
    return 4 * voxels


def _with_margin(nbytes: int) -> int:
    return int(1.1 * nbytes) + 256 * 2 ** 20


def _space_needed(runs: list[dict], reference) -> int:
    """Bytes the task's folder needs at the peak: the copies and SPM's output (plus 10 % and
    256 MB)."""
    return _with_margin(2 * _data_bytes(runs, reference))


def matlab_tempdir() -> Path:
    """Where MATLAB (tempdir) puts SPM's smoothed copies: TMPDIR, else the system's."""
    return Path(os.environ.get("TMPDIR") or tempfile.gettempdir())


def _device(p) -> int:
    return os.stat(p).st_dev


def _check_space(work: Path, runs: list[dict], reference) -> None:
    """Refuse before MATLAB starts if the copies + output (task folder) or the smoothed copies
    (MATLAB's temporary folder) cannot fit; one disk holds the copies and either at a time."""
    data, tmp = _data_bytes(runs, reference), matlab_tempdir()
    needs = [(work, _space_needed(runs, reference), "uncompressed float32 copies of all runs and SPM's output")]
    if tmp.is_dir() and _device(tmp) != _device(work):
        needs.append((tmp, _with_margin(data), "SPM's smoothed temporary copies (MATLAB's temporary folder)"))
    for place, need, what in needs:
        free = shutil.disk_usage(place).free
        if free < need:
            raise SpmError(f"SPM Realign & Unwarp needs about {need / 2 ** 30:.0f} GB free in {place} "
                           f"({what}); {free / 2 ** 30:.0f} GB free")


def _remove_big(work: Path) -> None:
    """SPM's inputs and outputs (gigabytes): never left in the cache."""
    for pat in ("run*.nii", "urun*.nii", "run*.mat", "meanu*.nii", "ureference.nii", "reference.mat"):
        for f in work.glob(pat):
            f.unlink(missing_ok=True)


def spm_unwarp(runs: list[dict], reference, sdc_warp, matlab: str, spm_dir: str, options: dict,
               workdir: str | os.PathLike = ".", jacobian=None) -> dict:
    """Realign & Unwarp every run onto the reference; dofmricnap's per-run outputs.

    ``runs``: the plan's runs (path, name, pe_dir, tr). ``jacobian``: TOPUP's Jacobian on the
    reference grid (jacobian_modulation), multiplied into every output volume. Returns
    preproc_bold, mean_bold, motion_tsv (lists, one per run), mats (one list of FLIRT matrices
    per run) and spm_files (the config, MATLAB's log, the matrices, SPM's rp file, Unwarp's
    model and the VDM). The outputs carry the reference's header (SPM marks the files it
    realigns as sform 'aligned', code 2, which mrTools does not read).
    """
    work = Path(workdir).resolve()
    for r in runs:
        if not r.get("pe_dir") or r["pe_dir"][0] != "j":
            raise SpmError(f"{r['name']}: phase-encoded along {r.get('pe_dir')!r}; SPM's Unwarp "
                           "models displacement along the image's second (j) axis only")
    _check_space(work, runs, reference)
    ref_img = nib.load(os.fspath(reference))           # the original header (SPM rewrites its copy's)
    s_ref = _fsl_scale(ref_img)
    centre = fslxfm.image_centre_mm(ref_img.shape, ref_img.header.get_zooms()[:3], ref_img.affine)
    jac = None
    if jacobian is not None:
        jac = np.asarray(nib.load(os.fspath(jacobian)).dataobj, dtype=np.float32)
        if jac.shape[:3] != ref_img.shape[:3]:
            raise SpmError(f"{jacobian}: Jacobian of shape {jac.shape} for the reference grid "
                           f"{ref_img.shape[:3]}")
        jac = jac.reshape(ref_img.shape[:3])[..., None]
    ref_in = work / "reference.nii"
    try:
        _float_copy(reference, ref_in)
        cfg_runs, inputs = [], []
        for k, r in enumerate(runs, 1):
            f = work / f"run{k:02d}.nii"
            n = _float_copy(r["path"], f)
            cfg_runs.append({"file": str(f), "n": int(n)})
            inputs.append(f)
        vdm = vdm_from_warp(sdc_warp, ref_in, str(work / "vdm5_reference.nii")) if sdc_warp else ""
        cfg = {"spm_dir": str(spm_dir), "spm_version": spm_version(spm_dir)[1],
               "reference": str(ref_in), "runs": cfg_runs, "vdm": vdm, "out_dir": str(work),
               "jacobian_modulation": "TOPUP's Jacobian, by dofmricnap" if jac is not None else "none",
               **{k: options[k] for k in ("realign", "unwarp", "write")}}
        cfg_file = work / "spm_unwarp_config.json"
        cfg_file.write_text(json.dumps(cfg, indent=1) + "\n")
        log_file = work / "spm_unwarp_log.txt"
        run_matlab(matlab, cfg_file, log_file)

        final = _read_mats(work / "mats_final.txt")
        if len(final) != 1 + sum(c["n"] for c in cfg_runs):
            raise SpmError(f"mats_final.txt has {len(final)} rows for "
                           f"{1 + sum(c['n'] for c in cfg_runs)} images")
        out = {"preproc_bold": [], "mean_bold": [], "motion_tsv": [], "mats": [], "spm_files": []}
        row = 1
        for k, (r, f, c) in enumerate(zip(runs, inputs, cfg_runs), 1):
            s_src = _fsl_scale(nib.load(os.fspath(r["path"])))
            mats = []
            mdir = work / f"run{k:02d}_mats"
            mdir.mkdir(exist_ok=True)
            for i in range(c["n"]):
                m = flirt_from_spm(final[0], final[row + i], s_ref, s_src)
                mats.append(fslxfm.write_mat(mdir / f"MAT_{i:04d}", m))
            row += c["n"]
            f.unlink(missing_ok=True)                  # SPM's input copy: no longer needed
            u = nib.load(str(f.with_name("u" + f.name)))
            data = np.nan_to_num(np.asarray(u.dataobj, dtype=np.float32), nan=0.0)
            if data.ndim == 3:
                data = data[..., None]
            if jac is not None:
                data *= jac
            pre = work / f"run{k:02d}_preproc_bold.nii.gz"
            _save_like(data, ref_img, pre, tr=float(r.get("tr") or 1.0))
            mpath = work / f"run{k:02d}_mean_bold.nii.gz"
            _save_like(data.mean(axis=3), ref_img, mpath)
            table = fslxfm.motion_table([fslxfm.read_mat(m) for m in mats], centre)
            tsv = fslxfm.write_tsv(work / f"run{k:02d}_motion.tsv", table)
            out["preproc_bold"].append(str(pre))
            out["mean_bold"].append(str(mpath))
            out["motion_tsv"].append(str(Path(tsv).resolve()))
            out["mats"].append([str(Path(m).resolve()) for m in mats])
            del data
            f.with_name("u" + f.name).unlink(missing_ok=True)
    finally:
        _remove_big(work)
    for name in ("spm_unwarp_config.json", "spm_unwarp_log.txt", "mats_before.txt",
                 "mats_realigned.txt", "mats_final.txt", "unwarp_ds.mat", "rp_reference.txt",
                 "vdm5_reference.nii"):
        if (work / name).exists():
            out["spm_files"].append(str(work / name))
    return out


def _save_like(data: np.ndarray, ref_img, path: Path, tr: float | None = None) -> None:
    """float32 with the reference's header (sform/qform and their codes), TR when 4-D."""
    img = nib.Nifti1Image(np.asarray(data, dtype=np.float32), ref_img.affine, ref_img.header.copy())
    img.header.set_data_dtype(np.float32)
    img.header["scl_slope"], img.header["scl_inter"] = 1.0, 0.0
    if data.ndim == 4:
        img.header.set_zooms(tuple(ref_img.header.get_zooms()[:3]) + (float(tr or 1.0),))
        img.header.set_xyzt_units("mm", "sec")
    else:
        img.header.set_zooms(tuple(ref_img.header.get_zooms()[:3]))
    img.set_sform(ref_img.header.get_sform(), code=int(ref_img.header["sform_code"]))
    img.set_qform(ref_img.header.get_qform(), code=int(ref_img.header["qform_code"]))
    nib.save(img, os.fspath(path))
