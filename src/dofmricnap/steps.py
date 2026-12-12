"""Processing steps as plain functions (FSL via fslrun.run). The Pydra tasks wrap these.

Every function writes into the current working directory (Pydra runs each task in its own
cache folder) and returns absolute paths.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import nibabel as nib
import numpy as np

from . import bspline, fslxfm
from .fslrun import run
from .niftiutil import image_info, mean_image, same_grid
from .plan import INTERPOLATIONS

__all__ = [
    "dcm2niix", "split_4d", "extract_volumes", "reference_volumes", "flirt_rigid",
    "apply_interpolation", "resample_volume", "merge_4d", "temporal_mean", "prepare_topup",
    "run_topup", "link_reference", "identity_link", "motion_tsv",
]


def _abs(p) -> str:
    return str(Path(p).resolve())


# interpolations done by dofmricnap itself (bspline.py): setting name -> B-spline degree; the
# others in plan.INTERPOLATIONS (spline, trilinear, sinc, nn) are applywarp's
BSPLINE_DEGREES = {"bspline5": 5}


def apply_interpolation(volume, reference, out_file: str, interp: str, warp=None, premat=None,
                        jacobian=None, jacobian_scale: float = 1.0) -> str:
    """The one interpolation of ``volume`` onto the ``reference`` grid through an FSL relative
    ``warp`` or a FLIRT ``premat`` (file), then the voxel-wise product with ``jacobian`` (times
    the constant ``jacobian_scale``): bspline5 here (numpy), the other settings with applywarp
    (and fslmaths for the product)."""
    if interp not in INTERPOLATIONS:
        raise ValueError(f"interpolation must be one of {', '.join(INTERPOLATIONS)}")
    if interp in BSPLINE_DEGREES:
        return _abs(bspline.resample(volume, reference, out_file, warp=warp,
                                     matrix=None if warp is not None else premat,
                                     degree=BSPLINE_DEGREES[interp], jacobian=jacobian,
                                     jacobian_scale=jacobian_scale))
    xform = [f"--warp={warp}", "--rel"] if warp is not None else [f"--premat={premat}"]
    run(["applywarp", f"--in={volume}", f"--ref={reference}", *xform, f"--interp={interp}",
         "--datatype=float", f"--out={out_file}"])
    if jacobian:
        scale = [] if jacobian_scale == 1.0 else ["-mul", repr(float(jacobian_scale))]
        run(["fslmaths", out_file, "-mul", jacobian, *scale, out_file])
    return _abs(out_file)


def _natural_key(p: Path):
    m = re.search(r"(\d+)(?=\.[^.]+(\.gz)?$)", p.name)
    return (int(m.group(1)) if m else -1, p.name)


# --------------------------------------------------------------------------- conversion
def dcm2niix(dicom_dir: str, out_dir: str | os.PathLike) -> str:
    """Convert one DICOM folder; returns '' on success, else a note for the conversion log."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=False)
    proc = run(["dcm2niix", "-b", "y", "-ba", "y", "-z", "y", "-f", "%s_%d", "-o", out, dicom_dir],
               check=False)
    produced = list(out.glob("*.nii*"))
    if proc.returncode == 0 and produced:
        return ""
    tail = " | ".join((proc.stderr or proc.stdout or "").strip().splitlines()[-3:])
    state = "no images written" if not produced else "images written"
    return f"{out.name}: dcm2niix exit {proc.returncode}, {state}: {tail}"


# --------------------------------------------------------------------------- volumes
def split_4d(img: str | os.PathLike, prefix: str = "vol") -> list[str]:
    run(["fslsplit", img, prefix, "-t"])
    files = sorted(Path.cwd().glob(f"{prefix}[0-9][0-9][0-9][0-9].nii.gz"), key=_natural_key)
    n = image_info(img).n_vols
    if len(files) != n:
        raise RuntimeError(f"fslsplit wrote {len(files)} volumes, expected {n}")
    return [_abs(f) for f in files]


def extract_volumes(img: str | os.PathLike, start: int, n: int, out: str) -> str:
    run(["fslroi", img, out, int(start), int(n)])
    return _abs(out)


def reference_volumes(bold: str | os.PathLike, method: str, n_volumes: int) -> tuple[list[str], str]:
    """Volumes around the middle of a run for the motion reference, and the middle one.

    'mean': up to ``n_volumes`` consecutive volumes centred on the middle volume;
    'middle': only the middle volume.
    """
    n = image_info(bold).n_vols
    mid = (n - 1) // 2
    k = 1 if method == "middle" else max(1, min(int(n_volumes), n))
    start = min(max(0, mid - k // 2), n - k)
    block = extract_volumes(bold, start, k, "refblock.nii.gz")
    if k == 1:
        return [block], block
    vols = split_4d(block, "refvol")
    return vols, vols[mid - start]


def flirt_rigid(volume, reference, out_mat: str = "flirt.mat", cost: str = "corratio",
                search: bool = False, out_image: str | None = None, interp: str = "spline") -> tuple[str, str | None]:
    """6-dof FLIRT of ``volume`` to ``reference``; optionally the resampled image.

    ``-usesqform`` starts from the transform the two headers imply (identity for volumes
    of one run; the right start for images on different grids, e.g. a re-prescribed run or
    a field-map scan, where FLIRT's own start would be the images' corners aligned).
    """
    args = ["flirt", "-in", volume, "-ref", reference, "-omat", out_mat, "-dof", "6",
            "-cost", cost, "-usesqform"]
    if search:
        args += ["-searchrx", "-10", "10", "-searchry", "-10", "10", "-searchrz", "-10", "10"]
    else:
        args.append("-nosearch")
    if out_image:
        args += ["-out", out_image, "-interp", interp]
    run(args)
    return _abs(out_mat), (_abs(out_image) if out_image else None)


def resample_volume(volume, motion_mat, reference, premat_base, postmat, warp=None,
                    interp: str = "bspline5", keep_warp: bool = False,
                    out_file: str = "corrected.nii.gz", jacobian=None,
                    pe_mat=None) -> tuple[str, str]:
    """ONE resampling of a BOLD volume: motion (FLIRT matrix) + TOPUP warp combined.

    premat P_i = premat_base @ M_i (exact matrix product); with ``pe_mat`` (the run's
    phase-encode correction F^-1, pecorr.py) P_i = premat_base @ F^-1 @ M_i -- an identity
    pe_mat changes nothing, bit for bit. With a warp,
    ``convertwarp --premat=P_i --warp1=W_k --postmat=Q`` builds the volume's single warp,
    which is applied once (apply_interpolation: a 5th-order B-spline by default, else
    applywarp). Without a warp (no distortion correction) P_i is applied directly.
    ``jacobian`` (TOPUP's Jacobian on the reference grid) then undoes the distortion's
    intensity pile-up/stretch: a voxel-wise product, no further interpolation; with a pe_mat,
    times det F = 1 / det(pe_mat), the volume change F adds (exactly 1 for the identity).
    Returns (corrected volume, P_i).
    """
    m = fslxfm.read_mat(motion_mat)
    jacobian_scale = 1.0
    if pe_mat is not None:
        pe = fslxfm.read_mat(pe_mat)
        m = fslxfm.concat(m, pe)
        jacobian_scale = 1.0 / float(np.linalg.det(pe[:3, :3]))
    p_i = fslxfm.concat(m, fslxfm.read_mat(premat_base))
    premat = _abs(fslxfm.write_mat("premat.mat", p_i))
    if warp:
        # The combined warp is temporary, so it is written uncompressed (FSL picks the format
        # from FSLOUTPUTTYPE, not from the name) and deleted after use.
        run(["convertwarp", f"--ref={reference}", f"--premat={premat}", f"--warp1={warp}",
             f"--postmat={postmat}", "--rel", "--relout", "--out=warp"],
            env={"FSLOUTPUTTYPE": "NIFTI"})
        written = sorted(Path.cwd().glob("warp.nii*"))
        if len(written) != 1:
            raise RuntimeError(f"convertwarp wrote {[p.name for p in written]}, expected one warp")
        warp_i = written[0]
        apply_interpolation(volume, reference, out_file, interp, warp=warp_i, jacobian=jacobian,
                            jacobian_scale=jacobian_scale)
        if not keep_warp:
            warp_i.unlink()
    else:
        if jacobian:
            raise ValueError("Jacobian modulation needs the distortion-correction warp")
        apply_interpolation(volume, reference, out_file, interp, premat=premat)
    return _abs(out_file), _abs(premat)


def merge_4d(volumes: list, out_file: str, tr: float | None) -> str:
    if tr:
        run(["fslmerge", "-tr", out_file, *volumes, f"{float(tr):.6f}"])
    else:
        run(["fslmerge", "-t", out_file, *volumes])
    return _abs(out_file)


def temporal_mean(img, out_file: str) -> str:
    run(["fslmaths", img, "-Tmean", out_file])
    return _abs(out_file)


def run_stem(bold) -> str:
    """The run's BIDS name without _bold.nii[.gz]: per-run outputs are named after it, because
    Pydra copies a split task's outputs into one folder and renames equal names "x.nii (1).gz",
    a name nibabel cannot open (found by test_fsl_pecorr, the first two-run test, 2026-12-09)."""
    name = Path(os.fspath(bold)).name
    return re.sub(r"(_bold)?\.nii(\.gz)?$", "", name)


def run_tr(bold) -> float | None:
    js = Path(re.sub(r"\.nii(\.gz)?$", ".json", os.fspath(bold)))
    if js.exists():
        tr = json.loads(js.read_text()).get("RepetitionTime")
        if tr:
            return float(tr)
    return image_info(bold).tr


# --------------------------------------------------------------------------- TOPUP
def _flirtsch_configs() -> set[str] | None:
    fsldir = os.environ.get("FSLDIR")
    if not fsldir:
        return None
    d = Path(fsldir) / "etc" / "flirtsch"
    return {p.name for p in d.glob("b02b0*.cnf")} if d.is_dir() else None


def _resolve_config(name: str) -> str:
    if os.path.sep in name or Path(name).is_file():
        return _abs(name)
    fsldir = os.environ.get("FSLDIR")
    if fsldir and (Path(fsldir) / "etc" / "flirtsch" / name).is_file():
        return str(Path(fsldir) / "etc" / "flirtsch" / name)
    return name  # topup looks in $FSLDIR/etc/flirtsch itself


def _topup_indices(n_vols: int, max_volumes: int, subset: str) -> list[int]:
    """The volumes of a field-map scan given to TOPUP: the first ``max_volumes`` ('first', what
    the pipeline uses), or the even / odd ones among the first 2 x max_volumes ('even', 'odd':
    two independent halves, for the field comparison's split-half noise estimate)."""
    n_vols, max_volumes = int(n_vols), int(max_volumes)
    if subset == "first":
        return list(range(min(max_volumes, n_vols)))
    if subset not in ("even", "odd"):
        raise ValueError(f"subset must be first, even or odd, not {subset!r}")
    if n_vols < 2:
        raise ValueError("a one-volume field-map scan cannot be split into halves")
    return list(range(0 if subset == "even" else 1, min(2 * max_volumes, n_vols), 2))


def prepare_topup(plan: dict, reference, max_volumes: int = 3, subset: str = "first") -> dict:
    """Merge TOPUP's input and write its --datain file.

    Volume order: the BOLD-polarity images first (the reference itself in the reverse
    scheme, the same-polarity field-map scan in the pair scheme), then the opposite ones.
    TOPUP aligns its undistorted space with volume 1, which is therefore the one whose
    warp (``same_index`` 0) corrects the BOLD. ``plan`` is the session's plan or one field
    group of it (same keys). ``subset``: which field-map volumes (_topup_indices).
    """
    scheme, tp = plan["scheme"], plan["topup"]
    if scheme not in ("pair", "reverse"):
        raise ValueError(f"prepare_topup: scheme {scheme!r}")
    pieces = []  # (file, n volumes, pe_dir, readout)
    if scheme == "reverse":
        r = plan["reference"]
        pieces.append((os.fspath(reference), 1, r["pe_dir"], r["readout"]))
    else:
        s = tp["same"]
        pieces.append((s["path"], min(max_volumes, s["n_vols"]), s["pe_dir"], s["readout"]))
    o = tp["opposite"]
    pieces.append((o["path"], min(max_volumes, o["n_vols"]), o["pe_dir"], o["readout"]))

    infos = [image_info(p) for p, *_ in pieces]
    if not same_grid(infos[0], infos[1]):
        raise ValueError(f"TOPUP inputs are not on one grid: {pieces[0][0]} vs {pieces[1][0]}")
    files, rows = [], []
    for i, ((path, n, pe, ro), info) in enumerate(zip(pieces, infos)):
        if info.n_vols > 1 and subset == "first":
            files.append(extract_volumes(path, 0, n, f"topup_in{i}.nii.gz"))
        elif info.n_vols > 1:
            idx = _topup_indices(info.n_vols, max_volumes, subset)
            parts = [extract_volumes(path, j, 1, f"topup_in{i}_{j:03d}.nii.gz") for j in idx]
            run(["fslmerge", "-t", f"topup_in{i}.nii.gz", *parts])
            files.append(_abs(f"topup_in{i}.nii.gz"))
            n = len(idx)
        else:
            files.append(os.fspath(path))
            n = 1
        rows += [fslxfm.datain_row(pe, info.affine, ro)] * n
    run(["fslmerge", "-t", "topup_imain.nii.gz", *files])
    Path("topup_datain.txt").write_text("\n".join(rows) + "\n")
    return {"imain": _abs("topup_imain.nii.gz"), "datain": _abs("topup_datain.txt"), "same_index": 0,
            "field_strength": plan["reference"].get("field_strength")}


def _topup_padding(info, factor: int) -> list[int] | None:
    """Voxels to add at the high end of each dimension to make it a multiple of ``factor``
    (TOPUP's largest subsampling). x only for images stored with det < 0: there FSL's x
    coordinate starts at voxel 0, so voxels added at the end change no coordinate (with
    det > 0 they would). None when x would need padding but cannot have it."""
    pad = [(-d) % factor for d in info.grid]
    if pad[0] and info.det > 0:
        return None
    return pad


def config_subsampling(name: str) -> int:
    """Largest --subsamp factor of a TOPUP config (read from the file when it can be found;
    else from the stock names: b02b0_4 -> 4, b02b0 / b02b0_2 -> 2, b02b0_1 -> 1)."""
    path = Path(_resolve_config(name))
    if path.is_file():
        for ln in path.read_text().splitlines():
            m = re.match(r"\s*--subsamp\s*=\s*([0-9,\s]+)", ln)
            if m:
                return max(int(x) for x in re.split(r"[,\s]+", m.group(1).strip()) if x)
    m = re.search(r"b02b0_(\d+)\.cnf$", name)
    if m:
        return int(m.group(1))
    return 2 if name.endswith("b02b0.cnf") else 1


_NTHR = {}


def topup_supports_nthr() -> bool:
    """Whether this topup has --nthr (multi-threading; listed in its --help since FSL 6.0.6)."""
    if "ok" not in _NTHR:
        try:
            out = run(["topup", "--help"], log=None, check=False)
            _NTHR["ok"] = "--nthr" in (out.stdout + out.stderr)
        except FileNotFoundError:
            _NTHR["ok"] = False
    return _NTHR["ok"]


def _crop_to(path, grid) -> None:
    img = nib.load(os.fspath(path))
    if tuple(img.shape[:3]) != tuple(grid):
        nx, ny, nz = grid
        nib.save(img.slicer[:nx, :ny, :nz], os.fspath(path))


def run_topup(imain, datain, config: str = "auto", threads: int = 0,
              field_strength: float | None = None) -> dict:
    """TOPUP with all per-volume outputs.

    ``config='auto'``: b02b0_7T.cnf for 7T data (``field_strength`` >= 6.5 T, from the BOLD
    sidecar) when FSL has it -- FSL's configuration for large and sharp distortions (on a
    synthetic 7T-like field it performed like the stock configs) -- otherwise the fastest
    stock configuration that needs at most one extra voxel
    per dimension. Any other config is used as given. Either way the input is padded (edge
    copy) to a multiple of the config's largest subsampling and every output is cropped back
    afterwards. ``threads=0`` means automatic: up to 8 threads when topup has --nthr (nothing
    else can run while TOPUP does), else 1.
    """
    info = image_info(imain)
    reason = "given in the settings"
    if config == "auto":
        available = _flirtsch_configs()
        cfg, pad = None, None
        if field_strength and field_strength >= 6.5 and available and "b02b0_7T.cnf" in available:
            pad = _topup_padding(info, config_subsampling("b02b0_7T.cnf"))
            if pad is not None:
                cfg, reason = "b02b0_7T.cnf", f"7T data ({field_strength:g} T)"
        if cfg is None:
            candidates = [c for c in ("b02b0_4.cnf", "b02b0_2.cnf", "b02b0.cnf")
                          if available is None or c in available]
            cfg, pad = "b02b0_1.cnf", [0, 0, 0]
            for c in candidates:
                p = _topup_padding(info, config_subsampling(c))
                if p is not None and max(p) <= 1:
                    cfg, pad = c, p
                    break
            reason = "fastest stock config for the grid"
    else:
        cfg = config
        pad = _topup_padding(info, config_subsampling(cfg))
        if pad is None:
            raise ValueError(
                f"{cfg} subsamples by {config_subsampling(cfg)}, but the grid {list(info.grid)} "
                "cannot be padded along x (image stored with det > 0); use topup_config: auto")
    src = os.fspath(imain)
    if any(pad):
        img = nib.load(src)
        data = np.asanyarray(img.dataobj)
        widths = [(0, p) for p in pad] + [(0, 0)] * (data.ndim - 3)
        padded = nib.Nifti1Image(np.pad(data, widths, mode="edge"), img.affine, img.header)
        nib.save(padded, "topup_imain_padded.nii.gz")
        src = _abs("topup_imain_padded.nii.gz")
    if not threads:
        threads = min(8, os.cpu_count() or 1) if topup_supports_nthr() else 1
    args = ["topup", f"--imain={src}", f"--datain={datain}", f"--config={_resolve_config(cfg)}",
            "--out=topup", "--fout=topup_field.nii.gz", "--iout=topup_corrected.nii.gz",
            "--dfout=topup_warp", "--rbmout=topup_rbm", "--jacout=topup_jac",
            "--logout=topup.log", "--verbose"]
    if int(threads) > 1:
        args.append(f"--nthr={int(threads)}")
    run(args)
    cwd = Path.cwd()
    n = info.n_vols
    warps = sorted(cwd.glob("topup_warp_*.nii.gz"), key=_natural_key)
    rbms = sorted(cwd.glob("topup_rbm_*.mat"), key=_natural_key)
    jacs = sorted(cwd.glob("topup_jac_*.nii.gz"), key=_natural_key)
    if not (len(warps) == len(rbms) == len(jacs) == n):
        raise RuntimeError(
            f"topup wrote {len(warps)} warps, {len(rbms)} matrices, {len(jacs)} Jacobians for "
            f"{n} input volumes (FSL >= 5.0.6 is needed for --dfout/--rbmout/--jacout)"
        )
    if any(pad):
        for p in [*warps, *jacs, "topup_field.nii.gz", "topup_corrected.nii.gz"]:
            _crop_to(p, info.grid)
    Path("topup_info.json").write_text(json.dumps({
        "config": cfg, "why": reason, "field_strength": field_strength,
        "padding": pad, "grid": list(info.grid), "threads": int(threads),
        "note": "topup_fieldcoef and topup_movpar refer to the padded grid" if any(pad) else "",
    }, indent=2) + "\n")
    return {
        "fieldcoef": _abs("topup_fieldcoef.nii.gz"), "movpar": _abs("topup_movpar.txt"),
        "field": _abs("topup_field.nii.gz"), "corrected": _abs("topup_corrected.nii.gz"),
        "warps": [_abs(w) for w in warps], "rbms": [_abs(r) for r in rbms],
        "jacobians": [_abs(j) for j in jacs], "log": _abs("topup.log"),
        "config": cfg, "info": _abs("topup_info.json"),
    }


def link_reference(reference, plan: dict, imain, same_index: int, warps: list, rbms: list,
                   jacobians: list, field, cost: str = "corratio",
                   jacobian_modulation: bool = False, interp: str = "bspline5") -> dict:
    """Connect the motion reference to TOPUP's warp for volume k.

    premat_base = B A (A: reference -> TOPUP volume k, both distorted alike; identity in the
    reverse scheme, where the reference is volume k), postmat = (B A)^-1. Also writes the
    session's distortion-correction warp on the reference grid, the undistorted reference
    (interpolated like the BOLD, with ``interp``, and Jacobian-modulated with
    ``jacobian_modulation``, like the BOLD), and TOPUP's field (Hz) and Jacobian moved onto
    the reference grid and position (trilinear: smooth maps).
    """
    k = int(same_index)
    b = fslxfm.read_mat(rbms[k])
    ref_to_topup = None
    if plan["scheme"] == "reverse":
        a = np.eye(4)
    else:
        tk = extract_volumes(imain, k, 1, "topup_volume_k.nii.gz")
        ref_to_topup, _ = flirt_rigid(reference, tk, "ref_to_topup.mat", cost=cost, search=True)
        a = fslxfm.read_mat(ref_to_topup)
    p0 = fslxfm.concat(a, b)
    premat_base = _abs(fslxfm.write_mat("premat_base.mat", p0))
    postmat = _abs(fslxfm.write_mat("postmat.mat", np.linalg.inv(p0)))
    warp = os.fspath(warps[k])
    run(["convertwarp", f"--ref={reference}", f"--premat={premat_base}", f"--warp1={warp}",
         f"--postmat={postmat}", "--rel", "--relout", "--out=sdc_warp.nii.gz"])
    # TOPUP's Jacobian for volume k lives in its undistorted space; postmat moves it (like the
    # field) to the reference's position: J_out(y) = J_k(B A y), the same for every volume,
    # since the per-volume motion is rigid (determinant 1)
    run(["applywarp", f"--in={jacobians[k]}", f"--ref={reference}", f"--premat={postmat}",
         "--interp=trilinear", "--datatype=float", "--out=sdc_jacobian.nii.gz"])
    run(["applywarp", f"--in={field}", f"--ref={reference}", f"--premat={postmat}",
         "--interp=trilinear", "--datatype=float", "--out=topup_field_on_reference.nii.gz"])
    apply_interpolation(reference, reference, "reference_undistorted.nii.gz", interp,
                        warp=_abs("sdc_warp.nii.gz"),
                        jacobian=_abs("sdc_jacobian.nii.gz") if jacobian_modulation else None)
    return {
        "premat_base": _abs(premat_base), "postmat": _abs(postmat), "warp": _abs(warp),
        "sdc_warp": _abs("sdc_warp.nii.gz"),
        "reference_undistorted": _abs("reference_undistorted.nii.gz"),
        "jacobian": _abs("sdc_jacobian.nii.gz"),
        "field_hz": _abs("topup_field_on_reference.nii.gz"),
        "ref_to_topup": ref_to_topup,
    }


def identity_link() -> dict:
    eye = np.eye(4)
    return {"premat_base": _abs(fslxfm.write_mat("premat_base.mat", eye)),
            "postmat": _abs(fslxfm.write_mat("postmat.mat", eye))}


def identity_pe_correction(prefix: str = "pecorr") -> tuple[str, str]:
    """pe_correction off: an identity F^-1 (changes nothing) and a report saying so."""
    mat = _abs(fslxfm.write_mat(f"{prefix}.mat", np.eye(4)))
    Path(f"{prefix}.json").write_text(json.dumps({"enabled": False}) + "\n")
    return mat, _abs(f"{prefix}.json")


# --------------------------------------------------------------------------- field groups
def world_pose(link, moving_img, fixed_img) -> dict:
    """The head's rotation and displacement from the fixed (session) reference's position to
    the moving (group) reference's, in world (scanner) axes, from a FLIRT matrix ``link``
    that maps the moving image's scaled-voxel mm onto the fixed image's: rotations about x
    (pitch), y (roll) and z (yaw), R = Rz Ry Rx, and how far the fixed grid's centre moved."""
    def frame(path):
        info = image_info(path)
        return info, fslxfm.scaled_voxel_matrix(info.shape, info.zooms, info.affine)

    mi, ms = frame(moving_img)
    fi, fs = frame(fixed_img)
    lk = fslxfm.read_mat(link) if isinstance(link, (str, os.PathLike)) else np.asarray(link, float)
    # world of the moving image -> world of the fixed one; its inverse is the head's motion
    w = fi.affine @ np.linalg.inv(fs) @ lk @ ms @ np.linalg.inv(mi.affine)
    p = np.linalg.inv(w)
    r = p[:3, :3]
    c = fi.affine @ np.append((np.asarray(fi.grid, float) - 1) / 2.0, 1.0)
    shift = (p @ c - c)[:3]
    angle = float(np.degrees(np.arccos(np.clip((np.trace(r) - 1.0) / 2.0, -1.0, 1.0))))
    return {"pitch_deg": float(np.degrees(np.arctan2(r[2, 1], r[2, 2]))),
            "roll_deg": float(np.degrees(np.arcsin(np.clip(-r[2, 0], -1.0, 1.0)))),
            "yaw_deg": float(np.degrees(np.arctan2(r[1, 0], r[0, 0]))),
            "rotation_deg": angle, "centre_shift_mm": float(np.linalg.norm(shift))}


def stage_files(files: list, names: list) -> list:
    """Hard links (else copies) of ``files`` under ``names`` in the working folder (None stays
    None). A workflow that returns files of several field groups must not hold two files of
    one name: Pydra collects a workflow's outputs into one folder and renames the second one
    'x.nii (1).gz', which nibabel and FSL cannot read (see run_stem)."""
    out = []
    for f, name in zip(files, names):
        if f is None:
            out.append(None)
            continue
        dst = Path(name)
        if dst.exists():
            dst.unlink()
        try:
            os.link(os.fspath(f), dst)
        except OSError:
            import shutil

            shutil.copy2(os.fspath(f), dst)
        out.append(_abs(dst))
    return out


def group_file_name(label: str, role: str, src) -> str:
    """fmapid-<label>_<role> with the source's extension (.nii.gz kept whole)."""
    name = Path(os.fspath(src)).name
    ext = ".nii.gz" if name.endswith(".nii.gz") else Path(name).suffix
    return f"fmapid-{label}_{role}{ext}"


def topup_field_of(topup_files: list) -> str:
    """TOPUP's field (--fout) among a TOPUP run's files."""
    hits = [f for f in topup_files if Path(os.fspath(f)).name == "topup_field.nii.gz"]
    if len(hits) != 1:
        raise ValueError(f"no single topup_field.nii.gz among {[Path(os.fspath(f)).name for f in topup_files]}")
    return os.fspath(hits[0])


def group_links(groups: list, references: list, premat_bases: list, postmats: list, warps: list,
                undistorted: list, link_jacobians: list, link_fields: list, topup_jacobians: list,
                topup_fields: list, same_indices: list, cost: str = "normcorr",
                jacobian_modulation: bool = False, interp: str = "bspline5") -> dict:
    """sdc_fields nearest: each field group's link to the session's head position, and its maps
    there (the lists are in group order, as the plan's field_groups).

    L_g: a 6-dof FLIRT of the group's undistorted reference to the session's undistorted
    reference -- both corrected with their own fields, so the registration sees one anatomy,
    not two distortions; the identity for the session's own group. The postmat of the group's
    runs is Q_g = L_g (B_g A_g)^-1. TOPUP's Jacobian and field of each group are moved onto the
    session reference grid with Q_g (one trilinear resampling: J(y) = J_k(B_g A_g L_g^-1 y),
    as link_reference does with (B A)^-1); for the session's group they are link_reference's
    own maps, so a session with one group is processed exactly as with one field. Also each
    group's reference corrected through its own chain into the session's position (QC: it
    should look like the session's undistorted reference) and its head pose relative to it.
    """
    s = next(i for i, g in enumerate(groups) if g["session"])
    ref_s = os.fspath(references[s])
    out = {k: [] for k in ("postmats", "jacobians", "fields", "links", "in_session")}
    summary = []
    for g, grp in enumerate(groups):
        tag = f"group{g + 1:02d}"
        if g == s:
            link = _abs(fslxfm.write_mat(f"{tag}_link.mat", np.eye(4)))
            q, jac, fld, ins = _abs(postmats[g]), _abs(link_jacobians[g]), _abs(link_fields[g]), \
                _abs(undistorted[g])
        else:
            link, _ = flirt_rigid(undistorted[g], undistorted[s], f"{tag}_link.mat", cost=cost,
                                  search=True)
            q = _abs(fslxfm.write_mat(f"{tag}_postmat.mat", fslxfm.concat(
                fslxfm.read_mat(postmats[g]), fslxfm.read_mat(link))))
            k = int(same_indices[g])
            jac, fld = _abs(f"{tag}_sdc_jacobian.nii.gz"), _abs(f"{tag}_field_on_reference.nii.gz")
            for src, dst in ((topup_jacobians[g][k], jac), (topup_fields[g], fld)):
                run(["applywarp", f"--in={src}", f"--ref={ref_s}", f"--premat={q}",
                     "--interp=trilinear", "--datatype=float", f"--out={dst}"])
            run(["convertwarp", f"--ref={ref_s}", f"--premat={premat_bases[g]}",
                 f"--warp1={warps[g]}", f"--postmat={q}", "--rel", "--relout",
                 f"--out={tag}_warp_to_session.nii.gz"])
            ins = _abs(f"{tag}_reference_in_session.nii.gz")
            apply_interpolation(references[g], ref_s, ins, interp,
                                warp=_abs(f"{tag}_warp_to_session.nii.gz"),
                                jacobian=jac if jacobian_modulation else None)
        for k_, v in (("postmats", q), ("jacobians", jac), ("fields", fld), ("links", link),
                      ("in_session", ins)):
            out[k_].append(v)
        summary.append({"label": grp["label"], "session": g == s,
                        "reference": grp["reference"]["name"],
                        "field_map_scans": [grp["topup"]["opposite"]["name"]]
                        + ([grp["topup"]["same"]["name"]] if grp["topup"].get("same") else []),
                        "runs": grp["runs"], "link": fslxfm.read_mat(link).tolist(),
                        "pose_vs_session": world_pose(link, undistorted[g], undistorted[s])})
    Path("field_groups.json").write_text(json.dumps(summary, indent=2) + "\n")
    out["summary"] = summary
    out["summary_file"] = _abs("field_groups.json")
    return out


def split_half_reason(group: dict, method: str, n_volumes: int) -> str | None:
    """Why a field group's split-half noise estimate cannot be made (None: it can). Each half
    needs its own field-map volumes and, in the reverse scheme, its own reference image (the
    even or odd half of the motion reference's aligned volumes)."""
    tp = group["topup"]
    if any(int(x["n_vols"]) < 2 for x in [tp["opposite"]] + ([tp["same"]] if tp.get("same") else [])):
        return "its field-map scan has a single volume"
    if group["scheme"] == "reverse" and (method != "mean" or int(n_volumes) < 2):
        return "its motion reference is a single volume (reference_method middle)"
    return None


def half_means(images: list) -> tuple[str, str]:
    """Means of the even- and of the odd-numbered images: two independent halves of a motion
    reference's aligned volumes (the field comparison's split-half noise estimate)."""
    paths = [os.fspath(i) for i in images]
    if len(paths) < 2:
        raise ValueError("two halves need at least two volumes")
    return (_abs(mean_image(paths[0::2], "mean_even.nii.gz")),
            _abs(mean_image(paths[1::2], "mean_odd.nii.gz")))


def compose_mats(first, then, out_file: str = "composed.mat") -> str:
    """FLIRT matrix ``first`` followed by ``then`` (then @ first)."""
    return _abs(fslxfm.write_mat(out_file, fslxfm.concat(fslxfm.read_mat(first),
                                                          fslxfm.read_mat(then))))


def resample_onto(image, reference, matrix, out_file: str) -> str:
    """A smooth map (a field, a Jacobian) moved onto the reference grid by a FLIRT matrix
    (applywarp --premat, trilinear), as link_reference moves TOPUP's maps."""
    run(["applywarp", f"--in={image}", f"--ref={reference}", f"--premat={matrix}",
         "--interp=trilinear", "--datatype=float", f"--out={out_file}"])
    return _abs(out_file)


# --------------------------------------------------------------------------- motion
def motion_tsv(mats: list, reference, out_file: str = "motion.tsv", link=None) -> str:
    """The motion table of a run from its FLIRT matrices (volume -> reference), about the
    reference's centre; with ``link`` (sdc_fields nearest: the run's group -> the session
    reference) each matrix is followed by it, so the table is relative to the session's
    reference like every other run's."""
    info = image_info(reference)
    centre = fslxfm.image_centre_mm(info.shape, info.zooms, info.affine)
    ms = [fslxfm.read_mat(m) for m in mats]
    if link is not None:
        lk = fslxfm.read_mat(link)
        ms = [fslxfm.concat(m, lk) for m in ms]
    table = fslxfm.motion_table(ms, centre)
    return _abs(fslxfm.write_tsv(out_file, table))


def mean_of(images: list, out_file: str = "mean.nii.gz") -> str:
    return mean_image([os.fspath(i) for i in images], out_file)
