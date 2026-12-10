"""dofmricnap's B-spline resampling (bspline.py) against FSL itself, on convertwarp's warps.

The geometry is FSL's -- convertwarp builds the per-volume warp, bspline.py only reads it --
so degree 1 must reproduce applywarp --interp=trilinear (FSL's relative-warp and FLIRT-matrix
conventions, for both storage orientations), and degree 3 should reproduce applywarp
--interp=spline, FSL's cubic B-spline: the same interpolant computed by independent code,
which checks the prefilter and the weights. Degree 5 (the default) is compared and recorded.

Needs FSL (FSLDIR; seconds). Writes validation/out/fsl_bspline.json.
"""

import json
import os
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

FSLDIR = os.environ.get("FSLDIR")
if not FSLDIR or not (Path(FSLDIR) / "bin" / "applywarp").exists():
    pytest.skip("needs FSL (FSLDIR with bin/applywarp)", allow_module_level=True)
pytestmark = pytest.mark.fsl

from dofmricnap import bspline as bs  # noqa: E402
from dofmricnap import fslxfm  # noqa: E402
from dofmricnap.fslrun import run  # noqa: E402
from synth import Phantom, make_affine, rigid, save_nifti, truth_image  # noqa: E402

REPORTS = Path(__file__).resolve().parents[1] / "validation" / "out"
RESULTS: dict = {}


def _oblique(shape, vox, radiological, deg=12.0):
    a = make_affine(shape, vox, radiological)
    t = np.radians(deg)
    r = np.eye(4)
    r[1:3, 1:3] = [[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]
    return r @ a


def _centred_rigid(shape, vox, aff, *params):
    """A FLIRT-style matrix (scaled-voxel mm) that rotates about the image centre."""
    t = np.eye(4)
    t[:3, 3] = fslxfm.image_centre_mm(shape, vox, aff)
    return t @ rigid(*params) @ np.linalg.inv(t)


def _load(f):
    return np.asarray(nib.load(str(f)).dataobj, dtype=float)


def _interior(coords, shape, margin):
    hi = np.asarray(shape[:3], dtype=float)[:, None] - 1.0 - margin
    return np.all((coords >= margin) & (coords <= hi), axis=0).reshape(shape[:3])


def _compare(mine, fsl, mask) -> dict:
    d = mine[mask] - fsl[mask]
    return {"max_abs_diff_over_max": float(np.abs(d).max() / np.abs(fsl[mask]).max()),
            "rms_diff_over_std": float(np.sqrt(np.mean(d ** 2)) / fsl[mask].std()),
            "n_voxels": int(mask.sum())}


@pytest.mark.parametrize("radiological", [True, False])
def test_bspline_against_applywarp(tmp_path, monkeypatch, radiological):
    monkeypatch.chdir(tmp_path)
    shape, vox = (48, 52, 34), (2.5, 2.5, 2.5)
    aff = _oblique(shape, vox, radiological)
    rng = np.random.default_rng(7)
    head = truth_image(Phantom(seed=1), shape, aff, rigid(1.0, -2.0, 0.5, 2.0, 1.0, -3.0))
    data = head + rng.normal(0, 2.0, shape)                    # fine detail at every frequency
    vol = save_nifti(data, aff, tmp_path / "vol.nii.gz")
    # a TOPUP-like warp (FSL relative, mm): mostly along y, with an x part so that FSL's x flip
    # for det > 0 matters; plus a premat and a postmat, as dofmricnap gives convertwarp
    i, j, k = np.meshgrid(*[np.arange(n, dtype=float) for n in shape], indexing="ij")
    bump = np.exp(-(((i - 26) / 7) ** 2 + ((j - 30) / 8) ** 2 + ((k - 15) / 6) ** 2))
    w = np.stack([1.5 * bump, 4.0 * bump + 0.5 * np.sin(i / 9.0), 0.3 * bump], axis=3)
    warp1 = save_nifti(w, aff, tmp_path / "warp1.nii.gz")
    p = _centred_rigid(shape, vox, aff, 1.2, -0.9, 0.6, 2.0, -1.5, 1.8)
    q = _centred_rigid(shape, vox, aff, -0.5, 0.4, 0.3, -0.8, 0.6, -0.5)
    fslxfm.write_mat("p.mat", p)
    fslxfm.write_mat("q.mat", q)
    run(["convertwarp", f"--ref={vol}", "--premat=p.mat", f"--warp1={warp1}", "--postmat=q.mat",
         "--rel", "--relout", "--out=warp_i"])
    ref_img, vol_img = nib.load(str(vol)), nib.load(str(vol))
    coords = bs.coords_from_warp(nib.load("warp_i.nii.gz"), ref_img, vol_img)
    fsl = {}
    for interp in ("trilinear", "spline"):
        run(["applywarp", f"--in={vol}", f"--ref={vol}", "--warp=warp_i.nii.gz", "--rel",
             f"--interp={interp}", "--datatype=float", f"--out=fsl_{interp}"])
        fsl[interp] = _load(f"fsl_{interp}.nii.gz")
    mine, seconds = {}, {}
    for degree in (1, 3, 5):
        t0 = time.time()
        bs.resample(vol, vol, f"mine_{degree}.nii.gz", warp="warp_i.nii.gz", degree=degree)
        seconds[degree] = time.time() - t0
        mine[degree] = _load(f"mine_{degree}.nii.gz")
    near, deep = _interior(coords, shape, 2), _interior(coords, shape, 10)
    # the premat alone (dofmricnap without distortion correction)
    run(["applywarp", f"--in={vol}", f"--ref={vol}", "--premat=p.mat", "--interp=trilinear",
         "--datatype=float", "--out=fsl_premat"])
    bs.resample(vol, vol, "mine_premat.nii.gz", matrix="p.mat", degree=1)
    near_m = _interior(bs.coords_from_matrix(p, ref_img, vol_img), shape, 2)
    case = "radiological (det < 0)" if radiological else "neurological (det > 0)"
    RESULTS[case] = r = {
        "degree1_vs_applywarp_trilinear": _compare(mine[1], fsl["trilinear"], near),
        "degree1_vs_applywarp_trilinear_premat_only": _compare(_load("mine_premat.nii.gz"),
                                                               _load("fsl_premat.nii.gz"), near_m),
        "degree3_vs_applywarp_spline": _compare(mine[3], fsl["spline"], deep),
        "degree5_vs_applywarp_spline": _compare(mine[5], fsl["spline"], deep),
        "degree5_vs_degree3": _compare(mine[5], mine[3], deep),
        "seconds_per_volume": {str(d): round(s, 3) for d, s in seconds.items()},
        "grid": list(shape),
    }
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "fsl_bspline.json").write_text(json.dumps(RESULTS, indent=2) + "\n")
    print(json.dumps({case: r}, indent=2))
    # the geometry is FSL's: trilinear interpolation agrees to float precision
    assert r["degree1_vs_applywarp_trilinear"]["max_abs_diff_over_max"] < 1e-4
    assert r["degree1_vs_applywarp_trilinear_premat_only"]["max_abs_diff_over_max"] < 1e-4
    # FSL's spline is a cubic B-spline: the same interpolant away from the edges
    assert r["degree3_vs_applywarp_spline"]["rms_diff_over_std"] < 0.01
    # the quintic differs from the cubic only in the finest detail
    assert 1e-4 < r["degree5_vs_applywarp_spline"]["rms_diff_over_std"] < 0.2
