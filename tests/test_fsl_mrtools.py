"""dofmricnap mrtools with real FSL: the transforms written for mrTools reproduce FSL's own
geometry exactly, and FLIRT's estimates written that way are the true head motion.

A phantom is moved by known rigid motions, on the reference's grid and on another, oblique
and shifted grid (as a re-prescribed run would be), in both storage orientations. FLIRT
estimates each volume -> reference matrix as dofmricnap does (steps.flirt_rigid), and the
export turns it into an mrTools transform (mrtools.mrtools_transform). Two checks:

- exact, independent of FLIRT's precision: resampling the volume with that transform the way
  mrTools' warpAffine3 does (synth.warp_affine3, = MATLAB's to 5e-8) gives what FSL's own
  applywarp gives with FLIRT's matrix (--premat, trilinear);
- FLIRT's estimate against the true motion, computed from the world geometry alone: a
  displacement in mm over the head. On this phantom FLIRT is 0.18-0.32 mm off (FSL 6.0.7.24 on macOS,
  2026-12-08, FSL 6.0.7.24); a convention error would be at least as large as the motion
  (1.6-6.8 mm here).

Needs FSL (FSLDIR; ~1 min). Writes validation/out/fsl_mrtools.json.
"""

import json
import os
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

FSLDIR = os.environ.get("FSLDIR")
if not FSLDIR or not (Path(FSLDIR) / "bin" / "flirt").exists():
    pytest.skip("needs FSL (FSLDIR with bin/flirt)", allow_module_level=True)
pytestmark = pytest.mark.fsl

from dofmricnap import fslxfm  # noqa: E402
from dofmricnap import mrtools as mt  # noqa: E402
from dofmricnap.fslrun import run  # noqa: E402
from dofmricnap.steps import flirt_rigid  # noqa: E402
from synth import Phantom, make_affine, rigid, save_nifti, truth_image, warp_affine3  # noqa: E402

REPORTS = Path(__file__).resolve().parents[1] / "validation" / "out"
RESULTS: dict = {}
P = np.array([[0.0, 1, 0, 1], [1, 0, 0, 1], [0, 0, 1, 1], [0, 0, 0, 1]])


def _oblique(shape, vox, radiological, deg, shift=(0.0, 0.0, 0.0)):
    a = make_affine(shape, vox, radiological)
    t = np.radians(deg)
    r = np.eye(4)
    r[1:3, 1:3] = [[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]
    a = r @ a
    a[:3, 3] += shift
    return a


def _true_transform(a_ref, a_vol, pose_ref, pose_vol):
    v = np.linalg.inv(a_vol) @ pose_vol @ np.linalg.inv(pose_ref) @ a_ref
    return P @ v @ np.linalg.inv(P)


def _interior(t, shape, margin=1.0):
    """Reference voxels whose position in the volume (by mrTools transform t) lies at least
    ``margin`` voxels inside it, where both resamplings are free of edge rules."""
    v = np.linalg.inv(P) @ np.asarray(t, float) @ P              # 0-based (i, j, k)
    i, j, k = np.meshgrid(*[np.arange(n, dtype=float) for n in shape], indexing="ij")
    q = v @ np.stack([i.ravel(), j.ravel(), k.ravel(), np.ones(i.size)])
    hi = np.asarray(shape, float)[:, None] - 1.0 - margin
    return np.all((q[:3] >= margin) & (q[:3] <= hi), axis=0).reshape(shape)


@pytest.mark.parametrize("radiological", [True, False])
def test_flirt_estimates_as_mrtools_transforms(tmp_path, monkeypatch, radiological):
    monkeypatch.chdir(tmp_path)
    shape, vox = (48, 52, 34), (2.5, 2.5, 2.5)
    rng = np.random.default_rng(11)
    ph = Phantom(seed=1)
    a_ref = _oblique(shape, vox, radiological, 12.0)
    grids = {"reference grid": a_ref,
             "other grid": _oblique(shape, vox, radiological, 16.0, (1.5, -1.0, 2.0))}
    pose_ref = rigid(0.5, -0.3, 0.2, 1.0, -0.5, 0.8)
    ref_data = truth_image(ph, shape, a_ref, pose_ref)
    ref = save_nifti(ref_data + rng.normal(0, 0.5, shape), a_ref, tmp_path / "ref.nii.gz")
    head = ref_data > 50                                   # where the errors are measured
    r_, c_, s_ = np.nonzero(head)
    u = np.stack([c_ + 1.0, r_ + 1.0, s_ + 1.0, np.ones(r_.size)])   # mrTools (col, row, slice)
    poses = [rigid(1.5, -1.0, 0.8, 2.0, -1.5, 1.2), rigid(-1.2, 0.9, -0.6, -1.8, 1.1, -2.0),
             rigid(2.0, 1.5, -1.0, 3.0, 2.0, -1.0)]
    s_ref = mt.fsl_scale(nib.load(str(ref)))
    case = "radiological (det < 0)" if radiological else "neurological (det > 0)"
    RESULTS[case] = rows = []
    for grid, a_vol in grids.items():
        for k, pose in enumerate(poses):
            name = f"{grid[0]}{k}"
            vol = save_nifti(truth_image(ph, shape, a_vol, pose) + rng.normal(0, 0.5, shape),
                             a_vol, tmp_path / f"vol_{name}.nii.gz")
            mat, _ = flirt_rigid(str(vol), str(ref), out_mat=f"m_{name}.mat")
            got = mt.mrtools_transform(fslxfm.read_mat(mat), s_ref, mt.fsl_scale(nib.load(str(vol))))
            want = _true_transform(a_ref, a_vol, pose_ref, pose)
            d_mm = np.linalg.norm(((got - want) @ u)[:3], axis=0) * vox[0]
            moved_mm = np.linalg.norm(((want - np.eye(4)) @ u)[:3], axis=0) * vox[0]
            # exact: FSL's resampling with FLIRT's matrix vs mrTools' with the written transform
            run(["applywarp", f"--in={vol}", f"--ref={ref}", f"--premat={mat}",
                 "--interp=trilinear", "--datatype=float", f"--out=fsl_{name}"])
            fsl = np.asarray(nib.load(str(next(tmp_path.glob(f"fsl_{name}.nii*")))).dataobj, dtype=float)
            ours = warp_affine3(np.asarray(nib.load(str(vol)).dataobj, dtype=float), got)
            inside = _interior(got, shape)
            rows.append({"grid": grid, "volume": k,
                         "vs_applywarp_max_abs_diff_over_max":
                             float(np.abs(ours - fsl)[inside].max() / np.abs(fsl[inside]).max()),
                         "vs_applywarp_voxels": int(inside.sum()),
                         "error_mm_rms": float(np.sqrt(np.mean(d_mm ** 2))),
                         "error_mm_max": float(d_mm.max()),
                         "voxel_shift_mm_rms": float(np.sqrt(np.mean(moved_mm ** 2)))})
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "fsl_mrtools.json").write_text(json.dumps(RESULTS, indent=2) + "\n")
    print(json.dumps({case: rows}, indent=2))
    for r in rows:
        # the conversion reproduces FSL's own geometry (both orientations, both grids)
        assert r["vs_applywarp_voxels"] > 0.5 * np.prod(shape), r
        assert r["vs_applywarp_max_abs_diff_over_max"] < 1e-4, r
        # FLIRT's estimate is the true motion up to FLIRT's precision; a convention error
        # would be at least as large as the motion
        assert r["voxel_shift_mm_rms"] > 1.0, r
        assert r["error_mm_rms"] < 0.5 and r["error_mm_max"] < 1.0, r
