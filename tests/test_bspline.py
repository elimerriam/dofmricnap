"""bspline.py: the 5th-order B-spline resampling that is dofmricnap's default final
interpolation (the default since 2026-12-08).

Here, without FSL: the spline passes through every voxel value and reproduces polynomials up
to its degree exactly (so prefilter and weights are right); edges follow ITK's convention;
degree 1 is trilinear interpolation; the geometry follows FSL's scaled-voxel convention for
FLIRT matrices and relative warps, for both storage orientations, and a known head motion is
undone. Against FSL itself (degree 1 = applywarp trilinear, degree 3 ~ applywarp spline, on
convertwarp's warps): tests/test_fsl_bspline.py, with real FSL.
"""

import nibabel as nib
import numpy as np
import pytest

from dofmricnap import bspline as bs
from dofmricnap import fslxfm
from synth import Phantom, fsl_true_matrix, make_affine, rigid, save_nifti, truth_image


def _oblique(shape, vox, radiological=True, deg=15.0):
    a = make_affine(shape, vox, radiological)
    t = np.radians(deg)
    r = np.eye(4)
    r[1:3, 1:3] = [[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]
    return r @ a


# --------------------------------------------------------------------------- the spline itself
@pytest.mark.parametrize("degree", [1, 3, 5])
@pytest.mark.parametrize("shape", [(12, 13, 9), (2, 3, 5)])
def test_passes_through_every_voxel(degree, shape):
    d = np.random.default_rng(0).normal(size=shape)
    out = bs.evaluate(bs.bspline_coefficients(d, degree), bs.voxel_grid(shape), degree)
    assert np.abs(out.reshape(shape) - d).max() < 1e-12


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_reproduces_polynomials_up_to_its_degree(axis):
    """Away from the edges (the mirror boundary perturbs a polynomial there, and the effect
    decays as 0.43^distance), a degree-n spline reproduces degree-n polynomials exactly and
    not degree n+1 ones -- which checks the prefilter's poles and the weights."""
    rng = np.random.default_rng(1)
    shape = [8, 8, 8]
    shape[axis] = 110
    t = bs.voxel_grid(shape)[axis] / 109.0
    pts = rng.uniform(3, 4, (3, 2000))
    pts[axis] = rng.uniform(45, 64, 2000)
    tp = pts[axis] / 109.0
    for degree, poly in ((3, lambda x: x ** 3 - 0.5 * x ** 2 + 0.2), (5, lambda x: x ** 5 - 0.5 * x ** 3 + 0.25 * x)):
        c = bs.bspline_coefficients(poly(t).reshape(shape), degree)
        assert np.abs(bs.evaluate(c, pts, degree) - poly(tp)).max() < 1e-12
    c = bs.bspline_coefficients((t ** 5).reshape(shape), 3)            # a cubic cannot
    assert np.abs(bs.evaluate(c, pts, 3) - tp ** 5).max() > 1e-9


def test_weights():
    x = np.random.default_rng(2).uniform(-3, 10, 500)
    for degree in (1, 3, 5):
        first, w = bs.bspline_weights(x, degree)
        assert w.shape == (500, degree + 1) and np.abs(w.sum(axis=1) - 1).max() < 1e-14
        assert np.all(w >= 0) and np.all(first == np.floor(x) - (degree - 1) // 2)
    f, w1 = bs.bspline_weights(np.array([2.25]), 1)
    assert f[0] == 2 and np.allclose(w1, [[0.75, 0.25]])
    # symmetric: the weights for a fraction t are those for 1 - t reversed
    _, wa = bs.bspline_weights(np.array([4.3]), 5)
    _, wb = bs.bspline_weights(np.array([4.7]), 5)
    assert np.allclose(wa[0], wb[0][::-1])


def test_degree_1_is_trilinear():
    rng = np.random.default_rng(3)
    d = rng.normal(size=(9, 10, 8))
    p = rng.uniform(0, 7, (3, 400))
    i = np.floor(p).astype(int)
    t = p - i
    want = np.zeros(400)
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                want += ((t[0] if a else 1 - t[0]) * (t[1] if b else 1 - t[1]) * (t[2] if c else 1 - t[2])
                         * d[i[0] + a, i[1] + b, i[2] + c])
    assert np.abs(bs.evaluate(bs.bspline_coefficients(d, 1), p, 1) - want).max() < 1e-13


def test_edges_mirror_within_half_a_voxel_then_zero():
    rng = np.random.default_rng(4)
    d = rng.normal(size=(10, 11, 7))
    c = bs.bspline_coefficients(d, 5)
    for axis, n in enumerate(d.shape):
        p = np.tile(np.array([[4.2], [5.1], [3.3]]), (1, 4))
        p[axis] = [-0.3, 0.3, n - 1 + 0.4, n - 1 - 0.4]
        v = bs.evaluate(c, p, 5)
        assert abs(v[0] - v[1]) < 1e-12 and abs(v[2] - v[3]) < 1e-12    # mirror symmetric
        q = np.tile(np.array([[4.2], [5.1], [3.3]]), (1, 2))
        q[axis] = [-0.51, n - 0.49]
        assert np.all(bs.evaluate(c, q, 5) == 0.0)                     # beyond half a voxel
    const = bs.bspline_coefficients(np.full((6, 7, 5), 3.5), 5)
    p = rng.uniform(-0.5, 4.5, (3, 300))
    assert np.allclose(bs.evaluate(const, p, 5), 3.5, atol=1e-12)


def test_whole_voxel_shift_is_exact_and_sharper_kernels_keep_more_detail():
    rng = np.random.default_rng(5)
    d = rng.normal(size=(40, 40, 40))
    u = bs.voxel_grid(d.shape)
    shifted = bs.evaluate(bs.bspline_coefficients(d, 5), u + np.array([[2.0], [-1.0], [3.0]]), 5)
    assert np.allclose(shifted.reshape(d.shape)[5:-5, 5:-5, 5:-5], d[7:-3, 4:-6, 8:-2], atol=1e-12)
    # white noise moved by half a voxel along every axis: the share of its variance kept is
    # (1/2)^3 for trilinear interpolation and grows with the degree
    kept = {}
    for degree in (1, 3, 5):
        out = bs.evaluate(bs.bspline_coefficients(d, degree), u + 0.5, degree).reshape(d.shape)
        kept[degree] = out[8:-8, 8:-8, 8:-8].var() / d[8:-8, 8:-8, 8:-8].var()
    assert kept[1] == pytest.approx(0.125, rel=0.05)
    assert kept[1] < kept[3] < kept[5] < 1.0


# --------------------------------------------------------------------------- FSL geometry
@pytest.mark.parametrize("radiological", [True, False])
def test_identity_and_matrix_warp_consistency(radiological):
    shape, vox = (14, 16, 10), (2.0, 2.0, 2.5)
    aff = _oblique(shape, vox, radiological)
    img = nib.Nifti1Image(np.zeros(shape, np.float32), aff)
    img.header.set_sform(aff, code=1)
    img.header.set_qform(aff, code=1)
    grid = bs.voxel_grid(shape)
    assert np.allclose(bs.coords_from_matrix(np.eye(4), img, img), grid)
    zero = nib.Nifti1Image(np.zeros(shape + (3,), np.float32), aff)
    assert np.allclose(bs.coords_from_warp(zero, img, img), grid)
    # a FLIRT matrix and the relative warp that encodes the same mapping give the same positions
    centre = fslxfm.image_centre_mm(shape, vox, aff)
    t = np.eye(4)
    t[:3, 3] = centre
    m = t @ rigid(1.2, -0.8, 0.5, 2.0, -1.5, 3.0) @ np.linalg.inv(t)
    s = fslxfm.scaled_voxel_matrix(shape, vox, aff)
    x_ref = s[:3, :3] @ grid + s[:3, 3:4]
    disp = (np.linalg.inv(m)[:3, :3] @ x_ref + np.linalg.inv(m)[:3, 3:4]) - x_ref
    warp = nib.Nifti1Image(disp.T.reshape(shape + (3,)).astype(np.float64), aff)
    assert np.allclose(bs.coords_from_warp(warp, img, img), bs.coords_from_matrix(m, img, img), atol=1e-9)
    if not radiological:                     # FSL counts x from the other side for det > 0
        assert np.allclose(s[0], [-vox[0], 0, 0, (shape[0] - 1) * vox[0]])


@pytest.mark.parametrize("radiological", [True, False])
def test_known_head_motion_is_undone(tmp_path, radiological):
    """The phantom at two head poses: resampling volume i with the FLIRT matrix that maps it
    onto the reference (synth.fsl_true_matrix, the convention real FLIRT was validated
    against) gives the reference image; the inverse matrix does not."""
    ph = Phantom(seed=3)
    shape, vox = (64, 72, 40), (2.5, 2.5, 2.5)          # the field of view holds the whole head
    aff = _oblique(shape, vox, radiological, deg=10.0)
    pose_ref, pose_i = np.eye(4), rigid(2.0, -1.5, 1.0, 3.0, -2.0, 2.5)
    truth = truth_image(ph, shape, aff, pose_ref)
    vol = save_nifti(truth_image(ph, shape, aff, pose_i), aff, tmp_path / "vol.nii.gz")
    ref = save_nifti(truth, aff, tmp_path / "ref.nii.gz")
    m = fsl_true_matrix(aff, shape, vox, pose_i, pose_ref)
    mask = truth > 30
    errs = {}
    for name, mat in (("right", m), ("inverse", np.linalg.inv(m))):
        for degree in (1, 5):
            out = bs.resample(vol, ref, tmp_path / f"{name}{degree}.nii.gz", matrix=mat, degree=degree)
            x = np.asarray(nib.load(out).dataobj, dtype=float)
            errs[f"{name}{degree}"] = np.sqrt(np.mean((x[mask] - truth[mask]) ** 2)) / truth[mask].mean()
    # measured: 0.2 % (degree 5), 1.2 % (trilinear), 23 % with the inverse matrix
    assert errs["right5"] < 0.005 and errs["right5"] < 0.5 * errs["right1"], errs
    assert errs["inverse5"] > 0.1, errs


# --------------------------------------------------------------------------- files
def test_resample_files(tmp_path):
    shape, vox = (12, 14, 8), (2.0, 2.0, 2.0)
    aff = _oblique(shape, vox)
    rng = np.random.default_rng(6)
    data = rng.normal(500, 20, shape)
    vol = save_nifti(data[..., None], aff, tmp_path / "vol4d.nii.gz", tr=1.5)    # one-volume 4-D
    ref_img = nib.Nifti1Image(np.zeros(shape, np.float32), aff)
    ref_img.header.set_sform(aff, code=1)
    ref_img.header.set_qform(aff, code=2)
    nib.save(ref_img, tmp_path / "ref.nii.gz")
    warp = save_nifti(np.zeros(shape + (3,)), aff, tmp_path / "warp.nii.gz")
    jac = save_nifti(np.linspace(0.8, 1.2, np.prod(shape)).reshape(shape), aff, tmp_path / "jac.nii.gz")
    out = bs.resample(vol, tmp_path / "ref.nii.gz", tmp_path / "out.nii.gz", warp=warp, jacobian=jac)
    img = nib.load(out)
    assert img.get_data_dtype() == np.float32 and img.shape == shape
    assert np.allclose(img.affine, aff, atol=1e-5)
    assert int(img.header["sform_code"]) == 1 and int(img.header["qform_code"]) == 2
    want = data * np.asarray(nib.load(jac).dataobj)
    assert np.allclose(np.asarray(img.dataobj), want, rtol=1e-6)
    m = tmp_path / "m.mat"
    fslxfm.write_mat(m, np.eye(4))
    same = bs.resample(vol, tmp_path / "ref.nii.gz", tmp_path / "out2.nii.gz", matrix=str(m))
    assert np.allclose(np.asarray(nib.load(same).dataobj), data, rtol=1e-6)
    with pytest.raises(ValueError, match="exactly one of warp and matrix"):
        bs.resample(vol, tmp_path / "ref.nii.gz", tmp_path / "x.nii.gz", warp=warp, matrix=np.eye(4))
    with pytest.raises(ValueError, match="exactly one of warp and matrix"):
        bs.resample(vol, tmp_path / "ref.nii.gz", tmp_path / "x.nii.gz")
    bad = save_nifti(np.zeros((5, 5, 5, 3)), aff, tmp_path / "bad.nii.gz")
    with pytest.raises(ValueError, match="does not match the reference grid"):
        bs.resample(vol, tmp_path / "ref.nii.gz", tmp_path / "x.nii.gz", warp=bad)
    with pytest.raises(ValueError, match="degree"):
        bs.bspline_coefficients(data, 4)
    hdr = nib.Nifti1Header()                 # no affine given: nibabel leaves both codes at 0
    hdr.set_data_shape(shape)
    hdr.set_data_dtype(np.float32)
    hdr.set_zooms(vox)
    nib.save(nib.Nifti1Image(np.zeros(shape, np.float32), None, hdr), tmp_path / "nocode.nii.gz")
    assert int(nib.load(tmp_path / "nocode.nii.gz").header["sform_code"]) == 0
    with pytest.raises(ValueError, match="no sform or qform"):
        bs.resample(vol, tmp_path / "nocode.nii.gz", tmp_path / "x.nii.gz", matrix=np.eye(4))
