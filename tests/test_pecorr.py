"""pe_correction (pecorr.py): each run's phase-encode stretch/shears relative to the reference.

Synthetic images with a KNOWN phase-encode change D (the PE displacement g.(x - c), linear in
position) and a small rigid offset: the fit must return g and the whole map; then the per-run
step on a moving run, with exact FLIRT matrices and with FLIRT matrices that carry a rigid bias
(FLIRT's rigid fit takes part of a shear as a rotation): the applied map must undo both; the
refusals (identity written, reason given); then the plumbing (the PE axis on the reference
grid, the premat composition, the Jacobian factor, the identity when off, the settings). No FSL
needed.
"""

import json

import nibabel as nib
import numpy as np
import pytest

from dofmricnap import bspline, fslxfm, pecorr, steps
from dofmricnap.plan import PreprocConfig
from synth import Phantom, fsl_true_matrix, make_affine, rigid, save_nifti, truth_image

SHAPE, VOX = (60, 64, 34), (2.5, 2.5, 2.5)
G_TRUE = np.array([0.008, -0.006, 0.005])


def _sample_mm(img, s, A):
    """J with J(A x) = img(x): img sampled at A^-1 y for every voxel y (FSL scaled mm)."""
    a_inv, s_inv = np.linalg.inv(A), np.linalg.inv(s)
    y = s[:3, :3] @ bspline.voxel_grid(img.shape) + s[:3, 3:4]
    q = s_inv[:3, :3] @ (a_inv[:3, :3] @ y + a_inv[:3, 3:4]) + s_inv[:3, 3:4]
    return bspline.evaluate(bspline.bspline_coefficients(img, 3), q, 3).reshape(img.shape)


def _pe_matrix(pe_axis, g, c):
    e = np.zeros(3)
    e[pe_axis] = 1.0
    D = np.eye(4)
    D[:3, :3] += np.outer(e, g)
    D[:3, 3] = c - D[:3, :3] @ c
    return D


def _centre(ref, s):
    m = pecorr.default_mask(ref, ref)
    u = np.array(np.nonzero(m), float)
    return (s[:3, :3] @ u + s[:3, 3:4]).mean(axis=1), m


def _rms_mm(A, B, s, mask):
    """RMS distance (mm) between where two 4x4 mm maps send the voxels of ``mask``."""
    u = np.array(np.nonzero(mask), float)
    x = s[:3, :3] @ u + s[:3, 3:4]
    d = (A - B)[:3, :3] @ x + (A - B)[:3, 3:4]
    return float(np.sqrt(np.mean(np.sum(d ** 2, axis=0))))


@pytest.mark.parametrize("radiological", [True, False])
@pytest.mark.parametrize("pe_axis", [0, 1, 2])
def test_known_pe_change_is_recovered(radiological, pe_axis):
    a = make_affine(SHAPE, VOX, radiological)
    s = fslxfm.scaled_voxel_matrix(SHAPE, VOX, a)
    ref = truth_image(Phantom(seed=4), SHAPE, a, np.eye(4))
    c, _ = _centre(ref, s)
    D = _pe_matrix(pe_axis, G_TRUE, c)
    off = np.eye(4)
    off[:3, :3] = pecorr._rotation(np.radians([0.3, -0.2, 0.25]))
    off[:3, 3] = [0.15, -0.1, 0.12]                      # what FLIRT might have left: not applied
    mov = _sample_mm(ref, s, D @ off)
    r = pecorr.estimate_pe_terms(ref, mov, pe_axis, s, VOX)
    assert np.abs(np.array(r["g"]) - G_TRUE).max() < 1e-3, r["g"]
    assert r["rms_after"] < 0.1 * r["rms_before"]
    assert r["median_abs_after"] < 0.1 * r["median_abs_before"]
    assert np.allclose(r["rigid_rotation_deg"], [0.3, -0.2, 0.25], atol=0.1)
    # the whole map F (what is applied) is the truth D @ off, over the head
    _, mask = _centre(ref, s)
    assert _rms_mm(np.asarray(r["F"]), D @ off, s, mask) < 0.05
    # D is the PE part alone: a PE displacement along pe_axis, zero at the centre
    Dm = np.asarray(r["D"])
    off_axes = [k for k in range(3) if k != pe_axis]
    assert np.allclose(Dm[off_axes, :3], np.eye(3)[off_axes]) and np.allclose(Dm[off_axes, 3], 0)
    assert np.allclose(Dm[:3, :3] @ np.asarray(r["centre_mm"]) + Dm[:3, 3], r["centre_mm"])


def test_robust_against_local_signal_loss(monkeypatch):
    """A local difference no affine explains (signal lost in a sharp region at the head's
    edge, like frontal dropout at 7T): the robust fit still finds g; plain least
    squares is pulled off by it."""
    a = make_affine(SHAPE, VOX)
    s = fslxfm.scaled_voxel_matrix(SHAPE, VOX, a)
    ref = truth_image(Phantom(seed=4), SHAPE, a, np.eye(4))
    c, mask = _centre(ref, s)
    mov = _sample_mm(ref, s, _pe_matrix(1, G_TRUE, c))
    idx = np.array(np.nonzero(mask))
    cen, top = idx.mean(axis=1), idx.max(axis=1)
    i, j, k = np.meshgrid(*[np.arange(n) for n in SHAPE], indexing="ij")
    mov[(i - cen[0]) ** 2 + (j - (top[1] - 6)) ** 2 + (k - cen[2]) ** 2 < 49] = 0.0
    r = pecorr.estimate_pe_terms(ref, mov, 1, s, VOX)
    assert np.abs(np.array(r["g"]) - G_TRUE).max() < 1e-3, r["g"]
    assert 0.005 < r["downweighted_fraction"] < 0.1
    monkeypatch.setattr(pecorr, "LS_STEPS", 1000)                   # never robust
    ls = pecorr.estimate_pe_terms(ref, mov, 1, s, VOX)
    assert np.abs(np.array(ls["g"]) - G_TRUE).max() > 3e-3, ls["g"]


def test_no_change_gives_no_terms():
    a = make_affine(SHAPE, VOX)
    s = fslxfm.scaled_voxel_matrix(SHAPE, VOX, a)
    ref = truth_image(Phantom(seed=5), SHAPE, a, np.eye(4))
    mov = ref + np.random.default_rng(0).normal(0, 0.5, SHAPE)
    r = pecorr.estimate_pe_terms(ref, mov, 1, s, VOX)
    assert np.abs(r["g"]).max() < 5e-4 and r["pe_displacement_rms_mm"] < 0.03


def test_block_indices():
    assert pecorr.block_indices(198, 21) == list(range(88, 109))
    assert pecorr.block_indices(5, 21) == [0, 1, 2, 3, 4]
    assert pecorr.block_indices(10, 1) == [4]


def _moving_run(tmp_path, a, s, ph, pose_ref, D, bias=np.eye(4), n=5):
    """Volumes acquired with the motion of n poses and the distortion change D, and the FLIRT
    matrices (volume -> reference) for them, times a rigid ``bias`` (what FLIRT got wrong)."""
    ref = truth_image(ph, SHAPE, a, pose_ref)
    coeffs = bspline.bspline_coefficients(ref, 3)
    vols, mats, true_mats = [], [], []
    for t, pose in enumerate([rigid(0.8 * k, -0.5 * k, 0.4, 1.0 * k, -0.6, 0.4 * k) for k in range(n)]):
        m = fsl_true_matrix(a, SHAPE, VOX, pose, pose_ref)         # volume -> reference
        # the volume as acquired: J_t(y) = vol_t(M_t^-1 y) must equal ref(D^-1 y)
        z = s[:3, :3] @ bspline.voxel_grid(SHAPE) + s[:3, 3:4]
        x = np.linalg.inv(D) @ m @ np.vstack([z, np.ones(z.shape[1])])
        q = np.linalg.inv(s)[:3, :3] @ x[:3] + np.linalg.inv(s)[:3, 3:4]
        vol = bspline.evaluate(coeffs, q, 3).reshape(SHAPE)
        vols.append(str(save_nifti(vol, a, tmp_path / f"vol{t}.nii.gz")))
        mats.append(fslxfm.write_mat(tmp_path / f"m{t}.mat", bias @ m))
        true_mats.append(m)
    return ref, vols, mats, true_mats


@pytest.mark.parametrize("radiological", [True, False])
def test_pe_correction_step_on_a_moving_run(tmp_path, radiological):
    """Volumes that move (known FLIRT matrices) and whose distortion differs from the
    reference's by D: the step's F^-1 (an FSL matrix) undoes D."""
    a = make_affine(SHAPE, VOX, radiological)
    s = fslxfm.scaled_voxel_matrix(SHAPE, VOX, a)
    ph = Phantom(seed=6)
    pose_ref = rigid(0.3, -0.2, 0.1, 0.5, -0.3, 0.2)
    ref0 = truth_image(ph, SHAPE, a, pose_ref)
    c, mask = _centre(ref0, s)
    D = _pe_matrix(1, G_TRUE, c)
    ref, vols, mats, _ = _moving_run(tmp_path, a, s, ph, pose_ref, D)
    ref_file = save_nifti(ref, a, tmp_path / "ref.nii.gz")
    mat_file, report = pecorr.pe_correction(vols, mats, ref_file, "j-", n_volumes=5,
                                            out_mat=str(tmp_path / "pe.mat"),
                                            out_json=str(tmp_path / "pe.json"))
    rep = json.loads(open(report).read())
    assert rep["enabled"] and rep["block_volumes"] == [0, 1, 2, 3, 4] and rep["pe_dir"] == "j-"
    assert rep["applied"] and rep["reason"] is None
    assert np.abs(np.array(rep["g"]) - G_TRUE).max() < 1e-3
    f_est = np.linalg.inv(fslxfm.read_mat(mat_file))
    assert _rms_mm(f_est, D, s, mask) < 0.05                        # mm, over the head
    assert rep["pe_displacement_rms_mm"] > 0.2                      # the change was real


@pytest.mark.parametrize("shear_axis", [0, 2])
def test_flirt_bias_from_a_shear_is_undone(tmp_path, shear_axis):
    """A shear of the PE displacement (across x or z) holds a rotation, which FLIRT's rigid fit
    of every volume takes into its matrix: here a constant rigid bias B on the true matrices.
    The volume is then sampled at M_t^-1 B^-1 F x, and only F = B D puts it right: applying
    the PE part alone would leave B (the review of 2026-12-09)."""
    a = make_affine(SHAPE, VOX)
    s = fslxfm.scaled_voxel_matrix(SHAPE, VOX, a)
    ph = Phantom(seed=8)
    pose_ref = rigid(0.2, 0.1, -0.1, 0.3, 0.2, -0.2)
    c, mask = _centre(truth_image(ph, SHAPE, a, pose_ref), s)
    g = np.zeros(3)
    g[shear_axis] = 0.012
    D = _pe_matrix(1, g, c)
    B = np.eye(4)                                   # about half the shear's angle, plus a shift
    B[:3, :3] = pecorr._rotation(np.radians([0.0, 0.0, 0.35]) if shear_axis == 0 else np.radians([0.35, 0.0, 0.0]))
    B[:3, 3] = c - B[:3, :3] @ c + [0.1, -0.15, 0.05]
    ref, vols, mats, true_mats = _moving_run(tmp_path, a, s, ph, pose_ref, D, bias=B)
    ref_file = save_nifti(ref, a, tmp_path / "ref.nii.gz")
    mat_file, report = pecorr.pe_correction(vols, mats, ref_file, "j", n_volumes=5,
                                            out_mat=str(tmp_path / "pe.mat"),
                                            out_json=str(tmp_path / "pe.json"))
    rep = json.loads(open(report).read())
    assert rep["applied"], rep["reason"]
    f_inv = fslxfm.read_mat(mat_file)
    for m_flirt, m_true in zip(mats, true_mats):
        # where the corrected data sample each volume = where the truth does
        assert _rms_mm(f_inv @ fslxfm.read_mat(m_flirt), np.linalg.inv(D) @ m_true, s, mask) < 0.05
    # the PE part alone would not do (what the first version applied)
    d_only = np.linalg.inv(np.asarray(rep["D"]))
    assert _rms_mm(d_only @ fslxfm.read_mat(mats[0]), np.linalg.inv(D) @ true_mats[0], s, mask) > 0.15


def test_refused_fits_write_the_identity(tmp_path, monkeypatch):
    a = make_affine(SHAPE, VOX)
    s = fslxfm.scaled_voxel_matrix(SHAPE, VOX, a)
    ph = Phantom(seed=9)
    c, _ = _centre(truth_image(ph, SHAPE, a, np.eye(4)), s)
    ref, vols, mats, _ = _moving_run(tmp_path, a, s, ph, np.eye(4), _pe_matrix(1, G_TRUE, c), n=3)
    ref_file = save_nifti(ref, a, tmp_path / "ref.nii.gz")
    monkeypatch.setattr(pecorr, "MAX_G", 1e-4)                  # every real term is "too large"
    mat, report = pecorr.pe_correction(vols, mats, ref_file, "j", 3, str(tmp_path / "p.mat"),
                                       str(tmp_path / "p.json"))
    rep = json.loads(open(report).read())
    assert rep["enabled"] and not rep["applied"] and "phase-encode term above" in rep["reason"]
    assert np.array_equal(fslxfm.read_mat(mat), np.eye(4)) and "g" in rep     # the fit is still reported
    # an empty reference: no fit at all, the identity and why
    empty = save_nifti(np.zeros(SHAPE), a, tmp_path / "empty.nii.gz")
    mat, report = pecorr.pe_correction(vols, mats, empty, "j", 3, str(tmp_path / "q.mat"),
                                       str(tmp_path / "q.json"))
    rep = json.loads(open(report).read())
    assert not rep["applied"] and "voxels to fit" in rep["reason"]
    assert np.array_equal(fslxfm.read_mat(mat), np.eye(4))


def test_pe_axis_on_the_reference_grid():
    a = make_affine(SHAPE, VOX)
    assert [pecorr.pe_axis_on_grid(d, a, a) for d in ("i", "j-", "k")] == [0, 1, 2]
    swapped = a[:, [1, 0, 2, 3]]                    # a run stored with i and j exchanged
    assert pecorr.pe_axis_on_grid("j", swapped, a) == 0
    oblique = a.copy()
    oblique[:3, :3] = pecorr._rotation(np.radians([0.0, 0.0, 30.0])) @ a[:3, :3]
    with pytest.raises(ValueError, match="not along a voxel axis"):
        pecorr.pe_axis_on_grid("j", oblique, a)


def test_jacobian_factor_of_the_correction(fake_fsl, in_tmp, tmp_path):
    """With Jacobian modulation the intensities are multiplied by det F = 1 / det(pe_mat) as
    well (the volume change F adds); an identity pe_mat changes nothing, bit for bit."""
    aff = make_affine((10, 10, 6), (2, 2, 2))
    vol = save_nifti(np.full((10, 10, 6), 100.0), aff, tmp_path / "v.nii.gz")
    jac = save_nifti(np.full((10, 10, 6), 1.1), aff, tmp_path / "jac.nii.gz")
    warp = save_nifti(np.zeros((10, 10, 6, 3)), aff, tmp_path / "w.nii.gz")
    for name, m in (("m", np.eye(4)), ("p0", np.eye(4)), ("q", np.eye(4)), ("id", np.eye(4)),
                    ("pe", np.linalg.inv(_pe_matrix(1, np.array([0.0, 0.02, 0.0]), np.array([9.0, 9.0, 5.0]))))):
        fslxfm.write_mat(tmp_path / f"{name}.mat", m)
    outs = {}
    for label, pe in (("none", None), ("id", tmp_path / "id.mat"), ("pe", tmp_path / "pe.mat")):
        f, _ = steps.resample_volume(vol, tmp_path / "m.mat", vol, tmp_path / "p0.mat", tmp_path / "q.mat",
                                     warp, out_file=f"{label}.nii.gz", jacobian=jac, pe_mat=pe)
        outs[label] = np.asarray(nib.load(f).dataobj)
    assert np.array_equal(outs["id"], outs["none"])
    centre = (slice(3, 7), slice(3, 7), slice(2, 4))
    assert np.allclose(outs["none"][centre], 110.0, rtol=1e-6)
    assert np.allclose(outs["pe"][centre] / outs["none"][centre], 1.02, rtol=1e-5)


def test_pe_correction_needs_the_pe_direction(tmp_path):
    with pytest.raises(ValueError, match="PhaseEncodingDirection"):
        pecorr.pe_correction([], [], tmp_path / "x.nii.gz", None)


@pytest.mark.parametrize("pe", [False, True])
def test_premat_composition(fake_fsl, in_tmp, tmp_path, pe):
    aff = make_affine((8, 8, 4), (2, 2, 2))
    vol = save_nifti(np.ones((8, 8, 4)), aff, tmp_path / "v.nii.gz")
    m = rigid(0.4, -0.3, 0.2, 1.0, 0.5, -0.7)
    p0 = rigid(1.5, 0.2, -0.4, 0.3, -0.2, 0.9)
    fslxfm.write_mat(tmp_path / "m.mat", m)
    fslxfm.write_mat(tmp_path / "p0.mat", p0)
    fslxfm.write_mat(tmp_path / "q.mat", np.linalg.inv(p0))
    d_inv = np.linalg.inv(_pe_matrix(1, G_TRUE, np.array([10.0, 12.0, 4.0])))
    fslxfm.write_mat(tmp_path / "pe.mat", d_inv if pe else np.eye(4))
    _, without = steps.resample_volume(vol, tmp_path / "m.mat", vol, tmp_path / "p0.mat",
                                       tmp_path / "q.mat", None, out_file="a.nii.gz")
    without = fslxfm.read_mat(without)
    _, with_pe = steps.resample_volume(vol, tmp_path / "m.mat", vol, tmp_path / "p0.mat",
                                       tmp_path / "q.mat", None, out_file="b.nii.gz",
                                       pe_mat=tmp_path / "pe.mat")
    with_pe = fslxfm.read_mat(with_pe)
    if pe:
        assert np.allclose(with_pe, p0 @ d_inv @ m, atol=1e-9)   # P_i = B A D^-1 M_i
    else:
        assert np.array_equal(with_pe, without)                  # an identity changes nothing


def test_identity_pe_correction(in_tmp):
    mat, report = steps.identity_pe_correction("pecorr_03")
    assert np.array_equal(fslxfm.read_mat(mat), np.eye(4))
    assert json.loads(open(report).read()) == {"enabled": False}
    assert mat.endswith("pecorr_03.mat")


def test_settings():
    """On by default (since 2026-12-10) with FLIRT and a BOLD reference; off by
    default with SPM's Unwarp (which models the change itself) or an SBRef reference (another
    contrast than the run means fitted to it); explicit true/false always win, except that
    true with spm_unwarp is refused."""
    assert PreprocConfig().pe_correction is True and PreprocConfig().motion_correction == "flirt"
    assert PreprocConfig.from_dict({}).pe_correction is True
    assert PreprocConfig.from_dict({"pe_correction": "auto"}).pe_correction is True
    assert PreprocConfig.from_dict({"pe_correction": None}).pe_correction is True
    assert PreprocConfig.from_dict({"pe_correction": False}).pe_correction is False
    assert PreprocConfig.from_dict({"reference_method": "middle"}).pe_correction is True
    assert PreprocConfig.from_dict({"sdc": False}).pe_correction is True
    assert PreprocConfig.from_dict({"motion_correction": "spm_unwarp"}).pe_correction is False
    assert PreprocConfig(motion_correction="spm_unwarp").pe_correction is False
    assert PreprocConfig.from_dict({"reference_method": "sbref"}).pe_correction is False
    assert PreprocConfig.from_dict({"reference_method": "sbref", "pe_correction": True}).pe_correction is True
    assert PreprocConfig.from_dict({}).pe_correction_volumes == 21
    # as_dict holds the resolved value, so the settings Pydra hashes are plain booleans
    d = PreprocConfig.from_dict({"motion_correction": "spm_unwarp"}).as_dict()
    assert d["pe_correction"] is False and PreprocConfig.from_dict(d).pe_correction is False
    for bad, msg in (({"pe_correction": True, "motion_correction": "spm_unwarp"}, "flirt"),
                     ({"pe_correction": "yes"}, "true, false or auto"),
                     ({"motion_correction": "fsl"}, "motion_correction"),
                     ({"pe_correction_volumes": 0}, "at least 1"),
                     ({"spm_options": {"unwarp": {"noi": 3}}}, "spm_unwarp only")):
        with pytest.raises(ValueError, match=msg):
            PreprocConfig.from_dict(bad)


def test_run_off_the_reference_grid_axes_gets_the_identity(tmp_path):
    """A run whose phase-encode axis is not along a voxel axis of the reference grid: the fit
    is not made, the identity is written and the report says why (the plan only warns, so the
    default never stops a session)."""
    a = make_affine(SHAPE, VOX)
    turned = a.copy()
    turned[:3, :3] = pecorr._rotation(np.radians([0.0, 0.0, 30.0])) @ a[:3, :3]
    ref = truth_image(Phantom(seed=3), SHAPE, a, np.eye(4))
    ref_file = save_nifti(ref, a, tmp_path / "ref.nii.gz")
    vols, mats = [], []
    for t in range(3):
        vols.append(str(save_nifti(truth_image(Phantom(seed=3), SHAPE, turned, np.eye(4)), turned,
                                   tmp_path / f"v{t}.nii.gz")))
        mats.append(fslxfm.write_mat(tmp_path / f"m{t}.mat", np.eye(4)))
    mat, report = pecorr.pe_correction(vols, mats, ref_file, "j", 3, str(tmp_path / "p.mat"),
                                       str(tmp_path / "p.json"))
    rep = json.loads(open(report).read())
    assert rep["enabled"] and not rep["applied"] and "not along a voxel axis" in rep["reason"]
    assert np.array_equal(fslxfm.read_mat(mat), np.eye(4))


def test_reference_run_is_left_alone(tmp_path):
    """The run that made the reference, against a reference made from it: no terms."""
    a = make_affine(SHAPE, VOX)
    ph = Phantom(seed=7)
    ref = truth_image(ph, SHAPE, a, np.eye(4))
    ref_file = save_nifti(ref, a, tmp_path / "ref.nii.gz")
    vols, mats = [], []
    for t in range(3):
        vols.append(str(save_nifti(ref + np.random.default_rng(t).normal(0, 0.5, SHAPE), a,
                                   tmp_path / f"v{t}.nii.gz")))
        mats.append(fslxfm.write_mat(tmp_path / f"m{t}.mat", np.eye(4)))
    mat, report = pecorr.pe_correction(vols, mats, ref_file, "j", 3, str(tmp_path / "p.mat"),
                                       str(tmp_path / "p.json"))
    f_inv = fslxfm.read_mat(mat)          # applied or not (no real difference to fit): ~ identity
    s = fslxfm.scaled_voxel_matrix(SHAPE, VOX, a)
    assert _rms_mm(f_inv, np.eye(4), s, pecorr.default_mask(ref, ref)) < 0.02
    img = nib.load(str(ref_file))
    assert json.loads(open(report).read())["voxels"] > 0.3 * np.prod(img.shape)
