"""Checks of the synthetic-data generator that the FSL validation relies on."""

import numpy as np
import pytest

from dofmricnap.fslxfm import scaled_voxel_matrix
from synth import (Phantom, fsl_true_matrix, make_affine, rigid, simulate_epi, truth_field,
                   truth_image)

SHAPE, VOX = (32, 36, 18), (5.0, 5.0, 5.0)


def test_strong_field_is_invertible_and_an_overstrong_one_is_refused():
    """The 7T-like field of test_fsl_synthetic (on its 2.5 mm grid) must not fold over."""
    shape = (64, 72, 36)
    aff = make_affine(shape, (2.5, 2.5, 2.5))
    strong = Phantom(field_scale=1.5, sharp_amp=35.0)
    for sign in (-1, 1):
        simulate_epi(strong, shape, aff, np.eye(4), sign, 0.05, noise=0.0)
    f = truth_field(strong, shape, aff, np.eye(4))
    assert 120 < np.abs(f[truth_image(strong, shape, aff, np.eye(4)) > 30]).max() < 140
    with pytest.raises(ValueError, match="folds"):
        simulate_epi(Phantom(field_scale=1.5, sharp_amp=80.0), shape, aff, np.eye(4), +1, 0.05,
                     noise=0.0)


def test_no_distortion_equals_truth():
    ph, aff = Phantom(), make_affine(SHAPE, VOX)
    pose = rigid(1.0, -2.0, 0.5, 2.0, -1.0, 3.0)
    sim = simulate_epi(ph, SHAPE, aff, pose, -1, 0.0, noise=0.0)
    assert np.allclose(sim, truth_image(ph, SHAPE, aff, pose), atol=1e-6)


def test_distortion_conserves_signal_and_flips_with_polarity():
    ph, aff = Phantom(), make_affine(SHAPE, VOX)
    truth = truth_image(ph, SHAPE, aff, np.eye(4))
    ap = simulate_epi(ph, SHAPE, aff, np.eye(4), -1, 0.05, noise=0.0)
    pa = simulate_epi(ph, SHAPE, aff, np.eye(4), +1, 0.05, noise=0.0)
    # intensity is conserved along every phase-encoding line (the j axis)
    assert np.allclose(ap.sum(axis=1), truth.sum(axis=1), rtol=0.02, atol=1.0)
    assert np.allclose(pa.sum(axis=1), truth.sum(axis=1), rtol=0.02, atol=1.0)
    # the two polarities are displaced in opposite directions: centroids along j
    j = np.arange(SHAPE[1])[None, :, None]
    line = truth.sum(axis=1) > 50
    c_t = (truth * j).sum(axis=1)[line] / truth.sum(axis=1)[line]
    c_ap = (ap * j).sum(axis=1)[line] / ap.sum(axis=1)[line]
    c_pa = (pa * j).sum(axis=1)[line] / pa.sum(axis=1)[line]
    assert np.max(np.abs(c_ap - c_t)) > 0.3
    assert np.corrcoef(c_ap - c_t, c_t - c_pa)[0, 1] > 0.95


def test_true_flirt_matrix_maps_head_points():
    aff = make_affine(SHAPE, VOX)
    pose_i, pose_r = rigid(2, -1, 1, 3, 1, -2), rigid(-1, 0.5, 0, -1, 2, 1)
    m = fsl_true_matrix(aff, SHAPE, VOX, pose_i, pose_r)
    s = scaled_voxel_matrix(SHAPE, VOX, aff)
    q = np.array([10.0, -20.0, 5.0, 1.0])                       # a point on the head
    v_i = np.linalg.inv(aff) @ pose_i @ q                       # its voxel position in volume i
    v_r = np.linalg.inv(aff) @ pose_r @ q                       # ... and in the reference
    assert np.allclose(m @ (s @ v_i), s @ v_r)


def test_phantoms_with_only_g_and_field_still_work():
    """test_fsl_pecorr and test_spm_synthetic simulate with phantom-like objects that have only
    g and field (no field_at): the simulator must use their field (a regression of 2026-12-12
    that only the FSL test run showed)."""
    ph, aff = Phantom(), make_affine(SHAPE, VOX)

    class Plain:                                  # as test_fsl_pecorr's _Shimmed
        def g(self, q):
            return ph.g(q)

        def field(self, q):
            return ph.field(q) + 0.05 * q[..., 0]

    pose = rigid(1.0, 0.0, 0.0, 2.0, 0.0, 0.0)
    sim = simulate_epi(Plain(), SHAPE, aff, pose, -1, 0.05, noise=0.0)
    assert sim.shape == SHAPE and np.isfinite(sim).all()
    f = truth_field(Plain(), SHAPE, aff, pose)
    assert np.allclose(f - truth_field(ph, SHAPE, aff, pose), truth_field(_Linear(), SHAPE, aff, pose))
    # and a Phantom with pose-dependent bumps changes its field with pitch only through field_at
    bumpy = Phantom(pose_bumps=[(6.0, 0.0, (0.0, 0.0, 0.0), 10.0)])
    assert np.allclose(truth_field(bumpy, SHAPE, aff, np.eye(4)), truth_field(ph, SHAPE, aff, np.eye(4)))
    assert not np.allclose(truth_field(bumpy, SHAPE, aff, pose), truth_field(ph, SHAPE, aff, pose))


class _Linear:
    def field(self, q):
        return 0.05 * q[..., 0]
