import numpy as np
import pytest

from dofmricnap import fslxfm
from synth import rigid


def test_mat_roundtrip_and_concat_order(tmp_path):
    a = rigid(1, 2, 3, 4, 5, 6)
    b = rigid(-2, 0, 1, 0, 3, 0)
    p = fslxfm.write_mat(tmp_path / "a.mat", a)
    assert np.allclose(fslxfm.read_mat(p), a, atol=1e-10)
    # concat lists matrices in the order they are applied: first a, then b
    assert np.allclose(fslxfm.concat(a, b), b @ a)
    assert np.allclose(fslxfm.concat(), np.eye(4))


def test_scaled_voxel_matrix_flips_x_only_for_positive_determinant():
    shape, zooms = (10, 20, 30), (2.0, 3.0, 4.0)
    radio = np.diag([-2.0, 3.0, 4.0, 1.0])
    neuro = np.diag([2.0, 3.0, 4.0, 1.0])
    s_r = fslxfm.scaled_voxel_matrix(shape, zooms, radio)
    s_n = fslxfm.scaled_voxel_matrix(shape, zooms, neuro)
    assert np.allclose(s_r @ [9, 0, 0, 1], [18, 0, 0, 1])
    assert np.allclose(s_n @ [0, 0, 0, 1], [18, 0, 0, 1])   # x flipped: voxel 0 -> (nx-1) dx
    assert np.allclose(s_n @ [9, 0, 0, 1], [0, 0, 0, 1])
    assert np.allclose(fslxfm.image_centre_mm(shape, zooms, radio), [9, 28.5, 58])


def test_fsl_pe_vector():
    radio = np.diag([-2.0, 2, 2, 1])
    neuro = np.diag([2.0, 2, 2, 1])
    assert fslxfm.fsl_pe_vector("j-", radio) == [0, -1, 0]
    assert fslxfm.fsl_pe_vector("j", neuro) == [0, 1, 0]
    assert fslxfm.fsl_pe_vector("k-", neuro) == [0, 0, -1]
    assert fslxfm.fsl_pe_vector("i", radio) == [1, 0, 0]
    assert fslxfm.fsl_pe_vector("i", neuro) == [-1, 0, 0]    # FSL's x flip
    assert fslxfm.datain_row("j-", radio, 0.0512) == "0 -1 0 0.051200"
    with pytest.raises(ValueError):
        fslxfm.fsl_pe_vector("y", radio)


def test_rigid_parameters_about_centre():
    c = np.array([40.0, 50.0, 30.0])
    r = rigid(0, 0, 0, 2.0, -1.0, 3.0)
    # rotate about c, then translate by t
    t = np.array([0.5, -1.2, 0.8])
    m = np.eye(4)
    m[:3, :3] = r[:3, :3]
    m[:3, 3] = c + t - r[:3, :3] @ c
    p = fslxfm.rigid_parameters(m, c)
    assert np.allclose(p[:3], t, atol=1e-9)
    assert np.allclose(np.degrees(p[3:]), [2.0, -1.0, 3.0], atol=1e-9)


def test_rms_deviation_known_cases():
    c = np.array([10.0, 20.0, 30.0])
    t = np.eye(4)
    t[:3, 3] = [3.0, 4.0, 0.0]
    assert fslxfm.rms_deviation(np.eye(4), t, c) == pytest.approx(5.0)
    theta = np.radians(2.0)
    r = rigid(0, 0, 0, 0, 0, 2.0)
    m = np.eye(4)
    m[:3, :3] = r[:3, :3]
    m[:3, 3] = c - r[:3, :3] @ c          # rotation about the sphere's centre
    expected = 80.0 * np.sqrt(4 * (1 - np.cos(theta)) / 5)
    assert fslxfm.rms_deviation(np.eye(4), m, c) == pytest.approx(expected, rel=1e-9)
    # relative RMS is symmetric for rigid transforms
    assert fslxfm.rms_deviation(m, t, c) == pytest.approx(fslxfm.rms_deviation(t, m, c), rel=1e-9)


def test_motion_table_fd(tmp_path):
    c = np.zeros(3)
    mats = []
    for tx in (0.0, 0.5, 0.5, -0.5):
        m = np.eye(4)
        m[0, 3] = tx
        mats.append(m)
    tab = fslxfm.motion_table(mats, c)
    assert np.allclose(tab["trans_x"], [0, 0.5, 0.5, -0.5])
    assert np.allclose(tab["framewise_displacement"], [0, 0.5, 0, 1.0])
    assert np.allclose(tab["rms_rel"], [0, 0.5, 0, 1.0])
    out = fslxfm.write_tsv(tmp_path / "m.tsv", tab)
    lines = open(out).read().splitlines()
    assert lines[0].split("\t")[:3] == ["trans_x", "trans_y", "trans_z"] and len(lines) == 5


def test_chain_reduces_to_motion_then_unwarp_when_reference_is_topup_volume():
    """With B A = I (reverse scheme) the per-volume premat is the FLIRT matrix and the
    postmat is the identity, so the chain is x_i = M_i^-1 (y + W(y))."""
    m_i = rigid(0.3, -0.2, 0.1, 0.5, 0.0, -0.4)
    p0 = fslxfm.concat(np.eye(4), np.eye(4))
    p_i = fslxfm.concat(m_i, p0)
    assert np.allclose(p_i, m_i)
    assert np.allclose(np.linalg.inv(p0), np.eye(4))
