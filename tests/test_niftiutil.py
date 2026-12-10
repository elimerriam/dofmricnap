import nibabel as nib
import numpy as np
import pytest

from dofmricnap.niftiutil import (
    image_info,
    mean_image,
    pe_dir_label,
    pe_world_vector,
    same_grid,
    split_volumes,
    trailing_noise_volumes,
)
from synth import make_affine, save_nifti


def _epi_with_noise(path, n_signal=10, n_noise=2, shape=(20, 20, 8), seed=0):
    rng = np.random.default_rng(seed)
    i, j, k = np.meshgrid(*[np.arange(s) for s in shape], indexing="ij")
    blob = 1000.0 * np.exp(-((i - 10) ** 2 + (j - 10) ** 2) / 30.0)
    vols = [blob + rng.rayleigh(20.0, shape) for _ in range(n_signal)]
    vols += [rng.rayleigh(20.0, shape) for _ in range(n_noise)]
    return save_nifti(np.stack(vols, axis=3), make_affine(shape, (2, 2, 2)), path, tr=1.5,
                      dtype=np.int16)


def test_pe_vectors_and_labels():
    a = make_affine((10, 10, 10), (2, 2, 2))          # x flipped (dcm2niix-like), j -> anterior
    assert np.allclose(pe_world_vector("j", a), [0, 1, 0])
    assert pe_dir_label("j-", a) == "AP"
    assert pe_dir_label("j", a) == "PA"
    assert pe_dir_label("i", a) == "RL"                # i runs towards -x (left)
    assert pe_dir_label("i-", a) == "LR"
    assert pe_dir_label("k", a) == "IS"
    with pytest.raises(ValueError):
        pe_world_vector("x", a)


def test_same_grid(tmp_path):
    a = make_affine((10, 12, 8), (2, 2, 2))
    p1 = save_nifti(np.zeros((10, 12, 8)), a, tmp_path / "a.nii.gz")
    p2 = save_nifti(np.zeros((10, 12, 8, 3)), a, tmp_path / "b.nii.gz")
    b = a.copy()
    b[0, 3] += 0.5
    p3 = save_nifti(np.zeros((10, 12, 8)), b, tmp_path / "c.nii.gz")
    i1, i2, i3 = image_info(p1), image_info(p2), image_info(p3)
    assert same_grid(i1, i2) and not same_grid(i1, i3)
    assert i2.n_vols == 3 and i1.n_vols == 1 and i1.det < 0


@pytest.mark.parametrize("n_noise", [0, 1, 2])
def test_trailing_noise_detection(tmp_path, n_noise):
    p = _epi_with_noise(tmp_path / "bold.nii.gz", n_noise=n_noise)
    n, details = trailing_noise_volumes(p)
    assert n == n_noise
    if n_noise:
        last = max(details["ratios"])
        assert details["ratios"][last] < 0.3


def test_noise_detection_respects_cap_and_short_runs(tmp_path):
    p = _epi_with_noise(tmp_path / "bold.nii.gz", n_signal=3, n_noise=3)
    assert trailing_noise_volumes(p, max_noise=2)[0] == 2
    p1 = _epi_with_noise(tmp_path / "one.nii.gz", n_signal=1, n_noise=0)
    assert trailing_noise_volumes(p1)[0] == 0


def test_split_volumes_keeps_header(tmp_path):
    p = _epi_with_noise(tmp_path / "bold.nii.gz", n_signal=10, n_noise=2)
    split_volumes(p, 10, tmp_path / "keep.nii.gz", tmp_path / "noise.nii.gz")
    keep, noise, src = (nib.load(tmp_path / f) for f in ("keep.nii.gz", "noise.nii.gz", "bold.nii.gz"))
    assert keep.shape[3] == 10 and noise.shape[3] == 2
    assert np.allclose(keep.affine, src.affine)
    assert keep.header.get_zooms()[3] == pytest.approx(1.5)
    assert keep.get_data_dtype() == np.int16
    assert np.array_equal(np.asarray(noise.dataobj), np.asarray(src.dataobj)[..., 10:])


def test_split_volumes_is_bit_exact_for_scaled_phase_data(tmp_path):
    raw = np.random.default_rng(0).integers(0, 4096, (6, 5, 4, 7)).astype(np.int16)
    img = nib.Nifti1Image(raw, make_affine((6, 5, 4), (2, 2, 2)))
    img.header.set_data_dtype(np.int16)
    img.header.set_slope_inter(2.0, -4096.0)          # Siemens phase scaling
    nib.save(img, tmp_path / "ph.nii.gz")
    split_volumes(tmp_path / "ph.nii.gz", 5, tmp_path / "a.nii.gz", tmp_path / "b.nii.gz")
    full = np.asanyarray(nib.load(tmp_path / "ph.nii.gz").dataobj)
    a, b = nib.load(tmp_path / "a.nii.gz"), nib.load(tmp_path / "b.nii.gz")
    assert a.get_data_dtype() == np.int16 and a.dataobj.slope == 2.0 and a.dataobj.inter == -4096.0
    assert np.array_equal(np.asanyarray(a.dataobj), full[..., :5])
    assert np.array_equal(np.asanyarray(b.dataobj), full[..., 5:])


def test_mean_image(tmp_path):
    a = make_affine((4, 4, 4), (1, 1, 1))
    ps = [save_nifti(np.full((4, 4, 4), v), a, tmp_path / f"{v}.nii.gz") for v in (1.0, 2.0, 6.0)]
    out = mean_image(ps, tmp_path / "m.nii.gz")
    assert np.allclose(np.asarray(nib.load(out).dataobj), 3.0)
