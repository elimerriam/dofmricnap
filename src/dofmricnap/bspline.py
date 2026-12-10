"""The final resampling with a B-spline of degree 5 (setting ``interpolation: bspline5``, the
default since 2026-12-08, chosen after a comparison of resampling kernels on 7T data): numpy
only.

FSL's applywarp interpolates with nearest neighbour, trilinear, sinc or a cubic B-spline
('spline'). A quintic B-spline keeps more of the fine spatial detail: on a 7T test session
97 % of the power between half and full Nyquist against 90 % for FSL's spline, with the same
run-to-run reliability of the task maps in visual cortex.

The geometry stays FSL's: for every output voxel, the per-volume warp that convertwarp builds
(relative, FSL scaled-voxel mm of the reference) or a FLIRT matrix gives the position in the
input volume; only the interpolation is done here. B-spline interpolation (M. Unser, "Splines:
a perfect fit for signal and image processing", IEEE Signal Process. Mag. 1999; P. Thevenaz,
T. Blu, M. Unser, "Interpolation revisited", IEEE Trans. Med. Imaging 2000): the volume is
first turned into B-spline coefficients by recursive filters along each axis (whole-sample
mirror boundaries), so that the spline passes through every voxel value; each output value is
then the sum of (degree + 1)^3 coefficients around the position, weighted by the B-spline.
Positions up to half a voxel outside the volume are interpolated (mirror extension), farther
ones give 0 -- the convention of ITK's B-spline interpolator, whose degree-5 version
(antsApplyTransforms BSpline[5]) was measured in that comparison. Degrees 1 (trilinear) and 3 (cubic) use the
same code; they let the tests compare this module with applywarp's trilinear and spline.
"""

from __future__ import annotations

import math
import os

import nibabel as nib
import numpy as np

from . import fslxfm

__all__ = [
    "DEGREES",
    "bspline_coefficients",
    "bspline_weights",
    "evaluate",
    "voxel_grid",
    "coords_from_warp",
    "coords_from_matrix",
    "resample",
]

# poles of the B-spline prefilters (Thevenaz et al. 2000, table I)
_POLES = {
    1: (),
    3: (math.sqrt(3.0) - 2.0,),
    5: (math.sqrt(135.0 / 2.0 - math.sqrt(17745.0 / 4.0)) + math.sqrt(105.0 / 4.0) - 13.0 / 2.0,
        math.sqrt(135.0 / 2.0 + math.sqrt(17745.0 / 4.0)) - math.sqrt(105.0 / 4.0) - 13.0 / 2.0),
}
DEGREES = tuple(sorted(_POLES))
_CHUNK = 1 << 16                       # output voxels evaluated at a time (memory bound)


# --------------------------------------------------------------------------- coefficients
def _prefilter_axis(c: np.ndarray, poles) -> None:
    """In-place recursive filtering of ``c`` (axis 0 = the axis filtered; any trailing shape)
    into B-spline coefficients, with whole-sample mirror boundary conditions."""
    n = c.shape[0]
    if n < 2 or not poles:
        return
    gain = 1.0
    for z in poles:
        gain *= (1.0 - z) * (1.0 - 1.0 / z)
    c *= gain
    for z in poles:
        # initial causal coefficient, exact for the mirror-symmetric extension
        zn, iz = z, 1.0 / z
        z2n = z ** (n - 1)
        s = c[0] + z2n * c[n - 1]
        z2n *= z2n * iz
        for k in range(1, n - 1):
            s = s + (zn + z2n) * c[k]
            zn *= z
            z2n *= iz
        c[0] = s / (1.0 - zn * zn)
        for k in range(1, n):                      # causal
            c[k] += z * c[k - 1]
        c[n - 1] = (z / (z * z - 1.0)) * (z * c[n - 2] + c[n - 1])   # initial anti-causal
        for k in range(n - 2, -1, -1):            # anti-causal
            c[k] = z * (c[k + 1] - c[k])


def bspline_coefficients(data, degree: int = 5) -> np.ndarray:
    """B-spline coefficients of a 3-D array (float64): the spline of ``degree`` through them
    passes through every voxel value. Degree 1 needs none: the data are returned as float64."""
    if degree not in _POLES:
        raise ValueError(f"B-spline degree must be one of {DEGREES}")
    c = np.array(data, dtype=np.float64, copy=True)
    if c.ndim != 3:
        raise ValueError(f"expected a 3-D volume, got shape {c.shape}")
    for axis in range(3):
        view = np.moveaxis(c, axis, 0)             # a view: filtered in place
        _prefilter_axis(view, _POLES[degree])
    return c


# --------------------------------------------------------------------------- evaluation
def _beta(degree: int, x: np.ndarray) -> np.ndarray:
    """The centred B-spline of ``degree`` at ``x``."""
    a = np.abs(x)
    if degree == 1:
        return np.maximum(0.0, 1.0 - a)
    if degree == 3:
        return np.where(a < 1.0, 2.0 / 3.0 - a * a + 0.5 * a ** 3,
                        np.where(a < 2.0, (2.0 - a) ** 3 / 6.0, 0.0))
    if degree == 5:
        a2 = a * a
        inner = 11.0 / 20.0 - a2 / 2.0 + a2 * a2 / 4.0 - a ** 5 / 12.0
        middle = (17.0 / 40.0 + 5.0 * a / 8.0 - 7.0 * a2 / 4.0 + 5.0 * a2 * a / 4.0
                  - 3.0 * a2 * a2 / 8.0 + a ** 5 / 24.0)
        outer = (3.0 - a) ** 5 / 120.0
        return np.where(a < 1.0, inner, np.where(a < 2.0, middle, np.where(a < 3.0, outer, 0.0)))
    raise ValueError(f"B-spline degree must be one of {DEGREES}")


def bspline_weights(x: np.ndarray, degree: int) -> tuple[np.ndarray, np.ndarray]:
    """First index and the (degree + 1) weights of the coefficients that contribute at
    positions ``x`` (one axis): indices floor(x) - (degree - 1) / 2 + m, m = 0..degree."""
    x = np.asarray(x, dtype=np.float64)
    first = np.floor(x).astype(np.int64) - (degree - 1) // 2
    m = np.arange(degree + 1)
    return first, _beta(degree, x[:, None] - (first[:, None] + m[None, :]))


def evaluate(coeffs: np.ndarray, coords: np.ndarray, degree: int = 5) -> np.ndarray:
    """The B-spline with these coefficients at voxel positions ``coords`` (3 x N, 0-based).
    Positions more than half a voxel outside the volume along any axis give 0."""
    coords = np.asarray(coords, dtype=np.float64)
    shape = np.asarray(coeffs.shape)
    if coords.shape[0] != 3:
        raise ValueError("coords must be 3 x N")
    pad = (degree + 1) // 2
    cp = np.pad(coeffs, pad, mode="reflect")   # whole-sample mirror, like the prefilter
    strides = np.array([cp.shape[1] * cp.shape[2], cp.shape[2], 1], dtype=np.int64)
    flat = cp.ravel()
    k = degree + 1
    out = np.zeros(coords.shape[1], dtype=np.float64)
    inside = np.all((coords >= -0.5) & (coords <= (shape - 0.5)[:, None]), axis=0)
    where = np.flatnonzero(inside)
    # neighbour offsets (b, c) along y and z for one x offset: contiguous block per output voxel
    yz = (np.arange(k)[:, None] * strides[1] + np.arange(k)[None, :]).ravel()
    for s in range(0, where.size, _CHUNK):
        sel = where[s:s + _CHUNK]
        firsts, weights = [], []
        for axis in range(3):
            f, w = bspline_weights(coords[axis, sel], degree)
            firsts.append(f + pad)
            weights.append(w)
        base = firsts[0] * strides[0] + firsts[1] * strides[1] + firsts[2]
        wyz = (weights[1][:, :, None] * weights[2][:, None, :]).reshape(sel.size, k * k)
        acc = np.zeros(sel.size)
        for a in range(k):
            block = flat[(base + a * strides[0])[:, None] + yz[None, :]]     # (n, k*k)
            acc += weights[0][:, a] * np.einsum("ij,ij->i", block, wyz)
        out[sel] = acc
    return out


# --------------------------------------------------------------------------- geometry
def voxel_grid(shape) -> np.ndarray:
    """All voxel indices of a 3-D grid, 3 x N, in the order of ``array.ravel()``."""
    i, j, k = np.meshgrid(*(np.arange(int(n), dtype=np.float64) for n in shape[:3]), indexing="ij")
    return np.vstack([i.ravel(), j.ravel(), k.ravel()])


def _fsl_scale(img) -> np.ndarray:
    hdr = img.header
    sform, qform = int(hdr["sform_code"]), int(hdr["qform_code"])
    if sform > 0:
        affine = hdr.get_sform()
    elif qform > 0:
        affine = hdr.get_qform()
    else:
        raise ValueError(f"{img.get_filename()}: no sform or qform, so FSL's x orientation is unknown")
    return fslxfm.scaled_voxel_matrix(img.shape, hdr.get_zooms()[:3], affine)


def coords_from_warp(warp_img, ref_img, in_img) -> np.ndarray:
    """Input-volume voxel positions (3 x N) of every reference voxel from an FSL *relative*
    warp on the reference grid (convertwarp --relout): the displacement, in FSL scaled-voxel mm,
    added to the reference voxel's position gives the position in the input volume."""
    w = np.asarray(warp_img.dataobj, dtype=np.float64)
    if w.ndim != 4 or w.shape[3] != 3 or tuple(w.shape[:3]) != tuple(ref_img.shape[:3]):
        raise ValueError(f"warp of shape {w.shape} does not match the reference grid {ref_img.shape[:3]}")
    s_ref, s_in = _fsl_scale(ref_img), _fsl_scale(in_img)
    u = voxel_grid(ref_img.shape)
    x = s_ref[:3, :3] @ u + s_ref[:3, 3:4] + w.reshape(-1, 3).T
    s_inv = np.linalg.inv(s_in)
    return s_inv[:3, :3] @ x + s_inv[:3, 3:4]


def coords_from_matrix(mat, ref_img, in_img) -> np.ndarray:
    """Input-volume voxel positions (3 x N) of every reference voxel for a FLIRT matrix (which
    maps the input's scaled-voxel mm to the reference's), as applywarp --premat uses it."""
    s_ref, s_in = _fsl_scale(ref_img), _fsl_scale(in_img)
    v = np.linalg.inv(s_in) @ np.linalg.inv(np.asarray(mat, dtype=float)) @ s_ref
    return v[:3, :3] @ voxel_grid(ref_img.shape) + v[:3, 3:4]


# --------------------------------------------------------------------------- one volume
def resample(volume, reference, out_file: str | os.PathLike, warp=None, matrix=None,
             degree: int = 5, jacobian=None, jacobian_scale: float = 1.0) -> str:
    """Resample a 3-D ``volume`` onto the ``reference`` grid with a B-spline of ``degree``,
    through an FSL relative ``warp`` (file, on the reference grid) or a FLIRT ``matrix``
    (4x4 array or .mat file); optionally multiplied voxel-wise by ``jacobian`` (file, on the
    reference grid) times ``jacobian_scale`` (a constant: the determinant of a linear part of
    the warp the Jacobian does not hold, as pe_correction's). Writes float32 with the reference's header (as applywarp --datatype=float
    does); returns the output path."""
    if (warp is None) == (matrix is None):
        raise ValueError("give exactly one of warp and matrix")
    vol_img, ref_img = nib.load(os.fspath(volume)), nib.load(os.fspath(reference))
    data = np.asarray(vol_img.dataobj, dtype=np.float64)
    if data.ndim == 4 and data.shape[3] == 1:
        data = data[..., 0]
    if data.ndim != 3:
        raise ValueError(f"{volume}: expected one 3-D volume, got shape {data.shape}")
    if warp is not None:
        coords = coords_from_warp(nib.load(os.fspath(warp)), ref_img, vol_img)
    else:
        m = fslxfm.read_mat(matrix) if isinstance(matrix, (str, os.PathLike)) else matrix
        coords = coords_from_matrix(m, ref_img, vol_img)
    coeffs = bspline_coefficients(data, degree)
    out = evaluate(coeffs, coords, degree).reshape(ref_img.shape[:3])
    if jacobian is not None:
        jac = np.asarray(nib.load(os.fspath(jacobian)).dataobj, dtype=np.float64)
        if jac.shape[:3] != out.shape:
            raise ValueError(f"Jacobian of shape {jac.shape} does not match the output {out.shape}")
        out = out * jac.reshape(out.shape)
        if jacobian_scale != 1.0:
            out = out * float(jacobian_scale)
    hdr = ref_img.header.copy()
    img = nib.Nifti1Image(out.astype(np.float32), ref_img.affine, hdr)
    img.header.set_data_dtype(np.float32)
    img.header["scl_slope"], img.header["scl_inter"] = 1.0, 0.0
    if int(ref_img.header["sform_code"]) > 0:
        img.set_sform(ref_img.header.get_sform(), code=int(ref_img.header["sform_code"]))
    if int(ref_img.header["qform_code"]) > 0:
        img.set_qform(ref_img.header.get_qform(), code=int(ref_img.header["qform_code"]))
    nib.save(img, os.fspath(out_file))
    return os.fspath(out_file)
