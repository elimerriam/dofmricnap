"""Per-run correction of phase-encode distortion changes (setting ``pe_correction``).

Why. TOPUP's field is measured once, with the head where it was for the reference, and is
then moved rigidly with the head. When the head turns relative to B0 the field itself changes
(the motion-by-susceptibility interaction), and EPI turns a field change into displacement
along the phase-encode (PE) axis only. On 7T test data (16 runs) the differences left
between runs after rigid motion correction were dominated by a stretch along PE and two shears
of the PE displacement; they tracked roll and pitch (r = -0.98, +0.88), and a full 12-parameter
affine removed no more than these three terms.

What. For every run, a block of volumes around its middle is moved onto the (distorted) motion
reference with its own FLIRT matrices (a cubic B-spline, in memory), averaged, and compared
with the reference by a Gauss-Newton fit of nine parameters: a rigid motion and three PE terms
g, the PE displacement g . (x - c) linear in position about the brain's centre c. Neither image
is corrected for TOPUP's field, so the fit sees only how the run's distortion differs from the
reference's. Both images are normalised (mean 1, then divided by their own low-frequency
intensity, so that a receive field moving with the head does not pass for geometry) and
smoothed by one voxel. After three least-squares steps the fit is robust (Tukey's biweight):
the local differences that no affine explains -- on the test data most of the residual, in
the frontal and sinus regions -- do not steer the three terms.

The rigid part is applied too. A shear of the PE displacement contains a rotation (about half
its angle), which FLIRT's rigid fit of every volume has already taken into M_i; the fit finds
the whole shear and the opposite rotation, and applying the shear alone would leave that
rotation behind (found by the review of 2026-12-09: 0.69 mm left of 0.89 mm for a 1 % shear
across x, 0.01 mm with the whole map).

With F: x -> c + t + R(w) (I + e_pe g^T)(x - c), in FSL scaled-voxel mm of the reference
(x: reference, F x: the same anatomy in the run's mean), every volume of the run is resampled
through P_i = premat_base @ F^-1 @ M_i -- the volume moved by its FLIRT matrix, sampled at F x,
then TOPUP's warp as before: still one interpolation per volume. F^-1 is written as an FSL
matrix; with Jacobian modulation the intensities are also multiplied by det F (= 1 + the PE
stretch), the volume change F adds to TOPUP's. A fit that does not lower the residual, or that
is implausibly large, is not applied (the identity is written and the report says why).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import nibabel as nib
import numpy as np

from . import bspline, fslxfm

__all__ = ["estimate_pe_terms", "pe_correction", "block_indices", "pe_axis_on_grid"]

LOWPASS_MM = 15.0        # intensity below this scale is divided out (receive field, bias)
SMOOTH_VOXELS = 1.0      # mild smoothing before the fit (stable gradients)
LS_STEPS = 3             # plain least-squares steps before the robust (Tukey) ones
TUKEY_C = 4.685          # Tukey's biweight constant (95 % efficiency for Gaussian residuals)
TUKEY_SIGMA_FLOOR = 0.01     # residual scale floor (images have mean 1): differences of a few %
                             # are never outliers, and the scale cannot collapse on clean data
MAX_G = 0.05             # a PE term above 5 % is not a field change: the fit is not applied
MAX_TRANSLATION_MM = 3.0     # nor a rigid part this large, after FLIRT
MAX_ROTATION_DEG = 3.0
MIN_VOXELS = 100


def block_indices(n_vols: int, n_block: int) -> list[int]:
    """``n_block`` consecutive volumes centred on the middle one (as the motion reference)."""
    mid = (int(n_vols) - 1) // 2
    k = max(1, min(int(n_block), int(n_vols)))
    start = min(max(0, mid - k // 2), int(n_vols) - k)
    return list(range(start, start + k))


# ----------------------------------------------------------------------------- image helpers
def _gauss(v: np.ndarray, sigmas) -> np.ndarray:
    """Separable Gaussian smoothing with zero padding; ``sigmas`` in voxels per axis."""
    out = np.asarray(v, dtype=np.float64)
    for ax, sigma in enumerate(sigmas):
        if sigma <= 0:
            continue
        r = int(np.ceil(3.0 * sigma))
        x = np.arange(-r, r + 1, dtype=np.float64)
        g = np.exp(-0.5 * (x / sigma) ** 2)
        g /= g.sum()
        pad = [(0, 0)] * out.ndim
        pad[ax] = (r, r)
        p = np.pad(out, pad)
        acc = np.zeros_like(out)
        n = out.shape[ax]
        for k, w in enumerate(g):
            sl = [slice(None)] * out.ndim
            sl[ax] = slice(k, k + n)
            acc += w * p[tuple(sl)]
        out = acc
    return out


def _nconv(v: np.ndarray, mask: np.ndarray, sigmas) -> np.ndarray:
    """Normalised convolution: the smoothed image ignoring voxels outside ``mask``."""
    m = mask.astype(np.float64)
    return _gauss(np.where(mask, v, 0.0), sigmas) / np.maximum(_gauss(m, sigmas), 1e-6)


def _prepare(img: np.ndarray, zooms) -> np.ndarray:
    """Mean 1 in the head, divided by the image's own low-frequency intensity, smoothed.

    The low-frequency part is estimated inside the image's OWN head mask (and extrapolated
    beyond it), so that it moves with the anatomy: a mask shared by both images would not move
    and would bias the fit (found on synthetic data, 2026-12-09).
    """
    head = img > 0.2 * np.percentile(img, 99)
    v = img / img[head].mean()
    low = _nconv(v, head, [LOWPASS_MM / z for z in zooms])
    v = v / np.maximum(low, 0.05)
    return _gauss(v, [SMOOTH_VOXELS] * 3)


class _Cubic:
    """A cubic B-spline through a 3-D image, evaluated at 0-based positions (3 x N).

    The fit samples the moving image with it: trilinear interpolation blurs by an amount that
    depends on the sub-voxel offset, which biases the fit towards whole-voxel positions.
    """

    def __init__(self, vol: np.ndarray):
        self.shape = np.asarray(vol.shape, dtype=np.float64)[:, None]
        self.coeffs = bspline.bspline_coefficients(vol, 3)

    def __call__(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        inside = np.all((q >= 0.0) & (q <= self.shape - 1.0), axis=0)
        return bspline.evaluate(self.coeffs, q, 3), inside


def _rotation(w: np.ndarray) -> np.ndarray:
    """Rotation matrix of the rotation vector w (radians), Rodrigues' formula."""
    a = float(np.linalg.norm(w))
    if a < 1e-15:
        return np.eye(3)
    k = w / a
    kx = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + np.sin(a) * kx + (1.0 - np.cos(a)) * (kx @ kx)


def default_mask(reference: np.ndarray, moving: np.ndarray) -> np.ndarray:
    """Where both images hold head: each above 20 % of its own 99th percentile."""
    mask = (reference > 0.2 * np.percentile(reference, 99)) & (moving > 0.2 * np.percentile(moving, 99))
    mask[:2], mask[-2:] = False, False
    mask[:, :2], mask[:, -2:] = False, False
    mask[:, :, :1], mask[:, :, -1:] = False, False
    return mask


def _tukey(r: np.ndarray) -> np.ndarray:
    """Tukey biweights of residuals r, the scale from their median absolute deviation (at
    least TUKEY_SIGMA_FLOOR)."""
    sigma = max(1.4826 * float(np.median(np.abs(r - np.median(r)))), TUKEY_SIGMA_FLOOR)
    u = r / (TUKEY_C * sigma)
    return np.where(np.abs(u) < 1.0, (1.0 - u * u) ** 2, 0.0)


def pe_axis_on_grid(pe_dir: str, run_affine, grid_affine) -> int:
    """The voxel axis (0-2) of a grid along which a run with ``pe_dir`` (BIDS
    PhaseEncodingDirection, in the run's own voxel axes) is phase-encoded."""
    if not pe_dir or pe_dir[0] not in "ijk":
        raise ValueError(f"pe_correction needs the run's PhaseEncodingDirection, got {pe_dir!r}")
    a = np.asarray(run_affine, dtype=np.float64)[:3, "ijk".index(pe_dir[0])]
    cols = np.asarray(grid_affine, dtype=np.float64)[:3, :3]
    cos = np.abs((cols / np.linalg.norm(cols, axis=0)).T @ (a / np.linalg.norm(a)))
    best = int(np.argmax(cos))
    if cos[best] < 0.99:
        raise ValueError(f"the phase-encode axis ({pe_dir}) is not along a voxel axis of the reference "
                         f"grid (best |cos| {cos[best]:.3f})")
    return best


def rigid_pe_map(t, w_rad, g, pe_axis: int, centre) -> np.ndarray:
    """F (4x4, mm): x -> c + t + R(w) (I + e_pe g^T)(x - c)."""
    e = np.zeros(3)
    e[pe_axis] = 1.0
    c = np.asarray(centre, dtype=np.float64)
    lin = _rotation(np.asarray(w_rad, dtype=np.float64)) @ (np.eye(3) + np.outer(e, g))
    F = np.eye(4)
    F[:3, :3] = lin
    F[:3, 3] = c + np.asarray(t, dtype=np.float64) - lin @ c
    return F


# ----------------------------------------------------------------------------- the fit
def estimate_pe_terms(reference, moving, pe_axis: int, s_mat, zooms, mask=None,
                      iters: int = 20, step: int = 2) -> dict:
    """Rigid + phase-encode fit of ``moving`` to ``reference`` (3-D arrays, one grid).

    ``s_mat``: voxel index -> FSL scaled mm (fslxfm.scaled_voxel_matrix of the grid); the
    model maps reference mm x to moving mm y = F x = c + t + R(w) (x - c + e_pe g.(x - c)).
    Returns g (the PE displacement's gradient, dimensionless), the centre c (mm), the rigid
    part, F (the whole map, 4x4 mm; what pe_correction applies), D (the PE part alone, for
    reference) and the differences of the normalised images before and after F: RMS and the
    median absolute difference (robust; it decides whether F is applied).
    """
    ref = np.nan_to_num(np.asarray(reference, dtype=np.float64))
    mov = np.nan_to_num(np.asarray(moving, dtype=np.float64))
    if ref.shape != mov.shape:
        raise ValueError(f"reference {ref.shape} and moving {mov.shape} differ in shape")
    if pe_axis not in (0, 1, 2):
        raise ValueError("pe_axis must be 0, 1 or 2 (i, j, k)")
    mask = default_mask(ref, mov) if mask is None else np.asarray(mask, dtype=bool)
    if mask.sum() < MIN_VOXELS:
        raise ValueError(f"only {int(mask.sum())} voxels to fit: is the reference empty?")
    s = np.asarray(s_mat, dtype=np.float64)
    s_inv = np.linalg.inv(s)
    R_img = _prepare(ref, zooms)
    M_img = _prepare(mov, zooms)
    m_spline = _Cubic(M_img)
    g_splines = [_Cubic(gk) for gk in np.gradient(M_img)]       # voxel units, axes i, j, k
    e = np.zeros(3)
    e[pe_axis] = 1.0

    def points(sel):
        u = np.array(np.nonzero(sel), dtype=np.float64)
        return u, s[:3, :3] @ u + s[:3, 3:4], R_img[sel]

    sub = np.zeros_like(mask)
    sub[::step, ::step, ::step] = True
    u_fit, x_fit, t_fit = points(mask & sub)
    if x_fit.shape[1] < MIN_VOXELS:
        u_fit, x_fit, t_fit = points(mask)
    c = x_fit.mean(axis=1, keepdims=True)

    def coords(p, x):
        t, w, g = p[:3], p[3:6], p[6:9]
        d = x - c
        return c + t[:, None] + _rotation(w) @ (d + e[:, None] * (g @ d))

    def sample(p, x):
        y = coords(p, x)
        q = s_inv[:3, :3] @ y + s_inv[:3, 3:4]
        val, inside = m_spline(q)
        return y, q, val, inside

    eps = np.array([1e-3] * 3 + [1e-5] * 3 + [1e-5] * 3)
    p = np.zeros(9)
    weights = None
    for it in range(int(iters)):
        y, q, val, inside = sample(p, x_fit)
        gv = np.stack([gs(q)[0] for gs in g_splines])              # dI/du at q
        gmm = s_inv[:3, :3].T @ gv                                  # dI/dy (mm)
        J = np.empty((x_fit.shape[1], 9))
        for k in range(9):
            dp = np.zeros(9)
            dp[k] = eps[k]
            dy = (coords(p + dp, x_fit) - coords(p - dp, x_fit)) / (2.0 * eps[k])
            J[:, k] = np.einsum("ij,ij->j", gmm, dy)
        ok = inside
        r = val[ok] - t_fit[ok]
        weights = np.ones_like(r) if it < LS_STEPS else _tukey(r)
        sw = np.sqrt(weights)
        delta = np.linalg.lstsq(J[ok] * sw[:, None], -(r * sw), rcond=None)[0]
        p = p + delta
        if it >= LS_STEPS and np.max(np.abs(delta[:3])) < 1e-4 and np.max(np.abs(delta[3:])) < 1e-6:
            break

    u_all, x_all, t_all = points(mask)

    def residuals(pp):
        _, _, val, inside = sample(pp, x_all)
        return val[inside] - t_all[inside]

    r0, r1 = residuals(np.zeros(9)), residuals(p)
    g = p[6:9]
    disp = (g @ (x_all - c)) if x_all.size else np.zeros(1)
    F = rigid_pe_map(p[:3], p[3:6], g, pe_axis, c[:, 0])
    D = rigid_pe_map(np.zeros(3), np.zeros(3), g, pe_axis, c[:, 0])
    return {
        "pe_axis": int(pe_axis),
        "g": g.tolist(),
        "g_percent": (100.0 * g).tolist(),
        "centre_mm": c[:, 0].tolist(),
        "rigid_translation_mm": p[:3].tolist(),
        "rigid_rotation_deg": np.degrees(p[3:6]).tolist(),
        "F": F.tolist(),
        "D": D.tolist(),
        "pe_displacement_rms_mm": float(np.sqrt(np.mean(disp ** 2))),
        "pe_displacement_max_mm": float(np.max(np.abs(disp))),
        "rms_before": float(np.sqrt(np.mean(r0 ** 2))),
        "rms_after": float(np.sqrt(np.mean(r1 ** 2))),
        "median_abs_before": float(np.median(np.abs(r0))),
        "median_abs_after": float(np.median(np.abs(r1))),
        "downweighted_fraction": float(np.mean(weights < 0.05)) if weights is not None else 0.0,
        "voxels": int(mask.sum()),
    }


def _refusal(res: dict) -> str | None:
    """Why a fit is not applied (None: it is)."""
    if not res["median_abs_after"] < res["median_abs_before"]:
        return "the fit does not lower the difference to the reference"
    if max(abs(v) for v in res["g"]) > MAX_G:
        return f"a phase-encode term above {100 * MAX_G:g} % ({max(abs(v) for v in res['g_percent']):.2f} %)"
    if float(np.linalg.norm(res["rigid_translation_mm"])) > MAX_TRANSLATION_MM:
        return f"a rigid translation above {MAX_TRANSLATION_MM:g} mm left after FLIRT"
    if float(np.linalg.norm(res["rigid_rotation_deg"])) > MAX_ROTATION_DEG:
        return f"a rigid rotation above {MAX_ROTATION_DEG:g} degrees left after FLIRT"
    return None


# ----------------------------------------------------------------------------- one run
def pe_correction(volumes: list, mats: list, reference, pe_dir: str, n_volumes: int = 21,
                  out_mat: str = "pecorr.mat", out_json: str = "pecorr.json") -> tuple[str, str]:
    """The run's PE correction: F^-1 (FSL matrix, reference scaled mm) and a JSON report.

    ``volumes``/``mats``: the run's volumes and their FLIRT matrices (volume -> reference);
    ``pe_dir``: the BIDS PhaseEncodingDirection (i, j or k, with or without '-'), in the
    run's voxel axes. When the fit cannot be made or is refused (_refusal), the identity is
    written and the report's "applied" is false, with the reason.
    """
    if not pe_dir or pe_dir[0] not in "ijk":
        raise ValueError(f"pe_correction needs the run's PhaseEncodingDirection, got {pe_dir!r}")
    if len(volumes) != len(mats):
        raise ValueError(f"{len(volumes)} volumes but {len(mats)} FLIRT matrices")
    ref_img = nib.load(os.fspath(reference))
    ref = np.nan_to_num(np.asarray(ref_img.dataobj, dtype=np.float64))
    if ref.ndim != 3:
        raise ValueError(f"{reference}: the reference must be 3-D")
    idx = block_indices(len(volumes), n_volumes)
    report = {"enabled": True, "block_volumes": [int(i) for i in idx], "pe_dir": pe_dir}
    try:
        acc = np.zeros(ref.shape)
        for n, i in enumerate(idx):
            vol_img = nib.load(os.fspath(volumes[i]))
            if n == 0:
                axis = pe_axis_on_grid(pe_dir, vol_img.affine, ref_img.affine)
            vol = np.nan_to_num(np.asarray(vol_img.dataobj, dtype=np.float64)).reshape(vol_img.shape[:3])
            coords = bspline.coords_from_matrix(fslxfm.read_mat(mats[i]), ref_img, vol_img)
            acc += bspline.evaluate(bspline.bspline_coefficients(vol, 3), coords, 3).reshape(ref.shape)
        mean = acc / len(idx)
        s_ref = bspline._fsl_scale(ref_img)          # FSL's scaled-voxel matrix (sform, else qform)
        zooms = [float(z) for z in ref_img.header.get_zooms()[:3]]
        res = estimate_pe_terms(ref, mean, axis, s_ref, zooms)
        report.update(res)
        reason = _refusal(res)
    except ValueError as err:                        # too few voxels, an axis that does not map
        reason = str(err)
    report["applied"] = reason is None
    report["reason"] = reason
    if reason is None:
        report["applied_matrix"] = "F^-1 joins every volume's premat: premat_base @ F^-1 @ M_i"
        fslxfm.write_mat(out_mat, np.linalg.inv(np.asarray(report["F"])))
    else:
        fslxfm.write_mat(out_mat, np.eye(4))
    Path(out_json).write_text(json.dumps(report, indent=2) + "\n")
    return str(Path(out_mat).resolve()), str(Path(out_json).resolve())
