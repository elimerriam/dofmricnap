"""FSL conventions in numpy: .mat files, scaled-voxel coordinates, TOPUP --datain rows,
motion parameters and framewise displacement from FLIRT matrices.

FSL works in "scaled-voxel" millimetres: ``x_mm = S @ [i, j, k, 1]`` with
``S = diag(dx, dy, dz, 1)`` when the image's qform/sform has a negative determinant (the usual
dcm2niix output), and with x flipped, ``x_mm = (nx - 1 - i) * dx``, when it is positive.
A FLIRT matrix maps the *input* image's scaled-voxel mm to the *reference* image's.
"""

from __future__ import annotations

import os

import numpy as np

__all__ = [
    "read_mat",
    "write_mat",
    "concat",
    "scaled_voxel_matrix",
    "image_centre_mm",
    "fsl_pe_vector",
    "datain_row",
    "rigid_parameters",
    "motion_table",
    "rms_deviation",
]


def read_mat(path: str | os.PathLike) -> np.ndarray:
    m = np.loadtxt(str(path), dtype=float)
    if m.shape != (4, 4):
        raise ValueError(f"{path}: expected a 4x4 FSL matrix, got shape {m.shape}")
    return m


def write_mat(path: str | os.PathLike, m: np.ndarray) -> str:
    m = np.asarray(m, dtype=float)
    if m.shape != (4, 4):
        raise ValueError("write_mat: need a 4x4 matrix")
    with open(path, "w") as f:
        for row in m:
            f.write("  ".join(f"{v: .12f}" for v in row) + "  \n")
    return str(path)


def concat(*mats_in_order: np.ndarray) -> np.ndarray:
    """Compose matrices given in the order they are APPLIED: concat(A, B) = B @ A.

    (``convert_xfm -omat AB -concat B A`` gives the same matrix.)
    """
    out = np.eye(4)
    for m in mats_in_order:
        out = np.asarray(m, dtype=float) @ out
    return out


def scaled_voxel_matrix(shape, zooms, affine) -> np.ndarray:
    """Voxel index -> FSL scaled-voxel mm (4x4), including FSL's x flip for det > 0."""
    dx, dy, dz = (float(z) for z in zooms[:3])
    s = np.diag([dx, dy, dz, 1.0])
    if np.linalg.det(np.asarray(affine, dtype=float)[:3, :3]) > 0:
        s[0, 0] = -dx
        s[0, 3] = (int(shape[0]) - 1) * dx
    return s


def image_centre_mm(shape, zooms, affine) -> np.ndarray:
    """Centre of the voxel grid in FSL scaled-voxel mm (3-vector)."""
    c = np.array([(int(shape[0]) - 1) / 2, (int(shape[1]) - 1) / 2, (int(shape[2]) - 1) / 2, 1.0])
    return (scaled_voxel_matrix(shape, zooms, affine) @ c)[:3]


def fsl_pe_vector(pe_dir: str, affine) -> list[int]:
    """TOPUP --datain direction for a BIDS PhaseEncodingDirection on this image.

    The vector is in FSL's scaled-voxel frame: along the voxel axis, with the x sign flipped
    for images whose affine has a positive determinant (FSL flips x for those).
    """
    if pe_dir not in {"i", "j", "k", "i-", "j-", "k-"}:
        raise ValueError(f"not a BIDS PhaseEncodingDirection: {pe_dir!r}")
    axis = "ijk".index(pe_dir[0])
    sign = -1 if pe_dir.endswith("-") else 1
    if axis == 0 and np.linalg.det(np.asarray(affine, dtype=float)[:3, :3]) > 0:
        sign = -sign
    vec = [0, 0, 0]
    vec[axis] = sign
    return vec


def datain_row(pe_dir: str, affine, readout: float) -> str:
    v = fsl_pe_vector(pe_dir, affine)
    return f"{v[0]} {v[1]} {v[2]} {readout:.6f}"


def _euler_zyx(r: np.ndarray) -> tuple[float, float, float]:
    """Angles (radians) of R = Rz(c) @ Ry(b) @ Rx(a): returns (a, b, c)."""
    b = float(np.arcsin(np.clip(-r[2, 0], -1.0, 1.0)))
    a = float(np.arctan2(r[2, 1], r[2, 2]))
    c = float(np.arctan2(r[1, 0], r[0, 0]))
    return a, b, c


def rigid_parameters(m: np.ndarray, centre_mm: np.ndarray) -> np.ndarray:
    """(tx, ty, tz [mm], rx, ry, rz [radians]) of a rigid FLIRT matrix about ``centre_mm``.

    ``m @ p = R (p - c) + c + t``: t is the displacement of the centre, R = Rz Ry Rx.
    """
    m = np.asarray(m, dtype=float)
    c = np.asarray(centre_mm, dtype=float)
    r = m[:3, :3]
    t = r @ c + m[:3, 3] - c
    a, b, g = _euler_zyx(r)
    return np.array([t[0], t[1], t[2], a, b, g])


def rms_deviation(m1: np.ndarray, m2: np.ndarray, centre_mm: np.ndarray, radius: float = 80.0) -> float:
    """Jenkinson's RMS displacement between two affine transforms over a sphere (MCFLIRT's).

    With ``D = m2 @ inv(m1) - I`` = [A t; 0 0], the mean squared displacement of points
    uniformly filling a ball of ``radius`` around ``centre_mm`` is
    ``radius**2 / 5 * trace(A.T A) + |A c + t|**2``.
    """
    d = np.asarray(m2, dtype=float) @ np.linalg.inv(np.asarray(m1, dtype=float)) - np.eye(4)
    a = d[:3, :3]
    t = d[:3, 3] + a @ np.asarray(centre_mm, dtype=float)
    return float(np.sqrt(radius**2 / 5.0 * np.trace(a.T @ a) + t @ t))


def motion_table(mats: list[np.ndarray], centre_mm: np.ndarray, fd_radius: float = 50.0) -> dict:
    """Columns for the motion TSV from per-volume FLIRT matrices (volume -> reference).

    trans_* in mm and rot_* in degrees about the reference's centre (FSL scaled-voxel axes);
    framewise_displacement is Power et al.'s (rotations as arc length on a ``fd_radius`` mm
    sphere; 0 for the first volume); rms_abs / rms_rel are Jenkinson's (80 mm sphere) to the
    reference and to the previous volume, as MCFLIRT reports them.
    """
    params = np.array([rigid_parameters(m, centre_mm) for m in mats])
    if params.size == 0:
        params = np.zeros((0, 6))
    diffs = np.vstack([np.zeros((1, 6)), np.diff(params, axis=0)]) if len(params) else params
    fd = np.abs(diffs[:, :3]).sum(axis=1) + fd_radius * np.abs(diffs[:, 3:]).sum(axis=1)
    eye = np.eye(4)
    rms_abs = [rms_deviation(eye, m, centre_mm) for m in mats]
    rms_rel = [0.0] + [rms_deviation(mats[i - 1], mats[i], centre_mm) for i in range(1, len(mats))]
    return {
        "trans_x": params[:, 0],
        "trans_y": params[:, 1],
        "trans_z": params[:, 2],
        "rot_x": np.degrees(params[:, 3]),
        "rot_y": np.degrees(params[:, 4]),
        "rot_z": np.degrees(params[:, 5]),
        "framewise_displacement": fd,
        "rms_abs": np.asarray(rms_abs),
        "rms_rel": np.asarray(rms_rel),
    }


def write_tsv(path: str | os.PathLike, columns: dict, fmt: str = "{:.6f}") -> str:
    names = list(columns)
    n = len(next(iter(columns.values()))) if columns else 0
    with open(path, "w") as f:
        f.write("\t".join(names) + "\n")
        for i in range(n):
            f.write("\t".join(fmt.format(float(columns[k][i])) for k in names) + "\n")
    return str(path)
