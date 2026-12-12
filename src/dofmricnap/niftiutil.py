"""Small NIfTI helpers (nibabel): geometry, phase-encoding vectors, trailing noise volumes."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

import nibabel as nib
import numpy as np

__all__ = [
    "acquisition_midpoint",
    "times_follow_series",
    "ImageInfo",
    "image_info",
    "pe_axis_sign",
    "pe_world_vector",
    "pe_dir_label",
    "same_grid",
    "trailing_noise_volumes",
    "split_volumes",
    "mean_image",
]


@dataclass(frozen=True)
class ImageInfo:
    path: str
    shape: tuple          # full shape (3 or 4 entries)
    zooms: tuple          # voxel sizes, first three
    affine: np.ndarray    # nibabel's best affine (sform if set, else qform)
    tr: float | None      # pixdim[4] when the image is 4-D

    @property
    def n_vols(self) -> int:
        return int(self.shape[3]) if len(self.shape) > 3 else 1

    @property
    def grid(self) -> tuple:
        return tuple(int(s) for s in self.shape[:3])

    @property
    def det(self) -> float:
        return float(np.linalg.det(self.affine[:3, :3]))


def image_info(path: str | os.PathLike) -> ImageInfo:
    img = nib.load(str(path))
    hdr = img.header
    shape = tuple(int(s) for s in img.shape)
    zooms = tuple(float(z) for z in hdr.get_zooms()[:3])
    tr = float(hdr.get_zooms()[3]) if len(shape) > 3 and len(hdr.get_zooms()) > 3 else None
    return ImageInfo(str(path), shape, zooms, np.asarray(img.affine, dtype=float), tr)


def pe_axis_sign(pe_dir: str) -> tuple[int, int]:
    """BIDS PhaseEncodingDirection ('i', 'j-', ...) -> (voxel axis 0/1/2, sign +1/-1)."""
    if not pe_dir or pe_dir[0] not in "ijk" or pe_dir not in {"i", "j", "k", "i-", "j-", "k-"}:
        raise ValueError(f"not a BIDS PhaseEncodingDirection: {pe_dir!r}")
    return "ijk".index(pe_dir[0]), (-1 if pe_dir.endswith("-") else 1)


def pe_world_vector(pe_dir: str, affine: np.ndarray) -> np.ndarray:
    """Unit vector (RAS+ world) along which the phase-encoding index increases."""
    axis, sign = pe_axis_sign(pe_dir)
    v = sign * np.asarray(affine, dtype=float)[:3, axis]
    return v / np.linalg.norm(v)


def pe_dir_label(pe_dir: str, affine: np.ndarray) -> str:
    """BIDS 'dir' label from the phase-encoding direction: 'AP' means from A to P.

    Siemens' A>>P becomes dcm2niix's 'j-' for the usual axial storage (j towards anterior),
    so the vector points posterior and the label is 'AP'.
    """
    v = pe_world_vector(pe_dir, affine)
    a = int(np.argmax(np.abs(v)))
    positive = v[a] > 0
    return [("RL", "LR"), ("AP", "PA"), ("SI", "IS")][a][int(positive)]


def same_grid(a: ImageInfo, b: ImageInfo, atol_mm: float = 1e-3, atol_dir: float = 1e-4) -> bool:
    """Same voxel grid: equal dimensions and (nearly) equal affines."""
    if a.grid != b.grid:
        return False
    A, B = a.affine, b.affine
    return bool(
        np.allclose(A[:3, :3], B[:3, :3], atol=atol_dir * max(1.0, float(np.abs(A).max())))
        and np.allclose(A[:3, 3], B[:3, 3], atol=atol_mm)
    )


def _volume_stat(vol: np.ndarray, q: float, stride: int) -> float:
    v = np.asarray(vol[::stride, ::stride, ::stride], dtype=np.float64).ravel()
    v = v[np.isfinite(v)]
    return float(np.percentile(v, q)) if v.size else 0.0


def trailing_noise_volumes(
    path: str | os.PathLike,
    max_noise: int = 4,
    ratio: float = 0.3,
    q: float = 99.0,
    stride: int = 2,
) -> tuple[int, dict]:
    """Count trailing RF-off (pure noise) volumes of a 4-D EPI.

    A trailing volume counts as noise when its ``q``-th intensity percentile is below
    ``ratio`` times that of the brightest volume examined. Volumes are examined from the end
    backwards and counting stops at the first signal volume; at most ``max_noise`` volumes are
    counted and at least one volume always remains. The first three volumes and the last
    ``max_noise + 1`` are read as two blocks (a .nii.gz is decompressed from its start for
    every read, so single-volume reads at the end would decompress the file many times).

    Returns ``(n_noise, details)``; ``details`` holds the statistics for the log.
    """
    img = nib.load(str(path))
    if len(img.shape) < 4 or img.shape[3] < 2:
        return 0, {"n_vols": 1 if len(img.shape) < 4 else int(img.shape[3]), "stats": {}}
    n = int(img.shape[3])
    t0 = max(1, n - max_noise - 1)
    tail = list(range(t0, n))
    head = [i for i in range(min(3, n)) if i < t0]
    stats = {}
    if head:
        block = np.asanyarray(img.dataobj[..., : head[-1] + 1])
        for i in head:
            stats[i] = _volume_stat(block[..., i], q, stride)
    block = np.asanyarray(img.dataobj[..., t0:])
    for i in tail:
        stats[i] = _volume_stat(block[..., i - t0], q, stride)
    del block
    ref = max(stats.values()) if stats else 0.0
    n_noise = 0
    if ref > 0:
        for i in reversed(tail):
            if n_noise >= max_noise or i == 0:
                break
            if stats[i] < ratio * ref:
                n_noise += 1
            else:
                break
    details = {
        "n_vols": n,
        "reference_stat": ref,
        "ratio_threshold": ratio,
        "stats": {int(k): round(v, 3) for k, v in stats.items()},
        "ratios": {int(k): (round(v / ref, 4) if ref else None) for k, v in stats.items()},
    }
    return n_noise, details


def split_volumes(
    path: str | os.PathLike,
    n_keep: int,
    out_keep: str | os.PathLike,
    out_rest: str | os.PathLike | None,
) -> None:
    """Write volumes [0, n_keep) to ``out_keep`` and the rest to ``out_rest`` (header kept).

    The file is read once, as stored (e.g. int16), and each part is written with the
    original scale factors, so the values are bit-identical (Siemens phase images carry
    slope/intercept; reading them scaled would need float64 and rescale lossily).
    """
    img = nib.load(str(path))
    n = int(img.shape[3])
    if not 0 < n_keep <= n:
        raise ValueError(f"cannot keep {n_keep} of {n} volumes")
    proxy = img.dataobj
    raw = np.asanyarray(proxy.get_unscaled()) if hasattr(proxy, "get_unscaled") else np.asanyarray(proxy)
    slope, inter = getattr(proxy, "slope", 1.0), getattr(proxy, "inter", 0.0)
    for part_data, out in ((raw[..., :n_keep], out_keep), (raw[..., n_keep:], out_rest)):
        if out is None or part_data.shape[3] == 0:
            continue
        part = nib.Nifti1Image(part_data, img.affine, img.header.copy())
        part.header.set_data_dtype(img.get_data_dtype())
        part.header.set_slope_inter(slope, inter)
        nib.save(part, str(out))


def mean_image(paths: list[str | os.PathLike], out_path: str | os.PathLike) -> str:
    """Voxel-wise mean of 3-D images on one grid (float32), header of the first."""
    if not paths:
        raise ValueError("mean_image: no images")
    first = nib.load(str(paths[0]))
    acc = np.zeros(first.shape[:3], dtype=np.float64)
    for p in paths:
        img = nib.load(str(p))
        if img.shape[:3] != first.shape[:3]:
            raise ValueError(f"mean_image: {p} is not on the grid of {paths[0]}")
        acc += np.asarray(img.dataobj, dtype=np.float64).reshape(first.shape[:3])
    acc /= len(paths)
    out = nib.Nifti1Image(acc.astype(np.float32), first.affine, first.header)
    out.header.set_data_dtype(np.float32)
    out.header["scl_slope"] = 1.0
    out.header["scl_inter"] = 0.0
    nib.save(out, str(out_path))
    return str(Path(out_path).resolve())


def acquisition_midpoint(meta: dict, n_vols: int, tr: float | None) -> float | None:
    """Seconds since midnight of the middle of a scan: the sidecar's AcquisitionTime (the first
    volume, as dcm2niix writes it) plus half of n_vols x TR; None without an AcquisitionTime."""
    t = meta.get("AcquisitionTime") if isinstance(meta, dict) else None
    m = re.fullmatch(r"\s*(\d{1,2}):(\d{2}):(\d{2}(?:\.\d+)?)\s*", t) if isinstance(t, str) else None
    if not m:
        return None
    start = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))
    return start + (int(n_vols) * float(tr) / 2.0 if tr else 0.0)


def times_follow_series(items: list) -> bool:
    """Whether (series number, midpoint seconds) pairs can order scans in time: every time known
    and increasing with the series number (a session past midnight, or a missing time, falls
    back to the series numbers)."""
    if not items or any(t is None or sn is None for sn, t in items):
        return False
    seq = sorted(items, key=lambda x: x[0])
    return all(a[1] < b[1] for a, b in zip(seq, seq[1:]) if a[0] != b[0])
