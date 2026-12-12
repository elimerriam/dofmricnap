"""Synthetic data for the tests: a smooth phantom, a B0 field, EPI simulation with head
motion and phase-encoding distortion, and writers for BIDS sessions / fake XNAT archives.

Distortion model (per line along the phase-encoding axis j): the object point at
undistorted voxel position y appears at y + s * T * F(y) (s = +1 for 'j', -1 for 'j-',
T = total readout time, F = field in Hz, moving rigidly with the head); intensity is
conserved, so the observed image is g(y(x)) * dy/dx.
"""

from __future__ import annotations

import json
import tarfile
from pathlib import Path

import nibabel as nib
import numpy as np


def make_affine(shape, vox, radiological=True) -> np.ndarray:
    """dcm2niix-like storage (x flipped, det < 0), field of view centred on the origin."""
    a = np.diag([-vox[0] if radiological else vox[0], vox[1], vox[2], 1.0])
    a[:3, 3] = -a[:3, :3] @ ((np.asarray(shape[:3]) - 1) / 2.0)
    return a


def rigid(tx=0.0, ty=0.0, tz=0.0, rx=0.0, ry=0.0, rz=0.0) -> np.ndarray:
    """Head -> scanner transform (mm, degrees), R = Rz Ry Rx about the origin."""
    ax, ay, az = np.radians([rx, ry, rz])
    cx, sx, cy, sy, cz, sz = np.cos(ax), np.sin(ax), np.cos(ay), np.sin(ay), np.cos(az), np.sin(az)
    rxm = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    rym = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rzm = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    m = np.eye(4)
    m[:3, :3] = rzm @ rym @ rxm
    m[:3, 3] = [tx, ty, tz]
    return m


class Phantom:
    """Analytic head-like object (head coordinates, mm) and B0 field (Hz).

    The default field (up to 70 Hz) is smooth; ``field_scale`` scales it and ``sharp_amp``
    adds a narrow bump near the frontal sinus, for 7T-like large and sharp distortions.
    ``pose_bumps`` makes the field change with the head's orientation, as a real field does
    (the motion-by-susceptibility interaction), beyond moving rigidly with the head: each
    (Hz per degree of pitch, Hz per degree of roll, centre in head mm, sigma mm) adds a
    Gaussian bump scaled by the pose's pitch (rotation about x) and roll (about y).
    """

    def __init__(self, seed: int = 0, field_scale: float = 1.0, sharp_amp: float = 0.0,
                 sharp_sigma: float = 7.0, sharp_centre=(0.0, 64.0, -14.0), pose_bumps=()):
        rng = np.random.default_rng(seed)
        self.blobs = [
            (rng.uniform([-40, -50, -22], [40, 50, 22]), rng.uniform(5, 11), rng.uniform(-35, 45))
            for _ in range(30)
        ]
        self.field_scale = field_scale
        self.sharp = (sharp_amp, sharp_sigma, np.asarray(sharp_centre, dtype=float))
        self.pose_bumps = [(float(a), float(b), np.asarray(c, dtype=float), float(s))
                           for a, b, c, s in pose_bumps]

    def g(self, q: np.ndarray) -> np.ndarray:
        x, y, z = q[..., 0], q[..., 1], q[..., 2]
        r = np.sqrt((x / 60) ** 2 + (y / 72) ** 2 + (z / 38) ** 2)
        inside = 1.0 / (1.0 + np.exp(np.clip((r - 1.0) / 0.03, -50, 50)))
        out = 100.0 * inside
        for c, s, amp in self.blobs:
            out = out + amp * inside * np.exp(-np.sum((q - c) ** 2, axis=-1) / (2 * s * s))
        for cx in (12.0, -12.0):
            rv = np.sqrt(((x - cx) / 7) ** 2 + ((y + 5) / 20) ** 2 + (z / 9) ** 2)
            out = out - 45.0 / (1.0 + np.exp(np.clip((rv - 1.0) / 0.1, -50, 50)))
        return np.clip(out, 0.0, None)

    def field(self, q: np.ndarray) -> np.ndarray:
        f = 70.0 * np.exp(-np.sum((q - np.array([0.0, 58.0, -8.0])) ** 2, axis=-1) / (2 * 16.0 ** 2))
        f -= 45.0 * np.exp(-np.sum((q - np.array([46.0, -5.0, -12.0])) ** 2, axis=-1) / (2 * 13.0 ** 2))
        amp, sigma, centre = self.sharp
        f = self.field_scale * f
        if amp:
            f = f + amp * np.exp(-np.sum((q - centre) ** 2, axis=-1) / (2 * sigma ** 2))
        return f

    def field_at(self, q: np.ndarray, pose) -> np.ndarray:
        """The field with the head at ``pose``: field(q) plus the pose-dependent bumps."""
        f = self.field(q)
        if self.pose_bumps:
            pitch, roll = pitch_roll(pose)
            for a_pitch, a_roll, centre, sigma in self.pose_bumps:
                f = f + (a_pitch * pitch + a_roll * roll) * np.exp(
                    -np.sum((q - centre) ** 2, axis=-1) / (2 * sigma ** 2))
        return f


def pitch_roll(pose) -> tuple[float, float]:
    """Rotation about x (pitch) and about y (roll), degrees, of a pose made by ``rigid``
    (R = Rz Ry Rx)."""
    r = np.asarray(pose, dtype=float)[:3, :3]
    return (float(np.degrees(np.arctan2(r[2, 1], r[2, 2]))),
            float(np.degrees(np.arcsin(np.clip(-r[2, 0], -1.0, 1.0)))))


def coarse_phantom() -> Phantom:
    """Phantom for 10-mm-voxel plumbing tests: on such coarse grids the default field would
    fold the image over (its gradient per voxel is 4 times that on a 2.5 mm grid)."""
    return Phantom(field_scale=0.2)


def _world(affine, i, j, k):
    v = np.stack([i, j, k], axis=-1).astype(float)
    return v @ affine[:3, :3].T + affine[:3, 3]


def truth_image(ph: Phantom, shape, affine, pose) -> np.ndarray:
    """Undistorted object at head pose ``pose`` sampled at the voxel centres."""
    i, j, k = np.meshgrid(*[np.arange(n) for n in shape[:3]], indexing="ij")
    p = _world(affine, i, j, k)
    inv = np.linalg.inv(pose)
    return ph.g(p @ inv[:3, :3].T + inv[:3, 3])


def _field_at(ph, q: np.ndarray, pose) -> np.ndarray:
    """The phantom's field with the head at ``pose``: ``field_at`` where the phantom models a
    change with head orientation (Phantom), else ``field`` -- test_fsl_pecorr and
    test_spm_synthetic duck-type a phantom with ``g`` and ``field`` only."""
    f = getattr(ph, "field_at", None)
    return f(q, pose) if f is not None else ph.field(q)


def truth_field(ph: Phantom, shape, affine, pose) -> np.ndarray:
    """The field (Hz) with the head at ``pose``, sampled at the voxel centres."""
    i, j, k = np.meshgrid(*[np.arange(n) for n in shape[:3]], indexing="ij")
    p = _world(affine, i, j, k)
    inv = np.linalg.inv(pose)
    return _field_at(ph, p @ inv[:3, :3].T + inv[:3, 3], pose)


def simulate_epi(ph: Phantom, shape, affine, pose, pe_sign: int, readout: float,
                 noise: float = 1.0, rng=None, oversample: int = 8) -> np.ndarray:
    """One EPI volume: object at ``pose`` displaced along j by pe_sign * readout * field."""
    nx, ny, nz = shape[:3]
    inv = np.linalg.inv(pose)
    jf = np.linspace(-8.0, ny + 7.0, (ny + 15) * oversample + 1)
    ia, kc = np.meshgrid(np.arange(nx, dtype=float), np.arange(nz, dtype=float), indexing="ij")
    big = (nx, nz, jf.size)
    p = _world(affine, np.broadcast_to(ia[..., None], big), np.broadcast_to(jf, big),
               np.broadcast_to(kc[..., None], big))
    q = p @ inv[:3, :3].T + inv[:3, 3]
    jobs = jf + pe_sign * readout * _field_at(ph, q, pose)          # (nx, nz, nf), increasing in jf
    djo = np.gradient(jobs, jf, axis=2)
    if djo.min() <= 0.02:
        raise ValueError(f"the field folds the image over (d(position)/dj down to {djo.min():.3f}); "
                         "the distortion model needs an invertible mapping")
    jgrid = np.arange(ny, dtype=float)
    jt = np.empty((nx, nz, ny))
    jac = np.empty((nx, nz, ny))
    for a in range(nx):
        for c in range(nz):
            jt[a, c] = np.interp(jgrid, jobs[a, c], jf)
            jac[a, c] = np.interp(jgrid, jobs[a, c], 1.0 / djo[a, c])
    small = (nx, nz, ny)
    p2 = _world(affine, np.broadcast_to(ia[..., None], small), jt, np.broadcast_to(kc[..., None], small))
    q2 = p2 @ inv[:3, :3].T + inv[:3, 3]
    out = np.transpose(ph.g(q2) * jac, (0, 2, 1))        # (nx, ny, nz)
    if noise:
        rng = rng or np.random.default_rng(1)
        out = out + rng.normal(0.0, noise, out.shape)
    return out


def fsl_true_matrix(affine, shape, zooms, pose_i, pose_ref) -> np.ndarray:
    """The FLIRT matrix (FSL scaled-voxel mm) that maps volume i onto the reference."""
    from dofmricnap.fslxfm import scaled_voxel_matrix

    s = scaled_voxel_matrix(shape, zooms, affine)
    return s @ np.linalg.inv(affine) @ pose_ref @ np.linalg.inv(pose_i) @ affine @ np.linalg.inv(s)


def save_nifti(data, affine, path, tr=None, dtype=np.float32) -> Path:
    img = nib.Nifti1Image(np.asarray(data, dtype=dtype), affine)
    zooms = list(np.sqrt((affine[:3, :3] ** 2).sum(axis=0)))
    if np.asarray(data).ndim == 4:
        zooms.append(tr or 1.0)
    img.header.set_zooms(zooms)
    img.header.set_xyzt_units("mm", "sec")
    img.header.set_qform(affine, code=1)
    img.header.set_sform(affine, code=1)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(img, path)
    return path


def write_json(path, data) -> None:
    Path(path).write_text(json.dumps(data, indent=2))


def make_bids_session(root, ph: Phantom, shape=(64, 72, 36), vox=(2.5, 2.5, 2.5), n_vols=30,
                      motion=None, scheme="reverse", readout=0.05, tr=2.0, noise=1.0,
                      fmap_pose=None, fmap_vols=3, subject="01", session="01", seed=3,
                      field_strength=None) -> dict:
    """A BIDS session with one BOLD run (j-, 'AP') and the field-map EPIs of ``scheme``.

    ``field_strength`` (tesla) goes into every sidecar as MagneticFieldStrength, as dcm2niix
    writes it. Returns the ground truth: affine, poses, reference index, raw volumes.
    """
    rng = np.random.default_rng(seed)
    b0 = {} if field_strength is None else {"MagneticFieldStrength": field_strength}
    affine = make_affine(shape, vox)
    motion = motion or [rigid() for _ in range(n_vols)]
    fmap_pose = rigid(1.0, -0.8, 0.6, 0.6, -0.5, 0.4) if fmap_pose is None else fmap_pose
    ses = Path(root) / f"sub-{subject}" / f"ses-{session}"
    pre = f"sub-{subject}_ses-{session}"
    vols = [simulate_epi(ph, shape, affine, motion[t], -1, readout, noise, rng) for t in range(n_vols)]
    bold = np.stack(vols, axis=3)
    bname = f"{pre}_task-synth_run-01_bold"
    save_nifti(bold, affine, ses / "func" / f"{bname}.nii.gz", tr=tr)
    write_json(ses / "func" / f"{bname}.json", {
        "PhaseEncodingDirection": "j-", "TotalReadoutTime": readout, "RepetitionTime": tr,
        "TaskName": "synth", "SeriesNumber": 5, **b0})
    intended = [f"ses-{session}/func/{bname}.nii.gz"]
    if scheme in ("reverse", "pair"):
        pa = np.stack([simulate_epi(ph, shape, affine, fmap_pose, +1, readout, noise, rng)
                       for _ in range(fmap_vols)], axis=3)
        save_nifti(pa, affine, ses / "fmap" / f"{pre}_dir-PA_run-01_epi.nii.gz", tr=tr)
        write_json(ses / "fmap" / f"{pre}_dir-PA_run-01_epi.json", {
            "PhaseEncodingDirection": "j", "TotalReadoutTime": readout, "SeriesNumber": 7,
            "IntendedFor": intended, **b0})
    if scheme == "pair":
        ap = np.stack([simulate_epi(ph, shape, affine, fmap_pose, -1, readout, noise, rng)
                       for _ in range(fmap_vols)], axis=3)
        save_nifti(ap, affine, ses / "fmap" / f"{pre}_dir-AP_run-01_epi.nii.gz", tr=tr)
        write_json(ses / "fmap" / f"{pre}_dir-AP_run-01_epi.json", {
            "PhaseEncodingDirection": "j-", "TotalReadoutTime": readout, "SeriesNumber": 6,
            "IntendedFor": intended, **b0})
    write_json(Path(root) / "dataset_description.json", {"Name": "synthetic", "BIDSVersion": "1.10.0"})
    return {"affine": affine, "shape": shape, "zooms": vox, "poses": motion,
            "reference_index": (n_vols - 1) // 2, "raw": bold, "session_dir": ses}


def make_layout_session(root, ph: Phantom, layout, shape=(16, 16, 8), vox=(10.0, 10.0, 10.0),
                        n_vols=4, fmap_vols=3, readout=0.05, tr=2.0, noise=0.0, seed=3,
                        motion=None, subject="01", session="01", field_strength=None) -> dict:
    """A BIDS session acquired in the order of ``layout``, for the field groups.

    Each item is 'bold' (a run, PE j-, 'AP'), 'blip' (a lone reverse-PE field-map EPI, PE j)
    or 'pair' (PA then AP field-map EPIs, two series), or (kind, pose) to put the head at a
    pose; series numbers follow the order, from 1. ``motion``: {run number: per-volume poses}
    for runs that move. Returns the ground truth: affine, the runs (name, poses, series) and
    the field-map scans (names, pose, series of the first), and the session folder.
    """
    rng = np.random.default_rng(seed)
    b0 = {} if field_strength is None else {"MagneticFieldStrength": field_strength}
    affine = make_affine(shape, vox)
    ses = Path(root) / f"sub-{subject}" / f"ses-{session}"
    pre = f"sub-{subject}_ses-{session}"
    runs, fmaps = [], []
    sn = 0
    for item in layout:
        kind, pose = (item, rigid()) if isinstance(item, str) else item
        if kind == "bold":
            sn += 1
            n = len(runs) + 1
            poses = (motion or {}).get(n) or [pose] * n_vols
            vols = [simulate_epi(ph, shape, affine, p, -1, readout, noise, rng) for p in poses]
            name = f"{pre}_task-synth_run-{n:02d}_bold"
            save_nifti(np.stack(vols, axis=3), affine, ses / "func" / f"{name}.nii.gz", tr=tr)
            write_json(ses / "func" / f"{name}.json", {
                "PhaseEncodingDirection": "j-", "TotalReadoutTime": readout, "RepetitionTime": tr,
                "TaskName": "synth", "SeriesNumber": sn, **b0})
            runs.append({"name": f"{name}.nii.gz", "poses": poses, "series": sn})
        elif kind in ("blip", "pair"):
            n = len(fmaps) + 1
            names, first = [], sn + 1
            for d, sign, pe in [("PA", +1, "j")] + ([("AP", -1, "j-")] if kind == "pair" else []):
                sn += 1
                data = np.stack([simulate_epi(ph, shape, affine, pose, sign, readout, noise, rng)
                                 for _ in range(fmap_vols)], axis=3)
                name = f"{pre}_dir-{d}_run-{n:02d}_epi"
                save_nifti(data, affine, ses / "fmap" / f"{name}.nii.gz", tr=tr)
                write_json(ses / "fmap" / f"{name}.json", {
                    "PhaseEncodingDirection": pe, "TotalReadoutTime": readout, "SeriesNumber": sn, **b0})
                names.append(f"{name}.nii.gz")
            fmaps.append({"names": names, "pose": pose, "series": first})
        else:
            raise ValueError(f"unknown layout item {kind!r}")
    write_json(Path(root) / "dataset_description.json", {"Name": "synthetic", "BIDSVersion": "1.10.0"})
    return {"affine": affine, "shape": shape, "zooms": vox, "runs": runs, "fmaps": fmaps,
            "session_dir": ses}


def make_fake_xnat_archive(path, series: list[dict]) -> Path:
    """A .tgz laid out like an XNAT download, for the fake dcm2niix.

    Each series dict: id, type, name, meta, data (ndarray), affine, zooms.
    """
    path = Path(path)
    stage = path.parent / (path.name + "_stage")
    for s in series:
        d = stage / "SESSION1" / "scans" / f"{s['id']}-{s['type']}" / "resources" / "DICOM" / "files"
        d.mkdir(parents=True)
        dcm = bytearray(132)
        dcm[128:132] = b"DICM"
        (d / "1.dcm").write_bytes(bytes(dcm))
        np.save(d / "fake_data.npy", np.asarray(s["data"], dtype=np.float32))
        write_json(d / "fake_series.json", {"name": s["name"], "meta": s["meta"],
                                            "affine": np.asarray(s["affine"]).tolist(),
                                            "zooms": list(s["zooms"])})
    with tarfile.open(path, "w:gz") as tf:
        tf.add(stage / "SESSION1", arcname="SESSION1")
    return path


def warp_affine3(vol, t):
    """mrTools' warpAffine3(vol, t, NaN, 0, 'linear'): out(r, c, s) = vol at t * [c; r; s; 1],
    1-based (column = x, row = y), trilinear, NaN outside the volume (= MATLAB's to 5e-8 in
    validation/mrtools_export_check.m, 2026-12-08)."""
    ny, nx, nz = vol.shape
    r, c, s = np.meshgrid(np.arange(1, ny + 1), np.arange(1, nx + 1), np.arange(1, nz + 1),
                          indexing="ij")
    w = np.asarray(t, float) @ np.stack([c.ravel(), r.ravel(), s.ravel(), np.ones(r.size)])
    q = np.stack([w[1] - 1.0, w[0] - 1.0, w[2] - 1.0])        # 0-based (row, col, slice)
    hi = np.array(vol.shape, float)[:, None] - 1.0
    inside = np.all((q >= -1e-9) & (q <= hi + 1e-9), axis=0)
    q = np.clip(q, 0.0, hi)
    i0 = np.minimum(np.floor(q).astype(int), np.array(vol.shape)[:, None] - 2)
    f = q - i0
    out = np.zeros(q.shape[1])
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                wt = (f[0] if dx else 1 - f[0]) * (f[1] if dy else 1 - f[1]) * (f[2] if dz else 1 - f[2])
                out += wt * vol[i0[0] + dx, i0[1] + dy, i0[2] + dz]
    out[~inside] = np.nan
    return out.reshape(vol.shape)
