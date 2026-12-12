"""The field comparison (``dofmricnap fields``): do a session's field-map scans measure
different fields, beyond what motion correction and pe_correction already handle?

The maps come from the FieldMaps workflow (workflows.py): every field group's TOPUP field (Hz;
one group per field-map scan, as with sdc_fields nearest), moved into the session reference's
head position and onto its grid by the group's rigid link; and, where they can be made, two
independent half-data estimates of each field (split-half). This module only reads them, so
changing it never invalidates Pydra's cache (cli.OUTSIDE_PYDRA).

The measure. A field difference f_g - f_h (Hz) displaces the BOLD along the phase-encode axis by
(f_g - f_h) x readout x voxel size along phase encode (TOPUP's own conversion, with the readout
TOPUP was given). Two parts of it are handled already, so they are removed by a robust fit (least
squares, then Tukey's biweight, as pecorr.py's fit):

- a constant shift: a change of the scanner's frequency moves the whole image along phase
  encode, which the motion correction absorbs as a translation;
- a linear gradient of the displacement: a stretch along phase encode and two shears, which
  pe_correction fits for every run.

What is left, the local difference, is what only a field of its own can correct. Its RMS and the
95th percentile of its size are reported for the brain and its posterior, middle and anterior
thirds (along the scanner's y axis), and for an ROI if one is given.

The noise floor. The same measure applied to the difference of a group's two half estimates.
Each half has at most as many field-map volumes as the full estimate (and half of the reference's
volumes), so a half is at least as noisy as the full estimate: a difference between two groups'
fields that is TOPUP noise only has an RMS of at most sqrt((n_g^2 + n_h^2) / 2), with n the
groups' split-half RMS ("TOPUP noise" in the report). Both halves are moved with the same link,
so the split halves do not see an error of the rigid link between two groups' references; the
report adds what a link error of LINK_PRECISION_MM would cause, from the fields' gradients
(|grad d| x error / sqrt(3)): large only where the field is steep, near the sinuses.
"""

from __future__ import annotations

import json
import os
from itertools import combinations
from pathlib import Path

import nibabel as nib
import numpy as np

from .niftiutil import pe_world_vector

__all__ = ["analyse", "format_report", "robust_affine", "region_masks", "analysis_mask"]

TUKEY_C = 4.685          # Tukey's biweight constant (as pecorr.py)
SCALE_FLOOR_MM = 0.01    # residual scale floor: differences of 10 micrometres are never outliers
ITERATIONS = 25
MIN_VOXELS = 100
LINK_PRECISION_MM = 0.05     # assumed RMS error of a rigid link between two BOLD means (FLIRT:
                             # 0.025-0.065 mm in a known-motion check on 7T test data)


def _load(path) -> tuple[np.ndarray, np.ndarray]:
    img = nib.load(os.fspath(path))
    data = np.asarray(img.dataobj, dtype=np.float64)
    if data.ndim == 4 and data.shape[3] == 1:
        data = data[..., 0]
    return data, np.asarray(img.affine, dtype=np.float64)


def _erode(mask: np.ndarray) -> np.ndarray:
    """One step of 6-neighbour erosion (voxels on the volume's faces are removed)."""
    m = np.asarray(mask, dtype=bool)
    out = m.copy()
    out[0, :, :] = out[-1, :, :] = False
    out[:, 0, :] = out[:, -1, :] = False
    out[:, :, 0] = out[:, :, -1] = False
    for ax in range(3):
        for sh in (1, -1):
            out &= np.roll(m, sh, axis=ax)
    return out


def analysis_mask(reference: np.ndarray, fields: list[np.ndarray]) -> np.ndarray:
    """The voxels compared: the head in the session's undistorted reference (above 20 % of its
    99th percentile), eroded by one voxel, where every field is defined (applywarp writes 0
    outside a map's field of view, which a rotated group's slab edges reach)."""
    ref = np.nan_to_num(np.asarray(reference, dtype=np.float64))
    mask = ref > 0.2 * np.percentile(ref, 99)
    for f in fields:
        mask &= np.isfinite(f) & (f != 0.0)
    return _erode(mask)


def region_masks(mask: np.ndarray, affine, roi: np.ndarray | None = None) -> dict:
    """The brain and its posterior, middle and anterior thirds (by the voxels' scanner y
    coordinate, posterior to anterior), plus the ROI's voxels in the brain if given."""
    idx = np.array(np.nonzero(mask), dtype=np.float64)
    y = (np.asarray(affine, dtype=np.float64)[1, :3] @ idx) + float(affine[1, 3])
    q1, q2 = np.percentile(y, [100 / 3, 200 / 3]) if y.size else (0.0, 0.0)
    regions = {"brain": mask.copy()}
    for name, sel in (("posterior", y < q1), ("middle", (y >= q1) & (y < q2)), ("anterior", y >= q2)):
        r = np.zeros_like(mask)
        r[tuple(idx[:, sel].astype(int))] = True
        regions[name] = r
    if roi is not None:
        regions["roi"] = mask & np.asarray(roi, dtype=bool)
    return regions


def _tukey(r: np.ndarray) -> np.ndarray:
    sigma = max(1.4826 * float(np.median(np.abs(r - np.median(r)))), SCALE_FLOOR_MM)
    u = r / (TUKEY_C * sigma)
    return np.where(np.abs(u) < 1.0, (1.0 - u * u) ** 2, 0.0)


def robust_affine(values: np.ndarray, coords_mm: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A constant plus a linear gradient fitted to ``values`` (N) at ``coords_mm`` (3 x N, about
    their centre): least squares, then Tukey's biweight (iteratively reweighted). Returns
    (constant, gradient per mm along the three axes, residuals)."""
    v = np.asarray(values, dtype=np.float64)
    x = np.asarray(coords_mm, dtype=np.float64)
    x = x - x.mean(axis=1, keepdims=True)
    design = np.column_stack([np.ones(v.size), x.T])
    w = np.ones(v.size)
    beta = None
    for _ in range(ITERATIONS):
        sw = np.sqrt(w)
        new = np.linalg.lstsq(design * sw[:, None], v * sw, rcond=None)[0]
        converged = beta is not None and np.max(np.abs(new - beta)) < 1e-7
        beta = new
        if converged:
            break
        w = _tukey(v - design @ beta)
    return beta[0], beta[1:], v - design @ beta


def _stats(r: np.ndarray, regions: dict, inside: np.ndarray) -> dict:
    """RMS and 95th percentile of |r| per region (r: residuals at the mask's voxels)."""
    full = np.zeros(inside.shape)
    full[inside] = r
    out = {}
    for name, reg in regions.items():
        vals = full[reg]
        out[name] = ({"rms_mm": float(np.sqrt(np.mean(vals ** 2))),
                      "p95_mm": float(np.percentile(np.abs(vals), 95)), "voxels": int(vals.size)}
                     if vals.size else {"rms_mm": None, "p95_mm": None, "voxels": 0})
    return out


def _save(data: np.ndarray, like_affine, path: Path, dtype=np.float32) -> str:
    img = nib.Nifti1Image(np.asarray(data, dtype=dtype), like_affine)
    img.header.set_xyzt_units("mm")
    img.set_sform(like_affine, code=1)
    img.set_qform(like_affine, code=1)
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(img, os.fspath(path))
    return str(path)


def analyse(plan: dict, fields: list, halves_a: list, halves_b: list, session_undistorted,
            summary: list, out_dir, roi=None, why_no_halves: list | None = None) -> dict:
    """Compare every pair of the groups' fields (all on the session grid, in Hz); write the maps
    into ``out_dir``/maps and return the report (see the module docstring)."""
    out_dir = Path(out_dir)
    groups = plan["field_groups"]
    labels = [g["label"] for g in groups]
    if not (len(fields) == len(halves_a) == len(halves_b) == len(groups) == len(summary)):
        raise ValueError("one field, two halves and one summary per group are needed")
    ref, affine = _load(session_undistorted)
    f_hz = [_load(f)[0] for f in fields]
    for f in f_hz:
        if f.shape != ref.shape:
            raise ValueError(f"a field of shape {f.shape} is not on the reference grid {ref.shape}")
    half = [(_load(a)[0], _load(b)[0]) if a is not None and b is not None else None
            for a, b in zip(halves_a, halves_b)]
    used_fields = f_hz + [x for h in half if h for x in h]
    roi_data = None
    if roi is not None:
        roi_data, roi_aff = _load(roi)
        if roi_data.shape != ref.shape or not np.allclose(roi_aff, affine, atol=1e-3):
            raise ValueError(f"the ROI {roi} is not on the motion reference's grid")
    mask = analysis_mask(ref, used_fields)
    if mask.sum() < MIN_VOXELS:
        raise ValueError(f"only {int(mask.sum())} voxels can be compared: is the reference empty?")
    regions = region_masks(mask, affine, roi_data)
    idx = np.array(np.nonzero(mask), dtype=np.float64)
    coords = affine[:3, :3] @ idx + affine[:3, 3:4]          # scanner mm

    r0 = plan["reference"]
    # TOPUP's own conversion: a field f (Hz) shifts the image it corrects by f x readout voxels
    # (the readout given to TOPUP), i.e. f x readout x voxel size along phase encode in mm
    pe_axis = "ijk".index(r0["pe_dir"][0])
    zooms = [float(z) for z in nib.load(os.fspath(session_undistorted)).header.get_zooms()[:3]]
    mm_per_hz = float(r0["readout"]) * zooms[pe_axis]
    unit_note = None
    if any(w.startswith("readout times unknown") for w in plan.get("warnings", [])):
        unit_note = ("readout times unknown: TOPUP worked with an assumed readout, so the "
                     "displacements are what the correction applies, not physical distances")
    v_pe = pe_world_vector(r0["pe_dir"], affine)
    disp = [f * mm_per_hz for f in f_hz]
    # |grad d|^2 of each displacement map (mm per mm), for the link-error estimate below
    grad2 = [sum(gk ** 2 for gk in np.gradient(d, *zooms)) for d in disp]

    maps = out_dir / "maps"
    region_code = np.zeros(mask.shape, np.uint8)
    for code, name in enumerate(("posterior", "middle", "anterior"), 1):
        region_code[regions[name]] = code
    _save(mask.astype(np.uint8), affine, maps / "mask.nii.gz", np.uint8)
    _save(region_code, affine, maps / "regions.nii.gz", np.uint8)
    for lab, d in zip(labels, disp):
        _save(np.where(mask, d, 0.0), affine, maps / f"displacement_{lab}_mm.nii.gz")

    def local(diff: np.ndarray):
        const, grad, res = robust_affine(diff[mask], coords)
        return const, grad, res

    def full(res):
        m = np.zeros(mask.shape)
        m[mask] = res
        return m

    noise, group_rows = [], []
    for g, (grp, h, summ) in enumerate(zip(groups, half, summary)):
        row = {"label": grp["label"], "session": bool(grp["session"]),
               "reference": grp["reference"]["name"],
               "field_map_scans": summ.get("field_map_scans"), "runs": grp["runs"],
               "pose_vs_session": summ.get("pose_vs_session")}
        if h is None:
            noise.append(None)
            row["split_half"] = {"available": False,
                                 "reason": (why_no_halves or [None] * len(groups))[g] or "not computed"}
        else:
            _, _, res = local((h[0] - h[1]) * mm_per_hz)
            st = _stats(res, regions, mask)
            noise.append(st)
            row["split_half"] = {"available": True, "local": st}
            _save(full(res), affine, maps / f"splithalf_{grp['label']}_local_mm.nii.gz")
        group_rows.append(row)

    pairs = []
    for a, b in combinations(range(len(groups)), 2):
        diff = disp[b] - disp[a]
        const, grad, res = local(diff)
        st = _stats(res, regions, mask)
        grad_pct = 100.0 * np.asarray(grad)
        stretch = float(grad_pct @ v_pe)
        shear = float(np.linalg.norm(grad_pct - stretch * v_pe))
        floor, link = {}, {}
        # a rigid link off by an isotropic displacement of RMS size s moves a field d by
        # grad(d) . delta: RMS |grad d| s / sqrt(3); the session's own group has no link
        s2 = [0.0 if groups[g]["session"] else LINK_PRECISION_MM ** 2 for g in (a, b)]
        link_map = np.sqrt((grad2[a] * s2[0] + grad2[b] * s2[1]) / 3.0)
        for name, reg in regions.items():
            link[name] = float(np.sqrt(np.mean(link_map[reg] ** 2))) if reg.any() else None
            if noise[a] is None or noise[b] is None or noise[a][name]["rms_mm"] is None:
                floor[name] = None
            else:
                floor[name] = float(np.sqrt((noise[a][name]["rms_mm"] ** 2 + noise[b][name]["rms_mm"] ** 2) / 2))
        pa, pb = (summary[a].get("pose_vs_session") or {}), (summary[b].get("pose_vs_session") or {})
        pose_diff = {k: (pb.get(k, 0.0) - pa.get(k, 0.0)) for k in ("pitch_deg", "roll_deg", "yaw_deg")}
        pairs.append({
            "a": labels[a], "b": labels[b],
            "pose_difference_deg": pose_diff,
            "difference_rms_mm": float(np.sqrt(np.mean(diff[mask] ** 2))),
            "shift_mm": float(const), "stretch_pe_percent": stretch, "shear_percent": shear,
            "gradient_percent_scanner_xyz": grad_pct.tolist(),
            "local": st, "topup_noise_at_most": floor, "link_error_mm": link,
        })
        _save(np.where(mask, diff, 0.0), affine, maps / f"difference_{labels[a]}_{labels[b]}_mm.nii.gz")
        _save(full(res), affine, maps / f"local_{labels[a]}_{labels[b]}_mm.nii.gz")

    return {
        "subject": plan.get("subject"), "session": plan.get("session"),
        "reference_run": r0["name"], "pe_dir": r0["pe_dir"], "mm_per_hz": float(mm_per_hz),
        "mm_per_hz_note": unit_note,
        "regions": {k: int(v.sum()) for k, v in regions.items()},
        "head_voxels_compared": int(mask.sum()),
        "groups": group_rows, "pairs": pairs,
        "plan_warnings": plan.get("warnings", []),
    }


def _num(x, fmt="{:.2f}") -> str:
    return "  n/a" if x is None else fmt.format(x)


def format_report(rep: dict) -> str:
    """The report as text (what ``dofmricnap fields`` prints and saves)."""
    lines = [f"dofmricnap fields: sub-{rep['subject']} ses-{rep['session']}: {len(rep['groups'])} "
             f"field-map scans, each with its own TOPUP field, compared in the head position of "
             f"the motion reference ({rep['reference_run']})", ""]
    lines.append("Field groups (head pose relative to the session reference: rotation about the "
                 "scanner's x = pitch, y = roll, z = yaw; displacement of the brain's centre)")
    for g in rep["groups"]:
        p = g.get("pose_vs_session") or {}
        pose = ("session reference" if g["session"] else
                f"pitch {p.get('pitch_deg', 0):+.2f}, roll {p.get('roll_deg', 0):+.2f}, "
                f"yaw {p.get('yaw_deg', 0):+.2f} deg; {p.get('centre_shift_mm', 0):.2f} mm")
        scans = ", ".join(g.get("field_map_scans") or [])
        n = len(g["runs"])
        lines.append(f"  {g['label']}: {scans}; reference {g['reference']}; {n} run{'s' * (n != 1)}; {pose}")
        if not g["split_half"]["available"]:
            lines.append(f"      split-half noise: not available ({g['split_half']['reason']})")
    lines += ["", "Local field differences: displacement along the phase-encode axis (mm), after "
              "removing the constant shift (absorbed", "by motion correction) and the stretch and "
              "shears (fitted by pe_correction). Without a real change the local RMS would be about",
              "sqrt(TOPUP noise^2 + link error^2): 'TOPUP noise' bounds what TOPUP's own noise gives "
              "(from each field's two",
              f"half-data estimates); 'link error' is what a {LINK_PRECISION_MM:g} mm error of the rigid "
              "registration between the groups' references would add.", ""]
    hdr = f"    {'region':<11}{'local RMS':>10}{'95th pct':>10}{'TOPUP noise':>13}{'link error':>12}"
    for pr in rep["pairs"]:
        pd = pr["pose_difference_deg"]
        lines.append(f"{pr['a']} vs {pr['b']}: pitch {pd['pitch_deg']:+.2f}, roll {pd['roll_deg']:+.2f}, "
                     f"yaw {pd['yaw_deg']:+.2f} deg apart; whole difference {pr['difference_rms_mm']:.2f} mm "
                     f"RMS = shift {pr['shift_mm']:+.2f} mm, stretch along PE {pr['stretch_pe_percent']:+.2f} %, "
                     f"shear {pr['shear_percent']:.2f} %, and the local part:")
        lines.append(hdr)
        for name, st in pr["local"].items():
            fl, lk = pr["topup_noise_at_most"].get(name), pr["link_error_mm"].get(name)
            lines.append(f"    {name:<11}{_num(st['rms_mm']):>10}{_num(st['p95_mm']):>10}{_num(fl):>13}"
                         f"{_num(lk):>12}")
        lines.append("")
    lines += ["How to read it: a local RMS below about 0.1 mm where you analyse means one field "
              "(with pe_correction) is enough;",
              "a few tenths of a millimetre, well above TOPUP noise and link error, means the runs "
              "near each scan are better",
              "corrected with its own field: preprocess with --sdc-fields nearest and compare the "
              "task results of both settings."]
    if rep.get("mm_per_hz_note"):
        lines += ["", f"Note: {rep['mm_per_hz_note']}."]
    for w in rep.get("plan_warnings", []):
        lines.append(f"Note: {w}")
    return "\n".join(lines) + "\n"


def write_report(rep: dict, out_dir) -> tuple[str, str]:
    out_dir = Path(out_dir)
    (out_dir / "fields_report.json").write_text(json.dumps(rep, indent=2) + "\n")
    text = format_report(rep)
    (out_dir / "fields_report.txt").write_text(text)
    return str(out_dir / "fields_report.json"), str(out_dir / "fields_report.txt")
