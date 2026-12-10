"""Copying the workflow's results out of the cache into a BIDS-derivatives folder."""

from __future__ import annotations

import json
import os
import re
import shutil
from pathlib import Path

from . import __version__
from .spm import SPM_INTERP

__all__ = ["publish_derivatives"]


def _interpolation_name(setting: str) -> str:
    """The interpolation setting as words for the sidecars."""
    return {"bspline5": "5th-order B-spline", "spline": "cubic B-spline (FSL applywarp)",
            "trilinear": "trilinear", "sinc": "sinc (FSL applywarp)",
            "nn": "nearest-neighbour"}.get(setting, str(setting))


def _place(src, dst: Path) -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    src = os.fspath(src)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)
    return str(dst)


def _json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, default=str) + "\n")


MOTION_COLUMNS = {
    "trans_x": {"Description": "translation of the volume->reference transform (FLIRT's, or SPM "
                               "Realign & Unwarp's final one as a FLIRT matrix; the rigid motion "
                               "only, without pe_correction) about the reference's centre, FSL "
                               "scaled-voxel x axis", "Units": "mm"},
    "trans_y": {"Description": "as trans_x, y axis", "Units": "mm"},
    "trans_z": {"Description": "as trans_x, z axis", "Units": "mm"},
    "rot_x": {"Description": "rotation about x (R = Rz Ry Rx)", "Units": "degrees"},
    "rot_y": {"Description": "rotation about y", "Units": "degrees"},
    "rot_z": {"Description": "rotation about z", "Units": "degrees"},
    "framewise_displacement": {"Description": "Power et al. 2012 FD (50 mm sphere); 0 for the "
                                              "first volume", "Units": "mm"},
    "rms_abs": {"Description": "Jenkinson RMS displacement to the reference (80 mm sphere)",
                "Units": "mm"},
    "rms_rel": {"Description": "Jenkinson RMS displacement to the previous volume", "Units": "mm"},
}


def publish_derivatives(out, deriv_root, bids_root, subject: str, session: str, settings: dict,
                        overwrite: bool = False) -> Path:
    """Write ``derivatives/dofmricnap/sub-X/ses-Y`` from the Preprocess workflow's outputs."""
    deriv_root = Path(deriv_root)
    ses = deriv_root / f"sub-{subject}" / f"ses-{session}"
    if ses.exists():
        if not overwrite:
            raise FileExistsError(f"{ses} exists; use --overwrite to replace it")
        shutil.rmtree(ses)
    ses.mkdir(parents=True)
    plan = out.plan
    prefix = f"sub-{subject}_ses-{session}"

    # session level: reference, distortion correction, TOPUP's own files
    _place(out.reference, ses / f"{prefix}_desc-distorted_boldref.nii.gz")
    _place(out.premat_base, ses / "xfm" / f"{prefix}_desc-premat_xfm.mat")
    _place(out.postmat, ses / "xfm" / f"{prefix}_desc-postmat_xfm.mat")
    if out.sdc_warp is not None:
        _place(out.reference_undistorted, ses / f"{prefix}_desc-undistorted_boldref.nii.gz")
        _place(out.sdc_warp, ses / "xfm" / f"{prefix}_desc-sdc_warp.nii.gz")
        _place(out.warp, ses / "xfm" / f"{prefix}_desc-topupk_warp.nii.gz")
        _place(out.field_hz, ses / f"{prefix}_desc-topup_fieldmap.nii.gz")
        _place(out.jacobian, ses / f"{prefix}_desc-sdc_jacobian.nii.gz")
        if out.ref_to_topup is not None:
            _place(out.ref_to_topup, ses / "xfm" / f"{prefix}_desc-reftotopup_xfm.mat")
        for f in out.topup_files:
            _place(f, ses / "topup" / Path(os.fspath(f)).name)
    _json(ses / f"{prefix}_desc-plan.json", plan)
    spm_files = list(getattr(out, "spm_files", None) or [])
    for f in spm_files:
        _place(f, ses / "spm" / Path(os.fspath(f)).name)
    method = settings.get("motion_correction", "flirt")
    interp_words = _interpolation_name(settings.get("interpolation", "bspline5"))

    # per run
    func = ses / "func"
    pe_mats = list(getattr(out, "pecorr_mats", None) or [None] * len(plan["runs"]))
    pe_reports = list(getattr(out, "pecorr_reports", None) or [None] * len(plan["runs"]))
    for run, preproc, mean, tsv, mats, pe_mat, pe_report in zip(
            plan["runs"], out.preproc_bold, out.mean_bold, out.motion_tsv, out.mats, pe_mats,
            pe_reports):
        stem = re.sub(r"_bold\.nii(\.gz)?$", "", run["name"])
        _place(preproc, func / f"{stem}_desc-preproc_bold.nii.gz")
        _place(mean, func / f"{stem}_desc-mean_bold.nii.gz")
        _place(tsv, func / f"{stem}_desc-motion_timeseries.tsv")
        _json(func / f"{stem}_desc-motion_timeseries.json", MOTION_COLUMNS)
        xdir = func / f"{stem}_desc-{'spm' if method == 'spm_unwarp' else 'flirt'}_xfm"
        for i, m in enumerate(mats):
            _place(m, xdir / f"MAT_{i:04d}")
        pe_info = json.loads(Path(os.fspath(pe_report)).read_text()) if pe_report else {}
        if pe_info.get("enabled"):
            _place(pe_mat, func / f"{stem}_desc-pecorr_xfm.mat")
            _place(pe_report, func / f"{stem}_desc-pecorr.json")
        src = Path(run["path"])
        raw_meta = {}
        js = src.with_name(re.sub(r"\.nii(\.gz)?$", ".json", src.name))
        if js.exists():
            raw_meta = json.loads(js.read_text())
        try:
            source = "bids:raw:" + src.resolve().relative_to(Path(bids_root).resolve()).as_posix()
        except ValueError:
            source = str(src)
        modulated = bool(settings.get("jacobian_modulation")) and plan["scheme"] != "none"
        sdc = plan["scheme"] != "none"
        if method == "spm_unwarp":
            description = (
                "SPM Realign & Unwarp: every volume realigned to one session reference, Unwarp's "
                "model of the distortion's change with head rotation (pitch and roll) estimated "
                "over all runs at once"
                + (", with TOPUP's field as its static field map" if sdc else
                   "; no static distortion correction")
                + f"; one SPM resampling per volume (B-spline degree "
                  f"{SPM_INTERP.get(settings.get('interpolation', 'bspline5'), '?')}), on the "
                  "reference's grid and in its head position"
                + ("; intensities multiplied by TOPUP's Jacobian (distortion pile-up/stretch "
                   "undone, as in the FLIRT path; SPM's own modulation not used)." if modulated
                   else "; no Jacobian intensity modulation."))
        elif sdc:
            description = (
                "Head motion (FLIRT, 6 dof, every volume to one session reference) and TOPUP "
                "distortion correction applied together"
                + (", with each run's phase-encode stretch/shears relative to the reference "
                   "(pecorr)" if pe_info.get("applied") else "")
                + f": one combined warp and one {interp_words} interpolation per volume, on the "
                  "reference's grid and in its head position"
                + ("; intensities multiplied by TOPUP's Jacobian (distortion pile-up/stretch "
                   "undone)." if modulated else "; no Jacobian intensity modulation."))
        else:
            description = (
                "Head motion correction (FLIRT, 6 dof, every volume to one session reference)"
                + (", with each run's phase-encode stretch/shears relative to the reference "
                   "(pecorr)" if pe_info.get("applied") else "")
                + f", one {interp_words} interpolation per volume; no distortion correction.")
        _json(func / f"{stem}_desc-preproc_bold.json", {
            "Sources": [source],
            "TaskName": raw_meta.get("TaskName"),
            "RepetitionTime": run.get("tr"),
            "SkullStripped": False,
            "Description": description,
            "MotionCorrection": method,
            "PhaseEncodeCorrection": (
                {k: pe_info.get(k) for k in ("applied", "reason", "g_percent", "rigid_translation_mm",
                                             "rigid_rotation_deg", "pe_displacement_rms_mm",
                                             "pe_displacement_max_mm", "block_volumes")}
                if pe_info.get("enabled") else None),
            "DistortionCorrection": plan["scheme"],
            "JacobianModulation": modulated,
            "MotionReference": plan["reference"]["name"],
            "ReferenceMethod": settings.get("reference_method"),
            "ReferenceVolumes": (settings.get("reference_volumes")
                                 if settings.get("reference_method") == "mean" else None),
            "FlirtCost": settings.get("flirt_cost") if method == "flirt" else None,
            "Interpolation": settings.get("interpolation", "bspline5"),
            "GeneratedBy": [{"Name": "dofmricnap", "Version": __version__}],
        })

    desc = deriv_root / "dataset_description.json"
    if not desc.exists():
        deriv_root.mkdir(parents=True, exist_ok=True)
        _json(desc, {
            "Name": "dofmricnap derivatives",
            "BIDSVersion": "1.10.0",
            "DatasetType": "derivative",
            "GeneratedBy": [{"Name": "dofmricnap", "Version": __version__}],
            "SourceDatasets": [{"URL": Path(bids_root).resolve().as_uri()}],
        })
    return ses
