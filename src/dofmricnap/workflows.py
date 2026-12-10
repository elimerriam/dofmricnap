"""Pydra 1.0 tasks and workflows.

Each task is a thin wrapper around a function in ``steps``/``bids``/``plan``; it runs in its
own cache folder (Pydra makes that the working directory), so its files land there and
its outputs are absolute paths. Splits fan out over DICOM series, BOLD runs and volumes.

Paths that point *into the cache* are passed as ``str``: the cache folder's name is the
producing task's checksum, so a changed input upstream always yields a new path. Files
from outside (the archive, the BIDS session) are ``File`` and hashed by content.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from fileformats.generic import File
from pydra.compose import python, workflow

from . import archive as _archive
from . import bids as _bids
from . import pecorr as _pecorr
from . import plan as _plan
from . import spm as _spm
from . import steps as _steps

# =========================================================================== ingest


@python.define(outputs=["dicom_dirs"])
def ExtractArchive(archive: File) -> list[str]:
    """Extract the XNAT archive; return the folders that hold DICOM files."""
    dest = Path.cwd() / "extracted"
    _archive.extract_archive(archive, dest)
    dirs = _archive.find_dicom_dirs(dest)
    if not dirs:
        raise RuntimeError(f"no DICOM files found in {archive}")
    return [str(d) for d in dirs]


@python.define(outputs=["out_dir", "note"])
def Dcm2niix(dicom_dir: str) -> tuple[str, str]:
    """dcm2niix on one series folder (a failure is reported, not raised)."""
    out = Path.cwd() / _archive.safe_label(_archive.xnat_scan_label(dicom_dir))
    note = _steps.dcm2niix(dicom_dir, out)
    return str(out), note


@python.define(outputs=["bids_root", "summary"])
def BuildBids(conversions: list[str], notes: list[str], subject: str, session: str,
              config: dict) -> tuple[str, dict]:
    """Classify every converted series and write a one-session BIDS dataset."""
    root = Path.cwd() / "bids"
    summary = _bids.build_session(
        conversions, root, subject, session, _bids.IngestConfig.from_dict(config),
        sources=[Path(c).name for c in conversions],
        conversion_notes=[n for n in notes if n],
    )
    return str(root), summary


@workflow.define(outputs={"bids_root": str, "summary": dict})
def Ingest(archive: File, subject: str, session: str, config: dict):
    """XNAT archive -> dcm2niix (one task per series) -> BIDS session (in the cache)."""
    extract = workflow.add(ExtractArchive(archive=archive))
    convert = workflow.add(Dcm2niix().split(dicom_dir=extract.dicom_dirs).combine("dicom_dir"))
    build = workflow.add(BuildBids(conversions=convert.out_dir, notes=convert.note,
                                   subject=subject, session=session, config=config))
    return build.bids_root, build.summary


# =========================================================================== planning


@python.define(outputs=["plan", "bold_files", "reference_bold", "sbref", "pe_dirs"])
def PlanSession(session_dir: str, subject: str, session: str, settings: dict,
                fingerprint: str) -> tuple[dict, list[File], File, File | None, list[str]]:
    """Choose runs, reference, TOPUP scheme; check geometry and readout times.

    ``fingerprint`` (names, sizes, mtimes of the session's files) makes the plan, and
    everything that reads it, rerun when the BIDS session changes.
    """
    plan = _plan.plan_session(session_dir, subject, session, _plan.PreprocConfig.from_dict(settings))
    plan["fingerprint"] = fingerprint
    Path("plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    return (plan, [r["path"] for r in plan["runs"]], plan["reference"]["path"], plan["sbref"],
            [r["pe_dir"] for r in plan["runs"]])


# =========================================================================== motion reference


@python.define(outputs=["volumes", "target"])
def ReferenceVolumes(bold: File, method: str, n_volumes: int) -> tuple[list[File], File]:
    """Volumes around the middle of the reference run, and the middle volume itself."""
    return _steps.reference_volumes(bold, method, n_volumes)


@python.define(outputs=["mat"])
def FlirtVolume(volume: File, reference: File, cost: str = "corratio",
                search: bool = False) -> File:
    """6-dof FLIRT of one volume to the reference: the matrix only (motion estimation)."""
    return _steps.flirt_rigid(volume, reference, "flirt.mat", cost=cost, search=search)[0]


@python.define(outputs=["mat", "resampled"])
def FlirtResample(volume: File, reference: File, cost: str = "corratio") -> tuple[File, File]:
    """6-dof FLIRT of one volume to the reference, with the resampled image (for averaging)."""
    return _steps.flirt_rigid(volume, reference, "flirt.mat", cost=cost, search=False,
                              out_image="flirt.nii.gz")


@python.define(outputs=["mean"])
def MeanImage(images: list[File]) -> File:
    return _steps.mean_of(images, "mean.nii.gz")


@python.define(outputs=["out"])
def PassThrough(image: File) -> File:
    return image


@workflow.define(outputs={"reference": File})
def MotionReference(bold: File, sbref: File | None, method: str, n_volumes: int, cost: str):
    """The motion reference: 'mean' (default), 'middle' volume, or the run's 'sbref'.

    The constructor runs when the node executes, so ``method`` and ``sbref`` are values here.
    """
    if method == "sbref":
        if sbref is None:
            raise ValueError("reference_method is 'sbref' but the reference run has no SBRef")
        return workflow.add(PassThrough(image=sbref)).out
    vols = workflow.add(ReferenceVolumes(bold=bold, method=method, n_volumes=n_volumes))
    if method == "middle":
        return vols.target
    reg = workflow.add(
        FlirtResample(reference=vols.target, cost=cost)
        .split(volume=vols.volumes)
        .combine("volume")
    )
    return workflow.add(MeanImage(images=reg.resampled)).mean


# =========================================================================== TOPUP


@python.define(outputs=["imain", "datain", "same_index", "field_strength"])
def PrepareTopup(plan: dict, reference: File, max_volumes: int) -> tuple[File, File, int, float | None]:
    r = _steps.prepare_topup(plan, reference, max_volumes)
    return r["imain"], r["datain"], r["same_index"], r["field_strength"]


@python.define(outputs=["fieldcoef", "movpar", "field", "corrected", "warps", "rbms",
                        "jacobians", "log", "info"])
def Topup(imain: File, datain: File, config: str = "auto", threads: int = 0,
          field_strength: float | None = None) -> tuple[
        File, File, File, File, list[File], list[File], list[File], File, File]:
    """TOPUP; 'auto' config: b02b0_7T.cnf for 7T data, else the fastest stock config; odd
    dimensions are padded to the config's subsampling and the outputs cropped back."""
    r = _steps.run_topup(imain, datain, config, threads, field_strength)
    return (r["fieldcoef"], r["movpar"], r["field"], r["corrected"], r["warps"], r["rbms"],
            r["jacobians"], r["log"], r["info"])


_LINK_OUTPUTS = ["premat_base", "postmat", "warp", "sdc_warp", "reference_undistorted",
                 "jacobian", "field_hz", "ref_to_topup", "topup_files"]


@python.define(outputs=_LINK_OUTPUTS)
def LinkReference(reference: File, plan: dict, imain: File, datain: File, same_index: int,
                  warps: list[File], rbms: list[File], jacobians: list[File], field: File,
                  fieldcoef: File, movpar: File, corrected: File, log: File, info: File,
                  cost: str = "corratio", jacobian_modulation: bool = False,
                  interp: str = "bspline5") -> tuple[
                      File, File, File, File, File, File, File, File | None, list[File]]:
    """premat_base = B A, postmat = (B A)^-1, TOPUP warp k, QC images on the reference grid
    (the undistorted reference interpolated like the BOLD, with ``interp``)."""
    r = _steps.link_reference(reference, plan, imain, same_index, warps, rbms, jacobians,
                              field, cost, jacobian_modulation, interp)
    topup_files = [imain, datain, fieldcoef, movpar, field, corrected, log, info]
    return (r["premat_base"], r["postmat"], r["warp"], r["sdc_warp"],
            r["reference_undistorted"], r["jacobian"], r["field_hz"], r["ref_to_topup"],
            topup_files)


@python.define(outputs=_LINK_OUTPUTS)
def NoSdcLink(reference: File) -> tuple[File, File, File | None, File | None, File | None,
                                        File | None, File | None, File | None, list[File]]:
    """Identity matrices and no warp: motion correction only (--no-sdc)."""
    r = _steps.identity_link()
    return r["premat_base"], r["postmat"], None, None, None, None, None, None, []


# =========================================================================== one run


@python.define(outputs=["volumes"])
def SplitRun(bold: File) -> list[File]:
    return _steps.split_4d(bold, "vol")


@python.define(outputs=["mat", "report"])
def PeCorrection(volumes: list[File], mats: list[File], reference: File, pe_dir: str,
                 n_volumes: int = 21) -> tuple[File, File]:
    """The run's phase-encode correction F^-1 (pecorr.py) from its middle block of volumes."""
    return _pecorr.pe_correction(volumes, mats, reference, pe_dir, n_volumes)


@python.define(outputs=["mat", "report"])
def NoPeCorrection() -> tuple[File, File]:
    """pe_correction off: identity (the premats are then exactly as without it)."""
    return _steps.identity_pe_correction()


@python.define(outputs=["corrected", "premat"])
def ResampleVolume(volume: File, mat: File, reference: File, premat_base: File, postmat: File,
                   warp: File | None = None, interp: str = "bspline5",
                   keep_warp: bool = False, jacobian: File | None = None,
                   pe_mat: File | None = None) -> tuple[File, File]:
    """Motion matrix (+ the run's phase-encode correction) + TOPUP warp -> one warp -> one
    interpolation of this volume (then, with ``jacobian``, the voxel-wise intensity correction)."""
    return _steps.resample_volume(volume, mat, reference, premat_base, postmat, warp,
                                  interp=interp, keep_warp=keep_warp, jacobian=jacobian,
                                  pe_mat=pe_mat)


@python.define(outputs=["preproc", "mean"])
def MergeRun(volumes: list[File], bold: File) -> tuple[File, File]:
    """The run's corrected volumes as one 4-D file and its mean, named after the run (unique
    names across runs: see steps.run_stem)."""
    stem = _steps.run_stem(bold)
    preproc = _steps.merge_4d(volumes, f"{stem}_preproc_bold.nii.gz", _steps.run_tr(bold))
    return preproc, _steps.temporal_mean(preproc, f"{stem}_mean_bold.nii.gz")


@python.define(outputs=["tsv"])
def MotionTable(mats: list[File], reference: File) -> File:
    return _steps.motion_tsv(mats, reference, "motion.tsv")


@workflow.define(outputs={"preproc_bold": File, "mean_bold": File, "motion_tsv": File,
                          "mats": list[File], "premats": list[File],
                          "pecorr_mat": File, "pecorr_report": File})
def ProcessRun(bold: File, reference: File, premat_base: File, postmat: File,
               warp: File | None, cost: str, search: bool, interp: str, keep_warps: bool,
               jacobian: File | None = None, pe_dir: str | None = None,
               pe_correction: bool = False, pe_volumes: int = 21):
    """Split, FLIRT every volume to the reference, (fit the run's phase-encode correction,)
    resample every volume once, merge. ``pe_correction`` is a value here (constructor time)."""
    split = workflow.add(SplitRun(bold=bold))
    reg = workflow.add(
        FlirtVolume(reference=reference, cost=cost, search=search)
        .split(volume=split.volumes)
        .combine("volume")
    )
    if pe_correction:
        pe = workflow.add(PeCorrection(volumes=split.volumes, mats=reg.mat, reference=reference,
                                       pe_dir=pe_dir, n_volumes=pe_volumes))
    else:
        pe = workflow.add(NoPeCorrection())
    res = workflow.add(
        ResampleVolume(reference=reference, premat_base=premat_base, postmat=postmat,
                       warp=warp, interp=interp, keep_warp=keep_warps, jacobian=jacobian,
                       pe_mat=pe.mat)
        .split(("volume", "mat"), volume=split.volumes, mat=reg.mat)
        .combine("volume")
    )
    merge = workflow.add(MergeRun(volumes=res.corrected, bold=bold))
    motion = workflow.add(MotionTable(mats=reg.mat, reference=reference))
    return merge.preproc, merge.mean, motion.tsv, reg.mat, res.premat, pe.mat, pe.report


# =========================================================================== SPM


@python.define(outputs=["preproc_bold", "mean_bold", "motion_tsv", "mats", "premats",
                        "spm_files", "pecorr_mats", "pecorr_reports"])
def SpmUnwarp(plan: dict, bold_files: list[File], reference: File, sdc_warp: File | None,
              matlab: str | None, spm_dir: str | None, options: dict,
              jacobian: File | None = None) -> tuple[
                  list[File], list[File], list[File], list[list[File]], list[list[File]],
                  list[File], list[File], list[File]]:
    """SPM Realign & Unwarp of every run at once (spm.py): realigned to the reference, one
    Unwarp model over all runs, TOPUP's warp as the static field, one SPM resampling; with
    ``jacobian`` (jacobian_modulation) TOPUP's Jacobian multiplied in, as in the FLIRT path."""
    runs = [dict(r, path=os.fspath(f)) for r, f in zip(plan["runs"], bold_files)]
    out = _spm.spm_unwarp(runs, reference, sdc_warp, _spm.find_matlab(matlab),
                          _spm.find_spm(spm_dir), options, jacobian=jacobian)
    # no phase-encode correction here (Unwarp models the distortion's changes itself)
    pe = [_steps.identity_pe_correction(f"pecorr_{k:02d}") for k in range(len(runs))]
    return (out["preproc_bold"], out["mean_bold"], out["motion_tsv"], out["mats"],
            [[] for _ in runs], out["spm_files"], [m for m, _ in pe], [r for _, r in pe])


@python.define(outputs=["files"])
def NoFiles() -> list[File]:
    return []


# =========================================================================== session


@workflow.define(outputs={
    "plan": dict, "reference": File,
    "premat_base": File, "postmat": File, "warp": File | None, "sdc_warp": File | None,
    "reference_undistorted": File | None, "jacobian": File | None, "field_hz": File | None,
    "ref_to_topup": File | None, "topup_files": list[File],
    "preproc_bold": list[File], "mean_bold": list[File], "motion_tsv": list[File],
    "mats": list[list[File]], "premats": list[list[File]],
    "pecorr_mats": list[File], "pecorr_reports": list[File], "spm_files": list[File],
})
def Preprocess(session_dir: str, subject: str, session: str, settings: dict, fingerprint: str):
    """One BIDS session: plan -> reference -> TOPUP -> per-run motion + one-step resampling
    (FLIRT per volume, optionally the per-run phase-encode correction), or SPM Realign &
    Unwarp of all runs at once (motion_correction: spm_unwarp)."""
    s = _plan.PreprocConfig.from_dict(settings)
    plan = workflow.add(PlanSession(
        session_dir=session_dir, subject=subject, session=session,
        settings={k: getattr(s, k) for k in _plan.PLAN_KEYS} | {"reference_method": s.reference_method},
        fingerprint=fingerprint))
    ref = workflow.add(MotionReference(bold=plan.reference_bold, sbref=plan.sbref,
                                       method=s.reference_method, n_volumes=s.reference_volumes,
                                       cost=s.flirt_cost))
    if s.sdc:
        tin = workflow.add(PrepareTopup(plan=plan.plan, reference=ref.reference,
                                        max_volumes=s.topup_max_volumes))
        tp = workflow.add(Topup(imain=tin.imain, datain=tin.datain, config=s.topup_config,
                                threads=s.topup_threads, field_strength=tin.field_strength))
        link = workflow.add(LinkReference(
            reference=ref.reference, plan=plan.plan, imain=tin.imain, datain=tin.datain,
            same_index=tin.same_index, warps=tp.warps, rbms=tp.rbms, jacobians=tp.jacobians,
            field=tp.field, fieldcoef=tp.fieldcoef, movpar=tp.movpar, corrected=tp.corrected,
            log=tp.log, info=tp.info, cost=s.link_cost,
            jacobian_modulation=s.jacobian_modulation, interp=s.interpolation))
        jacobian = link.jacobian if s.jacobian_modulation else None
    else:
        link = workflow.add(NoSdcLink(reference=ref.reference))
        jacobian = None
    if s.motion_correction == "spm_unwarp":
        spm = workflow.add(SpmUnwarp(
            plan=plan.plan, bold_files=plan.bold_files, reference=ref.reference,
            sdc_warp=link.sdc_warp, matlab=s.matlab, spm_dir=s.spm_dir,
            options=_spm.spm_options(s.spm_options, s.interpolation), jacobian=jacobian))
        per_run = (spm.preproc_bold, spm.mean_bold, spm.motion_tsv, spm.mats, spm.premats,
                   spm.pecorr_mats, spm.pecorr_reports, spm.spm_files)
    else:
        runs = workflow.add(
            ProcessRun(reference=ref.reference, premat_base=link.premat_base,
                       postmat=link.postmat, warp=link.warp, cost=s.flirt_cost,
                       search=s.flirt_search, interp=s.interpolation, keep_warps=s.keep_warps,
                       jacobian=jacobian, pe_correction=s.pe_correction,
                       pe_volumes=s.pe_correction_volumes)
            .split(("bold", "pe_dir"), bold=plan.bold_files, pe_dir=plan.pe_dirs)
        )
        no_spm = workflow.add(NoFiles())
        per_run = (runs.preproc_bold, runs.mean_bold, runs.motion_tsv, runs.mats, runs.premats,
                   runs.pecorr_mat, runs.pecorr_report, no_spm.files)
    return (plan.plan, ref.reference, link.premat_base, link.postmat, link.warp, link.sdc_warp,
            link.reference_undistorted, link.jacobian, link.field_hz, link.ref_to_topup,
            link.topup_files, *per_run)


def session_fingerprint(session_dir: str | os.PathLike) -> str:
    """Names, sizes and modification times of every file in a BIDS session folder."""
    root = Path(session_dir)
    items = []
    for p in sorted(root.rglob("*")):
        if p.is_file():
            st = p.stat()
            items.append(f"{p.relative_to(root).as_posix()}:{st.st_size}:{st.st_mtime_ns}")
    return "\n".join(items)
