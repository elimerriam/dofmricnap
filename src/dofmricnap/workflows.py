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
def PrepareTopup(plan: dict, reference: File, max_volumes: int,
                 subset: str = "first") -> tuple[File, File, int, float | None]:
    r = _steps.prepare_topup(plan, reference, max_volumes, subset)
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
def MotionTable(mats: list[File], reference: File, link: File | None = None) -> File:
    return _steps.motion_tsv(mats, reference, "motion.tsv", link=link)


@workflow.define(outputs={"preproc_bold": File, "mean_bold": File, "motion_tsv": File,
                          "mats": list[File], "premats": list[File],
                          "pecorr_mat": File, "pecorr_report": File})
def ProcessRun(bold: File, reference: File, premat_base: File, postmat: File,
               warp: File | None, cost: str, search: bool, interp: str, keep_warps: bool,
               jacobian: File | None = None, pe_dir: str | None = None,
               pe_correction: bool = False, pe_volumes: int = 21,
               target: File | None = None, link: File | None = None):
    """Split, FLIRT every volume to the reference, (fit the run's phase-encode correction,)
    resample every volume once, merge. ``pe_correction`` is a value here (constructor time).

    With field groups (sdc_fields nearest), ``target`` is the reference of the run's group --
    what its volumes are registered to and its phase-encode correction fitted against -- while
    the output stays on ``reference``'s grid (the session's), and ``link`` (the group -> the
    session reference) joins the motion table. Without them (None) nothing changes."""
    tgt = reference if target is None else target
    split = workflow.add(SplitRun(bold=bold))
    reg = workflow.add(
        FlirtVolume(reference=tgt, cost=cost, search=search)
        .split(volume=split.volumes)
        .combine("volume")
    )
    if pe_correction:
        pe = workflow.add(PeCorrection(volumes=split.volumes, mats=reg.mat, reference=tgt,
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
    motion = workflow.add(MotionTable(mats=reg.mat, reference=reference, link=link))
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


# =========================================================================== field groups


@python.define(outputs=["groups", "ref_bolds", "session_index"])
def FieldGroupInputs(plan: dict) -> tuple[list[dict], list[File], int]:
    """The plan's field groups (sdc_fields nearest), each group's reference run, and which
    group is the session's (the reference run's)."""
    groups = plan.get("field_groups")
    if not groups:
        raise ValueError("the plan has no field groups (sdc_fields: nearest)")
    return ([dict(g) for g in groups], [g["reference"]["path"] for g in groups],
            next(i for i, g in enumerate(groups) if g["session"]))


@workflow.define(outputs={"reference": File, "premat_base": File, "postmat": File, "warp": File,
                          "sdc_warp": File, "reference_undistorted": File, "jacobian": File,
                          "field_hz": File, "ref_to_topup": File | None,
                          "topup_files": list[File], "topup_jacobians": list[File],
                          "same_index": int})
def GroupField(group: dict, ref_bold: File, method: str, n_volumes: int, cost: str,
               max_volumes: int, topup_config: str, topup_threads: int, link_cost: str,
               jacobian_modulation: bool, interp: str):
    """One field group's motion reference, TOPUP and link, made as Preprocess makes the
    session's: the reference from the group's reference run, TOPUP with the group's field-map
    scan(s). For the session's group these are the single-field pipeline's own steps. (Its
    outputs must not hold one file twice: Pydra would rename the copy 'x.nii (1).gz'.)"""
    ref = workflow.add(MotionReference(bold=ref_bold, sbref=None, method=method,
                                       n_volumes=n_volumes, cost=cost))
    tin = workflow.add(PrepareTopup(plan=group, reference=ref.reference, max_volumes=max_volumes))
    tp = workflow.add(Topup(imain=tin.imain, datain=tin.datain, config=topup_config,
                            threads=topup_threads, field_strength=tin.field_strength))
    link = workflow.add(LinkReference(
        reference=ref.reference, plan=group, imain=tin.imain, datain=tin.datain,
        same_index=tin.same_index, warps=tp.warps, rbms=tp.rbms, jacobians=tp.jacobians,
        field=tp.field, fieldcoef=tp.fieldcoef, movpar=tp.movpar, corrected=tp.corrected,
        log=tp.log, info=tp.info, cost=link_cost, jacobian_modulation=jacobian_modulation,
        interp=interp))
    return (ref.reference, link.premat_base, link.postmat, link.warp, link.sdc_warp,
            link.reference_undistorted, link.jacobian, link.field_hz, link.ref_to_topup,
            link.topup_files, tp.jacobians, tin.same_index)


@python.define(outputs=["postmats", "jacobians", "fields", "links", "in_session", "summary"])
def GroupLinks(groups: list[dict], references: list[File], premat_bases: list[File],
               postmats: list[File], warps: list[File], undistorted: list[File],
               link_jacobians: list[File], link_fields: list[File],
               topup_jacobians: list[list[File]], topup_files: list[list[File]],
               same_indices: list[int], cost: str = "normcorr", jacobian_modulation: bool = False,
               interp: str = "bspline5") -> tuple[list[File], list[File], list[File], list[File],
                                                  list[File], File]:
    """Each group's rigid link to the session reference, its postmat Q_g and its maps on the
    session grid (steps.group_links)."""
    fields = [_steps.topup_field_of(tf) for tf in topup_files]
    r = _steps.group_links(groups, references, premat_bases, postmats, warps, undistorted,
                           link_jacobians, link_fields, topup_jacobians, fields,
                           same_indices, cost, jacobian_modulation, interp)
    return (r["postmats"], r["jacobians"], r["fields"], r["links"], r["in_session"],
            r["summary_file"])


@python.define(outputs=["files"])
def StageGroupFiles(files: list[File | None], groups: list[dict], role: str) -> list[File | None]:
    """One file per group under a unique name, fmapid-<label>_<role> (steps.stage_files)."""
    return _steps.stage_files(files, [_steps.group_file_name(g["label"], role, f or "x")
                                      for g, f in zip(groups, files)])


@python.define(outputs=["files"])
def StageGroupFileLists(files: list[list[File]], groups: list[dict]) -> list[list[File]]:
    """Each group's list of files under unique names, fmapid-<label>_<name>."""
    out = []
    for g, fs in zip(groups, files):
        out.append(_steps.stage_files(fs, [f"fmapid-{g['label']}_{Path(os.fspath(f)).name}"
                                           for f in fs]))
    return out


@python.define(outputs=["reference", "premat_base", "postmat", "warp", "sdc_warp",
                        "reference_undistorted", "jacobian", "field_hz", "ref_to_topup",
                        "topup_files"])
def SessionGroupFiles(index: int, references: list[File], premat_bases: list[File],
                      postmats: list[File], warps: list[File], sdc_warps: list[File],
                      undistorted: list[File], jacobians: list[File], fields: list[File],
                      ref_to_topups: list[File | None], topup_files: list[list[File]]) -> tuple[
                          File, File, File, File, File, File, File, File, File | None, list[File]]:
    """The session's field group's files: the session-level outputs, as with one field."""
    i = int(index)
    return (references[i], premat_bases[i], postmats[i], warps[i], sdc_warps[i], undistorted[i],
            jacobians[i], fields[i], ref_to_topups[i], topup_files[i])


@python.define(outputs=["targets", "premat_bases", "postmats", "warps", "jacobians", "links"])
def RunGroupInputs(plan: dict, references: list[File], premat_bases: list[File],
                   postmats: list[File], warps: list[File], jacobians: list[File],
                   links: list[File]) -> tuple[list[File], list[File], list[File], list[File],
                                               list[File], list[File]]:
    """Every run's group files, in the plan's run order (for the split over runs)."""
    idx = [int(r["field_group"]) for r in plan["runs"]]

    def pick(xs):
        return [xs[i] for i in idx]

    return (pick(references), pick(premat_bases), pick(postmats), pick(warps), pick(jacobians),
            pick(links))


def _plan_settings(s) -> dict:
    return {k: getattr(s, k) for k in _plan.PLAN_KEYS} | {"reference_method": s.reference_method}


def _field_groups_nodes(s, plan):
    """The nodes common to PreprocessFieldGroups and FieldMaps: the groups, each group's
    reference + TOPUP + link (split over groups), the links to the session reference, and the
    session group's files."""
    gi = workflow.add(FieldGroupInputs(plan=plan.plan))
    gf = workflow.add(
        GroupField(method=s.reference_method, n_volumes=s.reference_volumes, cost=s.flirt_cost,
                   max_volumes=s.topup_max_volumes, topup_config=s.topup_config,
                   topup_threads=s.topup_threads, link_cost=s.link_cost,
                   jacobian_modulation=s.jacobian_modulation, interp=s.interpolation)
        .split(("group", "ref_bold"), group=gi.groups, ref_bold=gi.ref_bolds)
        .combine("group")
    )
    gl = workflow.add(GroupLinks(
        groups=gi.groups, references=gf.reference, premat_bases=gf.premat_base,
        postmats=gf.postmat, warps=gf.warp, undistorted=gf.reference_undistorted,
        link_jacobians=gf.jacobian, link_fields=gf.field_hz, topup_jacobians=gf.topup_jacobians,
        topup_files=gf.topup_files, same_indices=gf.same_index, cost=s.group_link_cost,
        jacobian_modulation=s.jacobian_modulation, interp=s.interpolation))
    sess = workflow.add(SessionGroupFiles(
        index=gi.session_index, references=gf.reference, premat_bases=gf.premat_base,
        postmats=gf.postmat, warps=gf.warp, sdc_warps=gf.sdc_warp,
        undistorted=gf.reference_undistorted, jacobians=gf.jacobian, fields=gf.field_hz,
        ref_to_topups=gf.ref_to_topup, topup_files=gf.topup_files))
    return gi, gf, gl, sess


def _check_field_groups_settings(s) -> None:
    if not (s.sdc and s.sdc_fields == "nearest" and s.motion_correction == "flirt"):
        raise ValueError("field groups need sdc, sdc_fields: nearest and motion_correction: flirt")


@workflow.define(outputs={
    "plan": dict, "reference": File,
    "premat_base": File, "postmat": File, "warp": File | None, "sdc_warp": File | None,
    "reference_undistorted": File | None, "jacobian": File | None, "field_hz": File | None,
    "ref_to_topup": File | None, "topup_files": list[File],
    "preproc_bold": list[File], "mean_bold": list[File], "motion_tsv": list[File],
    "mats": list[list[File]], "premats": list[list[File]],
    "pecorr_mats": list[File], "pecorr_reports": list[File], "spm_files": list[File],
    "group_references": list[File], "group_premats": list[File], "group_postmats": list[File],
    "group_warps": list[File], "group_links": list[File], "group_jacobians": list[File],
    "group_fields": list[File], "group_in_session": list[File],
    "group_ref_to_topup": list[File | None], "group_topup_files": list[list[File]],
    "group_summary": File,
})
def PreprocessFieldGroups(session_dir: str, subject: str, session: str, settings: dict,
                          fingerprint: str):
    """Preprocess with sdc_fields nearest: one TOPUP field per field group (one per field-map
    scan). Every run is registered to its group's reference, corrected with its group's field,
    and moved by the group's rigid link into the session reference's head position: still one
    combined warp and one interpolation per volume (notes/design.md section 10). The outputs
    are Preprocess's (the session-level ones from the reference run's group) plus each group's
    files. With one group the numbers are the single-field pipeline's."""
    s = _plan.PreprocConfig.from_dict(settings)
    _check_field_groups_settings(s)
    plan = workflow.add(PlanSession(session_dir=session_dir, subject=subject, session=session,
                                    settings=_plan_settings(s), fingerprint=fingerprint))
    gi, gf, gl, sess = _field_groups_nodes(s, plan)
    ri = workflow.add(RunGroupInputs(plan=plan.plan, references=gf.reference,
                                     premat_bases=gf.premat_base, postmats=gl.postmats,
                                     warps=gf.warp, jacobians=gl.jacobians, links=gl.links))
    process = ProcessRun(reference=sess.reference, cost=s.flirt_cost, search=s.flirt_search,
                         interp=s.interpolation, keep_warps=s.keep_warps,
                         pe_correction=s.pe_correction, pe_volumes=s.pe_correction_volumes)
    split = dict(bold=plan.bold_files, pe_dir=plan.pe_dirs, target=ri.targets,
                 premat_base=ri.premat_bases, postmat=ri.postmats, warp=ri.warps, link=ri.links)
    if s.jacobian_modulation:
        split["jacobian"] = ri.jacobians
    runs = workflow.add(process.split(tuple(split), **split))
    no_spm = workflow.add(NoFiles())

    def stage(files, role):
        return workflow.add(StageGroupFiles(files=files, groups=gi.groups, role=role),
                            name=f"stage_{role}").files

    topup_lists = workflow.add(StageGroupFileLists(files=gf.topup_files, groups=gi.groups))
    return (plan.plan, sess.reference, sess.premat_base, sess.postmat, sess.warp, sess.sdc_warp,
            sess.reference_undistorted, sess.jacobian, sess.field_hz, sess.ref_to_topup,
            sess.topup_files, runs.preproc_bold, runs.mean_bold, runs.motion_tsv, runs.mats,
            runs.premats, runs.pecorr_mat, runs.pecorr_report, no_spm.files,
            stage(gf.reference, "reference"), stage(gf.premat_base, "premat"),
            stage(gl.postmats, "postmat"), stage(gf.warp, "topupk_warp"), stage(gl.links, "link"),
            stage(gl.jacobians, "sdc_jacobian"), stage(gl.fields, "fieldmap"),
            stage(gl.in_session, "undistorted"), stage(gf.ref_to_topup, "reftotopup"),
            topup_lists.files, gl.summary)


# --------------------------------------------------------------------------- dofmricnap fields


@python.define(outputs=["mean_a", "mean_b"])
def HalfMeans(images: list[File]) -> tuple[File, File]:
    return _steps.half_means(images)


@python.define(outputs=["out"])
def ResampleOnto(image: File, reference: File, matrix: File,
                 out_file: str = "resampled.nii.gz") -> File:
    return _steps.resample_onto(image, reference, matrix, out_file)


@python.define(outputs=["half_a", "half_b"])
def NoHalves() -> tuple[File | None, File | None]:
    return None, None


@python.define(outputs=["out"])
def ExtractVolume(image: File, index: int) -> File:
    return _steps.extract_volumes(image, index, 1, f"volume_{int(index):04d}.nii.gz")


@python.define(outputs=["out"])
def ComposeMats(first: File, then: File) -> File:
    """The FLIRT matrix of ``first`` followed by ``then``."""
    return _steps.compose_mats(first, then, "composed.mat")


@workflow.define(outputs={"half_a": File | None, "half_b": File | None})
def HalfFields(group: dict, ref_bold: File, postmat: File, session_reference: File, method: str,
               n_volumes: int, cost: str, max_volumes: int, topup_config: str,
               topup_threads: int):
    """Two independent estimates of one group's field (its split-half noise): TOPUP on the
    even and on the odd field-map volumes, each moved onto the session grid like the full field.
    Reverse scheme: each half is paired with the even or odd half of the reference's aligned
    volumes (all in the reference's position, so both halves are in the full field's frame).
    Pair scheme: TOPUP's frame is its first same-polarity volume -- 0 for the even half, 1 for
    the odd one -- so the odd half is first moved into volume 0's frame (FLIRT of volume 1 to
    volume 0: the same scan, the same distortion). ``group`` is a value here (constructor time)."""
    if _steps.split_half_reason(group, method, n_volumes):
        none = workflow.add(NoHalves())
        return none.half_a, none.half_b
    if group["scheme"] == "reverse":
        vols = workflow.add(ReferenceVolumes(bold=ref_bold, method=method, n_volumes=n_volumes))
        reg = workflow.add(                   # the motion reference's own FLIRTs (cached)
            FlirtResample(reference=vols.target, cost=cost)
            .split(volume=vols.volumes)
            .combine("volume")
        )
        halves = workflow.add(HalfMeans(images=reg.resampled))
        refs, mats = (halves.mean_a, halves.mean_b), (postmat, postmat)
    else:
        same = group["topup"]["same"]["path"]
        v0 = workflow.add(ExtractVolume(image=same, index=0), name="same_volume_0")
        v1 = workflow.add(ExtractVolume(image=same, index=1), name="same_volume_1")
        odd_to_even = workflow.add(FlirtVolume(volume=v1.out, reference=v0.out, cost="normcorr"),
                                   name="odd_to_even")
        odd = workflow.add(ComposeMats(first=odd_to_even.mat, then=postmat))
        refs, mats = (ref_bold, ref_bold), (postmat, odd.out)    # the pair ignores the reference
    fields = []
    for subset, href, mat in zip(("even", "odd"), refs, mats):
        tin = workflow.add(PrepareTopup(plan=group, reference=href, max_volumes=max_volumes,
                                        subset=subset), name=f"prepare_topup_{subset}")
        tp = workflow.add(Topup(imain=tin.imain, datain=tin.datain, config=topup_config,
                                threads=topup_threads, field_strength=tin.field_strength),
                          name=f"topup_{subset}")
        fields.append(workflow.add(ResampleOnto(image=tp.field, reference=session_reference,
                                                matrix=mat, out_file=f"field_{subset}.nii.gz"),
                                   name=f"field_{subset}"))
    return fields[0].out, fields[1].out


@python.define(outputs=["half_a", "half_b"])
def NoHalfLists(groups: list[dict]) -> tuple[list[File | None], list[File | None]]:
    return [None] * len(groups), [None] * len(groups)


@workflow.define(outputs={"plan": dict, "session_undistorted": File, "in_session": list[File],
                          "fields": list[File], "links": list[File], "summary": File,
                          "half_a": list[File | None], "half_b": list[File | None]})
def FieldMaps(session_dir: str, subject: str, session: str, settings: dict, fingerprint: str,
              split_half: bool = True):
    """The maps of the field comparison (dofmricnap fields; analysed by fieldcheck.py outside
    Pydra): every field group's TOPUP field moved into the session reference's head position
    and onto its grid (the same steps, so the same cache entries, as PreprocessFieldGroups),
    and, with ``split_half``, two independent half-data estimates of each. The per-group files
    are returned under unique names (StageGroupFiles)."""
    s = _plan.PreprocConfig.from_dict(settings)
    _check_field_groups_settings(s)
    plan = workflow.add(PlanSession(session_dir=session_dir, subject=subject, session=session,
                                    settings=_plan_settings(s), fingerprint=fingerprint))
    gi, gf, gl, sess = _field_groups_nodes(s, plan)
    if split_half:
        hf = workflow.add(
            HalfFields(session_reference=sess.reference, method=s.reference_method,
                       n_volumes=s.reference_volumes, cost=s.flirt_cost,
                       max_volumes=s.topup_max_volumes, topup_config=s.topup_config,
                       topup_threads=s.topup_threads)
            .split(("group", "ref_bold", "postmat"), group=gi.groups, ref_bold=gi.ref_bolds,
                   postmat=gl.postmats)
            .combine("group")
        )
    else:
        hf = workflow.add(NoHalfLists(groups=gi.groups))

    def stage(files, role):
        return workflow.add(StageGroupFiles(files=files, groups=gi.groups, role=role),
                            name=f"stage_{role}").files

    return (plan.plan, sess.reference_undistorted, stage(gl.in_session, "undistorted"),
            stage(gl.fields, "fieldmap"), stage(gl.links, "link"), gl.summary,
            stage(hf.half_a, "fieldmap_even"), stage(hf.half_b, "fieldmap_odd"))


def session_fingerprint(session_dir: str | os.PathLike) -> str:
    """Names, sizes and modification times of every file in a BIDS session folder."""
    root = Path(session_dir)
    items = []
    for p in sorted(root.rglob("*")):
        if p.is_file():
            st = p.stat()
            items.append(f"{p.relative_to(root).as_posix()}:{st.st_size}:{st.st_mtime_ns}")
    return "\n".join(items)
