"""Command line: dofmricnap run | ingest | preprocess | fields | mrtools | doctor."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from . import __version__

DESCRIPTION = """\
XNAT archive -> dcm2niix -> BIDS -> TOPUP + FLIRT -> one resampling per volume (Pydra 1.0).

  dofmricnap run ARCHIVE --subject S --session SS --bids-dir DIR
  dofmricnap ingest ARCHIVE --subject S --session SS --bids-dir DIR [--dry-run]
  dofmricnap preprocess --bids-dir DIR --subject S --session SS [--sdc-fields nearest]
  dofmricnap fields --bids-dir DIR --subject S --session SS --out REPORT_DIR
  dofmricnap mrtools --bids-dir DIR --subject S --session SS --out SESSION_DIR
  dofmricnap doctor
"""

# modules that run outside Pydra: they never change a cached result, so they stay out of the
# cache key (a change to them must not make the next 'preprocess' recompute everything)
OUTSIDE_PYDRA = ("cli.py", "derivatives.py", "mrtools.py", "matfile.py", "fieldcheck.py")


def _label(text: str, prefix: str) -> str:
    text = re.sub(f"^{prefix}-", "", text.strip())
    if not re.fullmatch(r"[A-Za-z0-9]+", text):
        raise SystemExit(f"error: the {prefix} label {text!r} must be letters and digits only")
    return text


def load_config(path: str | None) -> dict:
    if not path:
        return {}
    import yaml

    with open(path) as f:
        data = yaml.safe_load(f) or {}
    if unknown := set(data) - {"ingest", "preprocess"}:
        raise SystemExit(f"error: unknown sections in {path}: {sorted(unknown)} "
                         "(expected 'ingest' and 'preprocess')")
    return data


def code_key() -> str:
    """Short hash of this package's code and the external tools' versions.

    Pydra's cache key covers a task function's own source only, not the functions it calls,
    so results computed by older code would be reused after a fix. Keying the cache folder
    by this hash makes any change of the code, FSL, Pydra or dcm2niix start a fresh cache.
    """
    h = hashlib.sha256()
    pkg = Path(__file__).resolve().parent
    for p in sorted(pkg.glob("*.py")):
        if p.name in OUTSIDE_PYDRA:
            continue
        h.update(p.name.encode() + b"\0" + p.read_bytes())
    for p in sorted((pkg / "matlab").glob("*.m")):         # what SPM runs (spm_unwarp)
        h.update(p.name.encode() + b"\0" + p.read_bytes())
    fsldir = os.environ.get("FSLDIR", "")
    ver = Path(fsldir) / "etc" / "fslversion"
    h.update(ver.read_bytes() if fsldir and ver.exists() else fsldir.encode())
    from importlib import metadata

    try:
        h.update(metadata.version("pydra").encode())   # pydra 1.0 has no pydra.__version__
    except metadata.PackageNotFoundError:
        pass
    try:
        from .fslrun import find_tool

        st = Path(find_tool("dcm2niix")).stat()
        h.update(f"{st.st_size}:{st.st_mtime_ns}".encode())
    except FileNotFoundError:
        pass
    return h.hexdigest()[:12]


def _submit(task, args, label: str):
    """Run a Pydra task in the work folder's cache; return its outputs."""
    cache = Path(args.work_dir).expanduser().resolve() / f"pydra-cache-{code_key()}"
    cache.mkdir(parents=True, exist_ok=True)
    os.environ["FSLOUTPUTTYPE"] = "NIFTI_GZ"
    kwargs = {"cache_root": cache, "worker": args.worker, "clean_stale_locks": True}
    if args.worker == "cf":
        kwargs["n_procs"] = args.n_procs
    print(f"[dofmricnap] {label}: running in {cache} ({args.worker} worker"
          + (f", {args.n_procs} processes" if args.worker == "cf" else "") + ")", flush=True)
    try:
        return task(**kwargs)
    except Exception as e:  # noqa: BLE001 - report every failure the same way
        if args.verbose:
            raise
        print(f"\n[dofmricnap] {label} FAILED: {type(e).__name__}: {e}\n"
              "(add -v for the full traceback)", file=sys.stderr)
        raise SystemExit(1) from None


def _print_table(tsv: Path) -> None:
    rows = [ln.split("\t") for ln in tsv.read_text().splitlines()]
    if not rows:
        return
    head = rows[0]
    limits = {"series_number": 6, "series_description": 40, "shape": 16, "role": 7,
              "noise_volumes": 5, "bids_name": 64, "reason": 70}
    keep = [head.index(c) for c in limits if c in head]
    widths = [min(limits[head[i]], max(len(r[i]) for r in rows)) for i in keep]
    for r in rows:
        print("  ".join(r[i][:w].ljust(w) for i, w in zip(keep, widths)))
    if any("_task-task_" in r[head.index("bids_name")] for r in rows[1:] if "bids_name" in head):
        print("\n[dofmricnap] no task name could be read from the series descriptions: give one "
              "with --task LABEL (or 'tasks:' rules in a --config file)")


def cmd_ingest(args, config: dict, overwrite: bool | None = None) -> Path | None:
    subject, session = _label(args.subject, "sub"), _label(args.session, "ses")
    archive = Path(args.archive).expanduser().resolve()
    overwrite = args.overwrite if overwrite is None else overwrite
    target = Path(args.bids_dir).expanduser().resolve() / f"sub-{subject}" / f"ses-{session}"
    if target.exists() and not overwrite and not getattr(args, "dry_run", False):
        raise SystemExit(f"error: {target} exists; add --overwrite to rebuild it from the archive "
                         "(this deletes files you added to it)")
    if getattr(args, "task", None) and not re.fullmatch(r"[A-Za-z0-9]+", args.task):
        raise SystemExit(f"error: --task {args.task!r} must be letters and digits only")
    from .bids import publish_bids
    from .workflows import Ingest

    ingest_cfg = dict(config.get("ingest", {}))
    if getattr(args, "task", None):
        ingest_cfg["default_task"] = args.task
    wf = Ingest(archive=archive, subject=subject, session=session, config=ingest_cfg)
    out = _submit(wf, args, "ingest")
    table = Path(out.bids_root) / f"sub-{subject}" / f"ses-{session}" / \
        f"sub-{subject}_ses-{session}_conversion.tsv"
    print(f"\n[dofmricnap] conversion decisions ({table.name}):")
    _print_table(table)
    if getattr(args, "dry_run", False):
        print(f"\n[dofmricnap] dry run: nothing written to {args.bids_dir}; the BIDS session is "
              f"in {out.bids_root}")
        return None
    bids_dir = Path(args.bids_dir).expanduser().resolve()
    dst = publish_bids(out.bids_root, bids_dir, subject, session, overwrite=overwrite)
    print(f"\n[dofmricnap] BIDS session written: {dst}")
    return dst


def cmd_run(args, config: dict) -> None:
    """Ingest (unless the BIDS session exists), then preprocess."""
    subject, session = _label(args.subject, "sub"), _label(args.session, "ses")
    ses = Path(args.bids_dir).expanduser().resolve() / f"sub-{subject}" / f"ses-{session}"
    if ses.exists() and not args.overwrite_bids:
        print(f"[dofmricnap] {ses} exists: preprocessing it as it is (the archive is not "
              "converted again; --overwrite-bids rebuilds the session from the archive, which "
              "deletes files you added to it, e.g. events.tsv)")
    else:
        cmd_ingest(args, config, overwrite=args.overwrite_bids)
    cmd_preprocess(args, config)


def preprocess_settings(args, config: dict) -> dict:
    """The preprocessing settings: the config's 'preprocess' section, then the command-line
    flags (only those given), resolved and checked by PreprocConfig (ValueError if invalid)."""
    from .plan import PreprocConfig

    settings = dict(config.get("preprocess", {}))
    if getattr(args, "no_sdc", False):
        settings["sdc"] = False
    if getattr(args, "pe_correction", None) is not None:      # --pe-correction / --no-pe-correction
        settings["pe_correction"] = args.pe_correction
    if getattr(args, "motion_correction", None):
        settings["motion_correction"] = args.motion_correction
    if getattr(args, "sdc_fields", None):
        settings["sdc_fields"] = args.sdc_fields
    return PreprocConfig.from_dict(settings).as_dict()


def cmd_preprocess(args, config: dict) -> Path:
    from .derivatives import publish_derivatives
    from .workflows import Preprocess, PreprocessFieldGroups, session_fingerprint

    subject, session = _label(args.subject, "sub"), _label(args.session, "ses")
    bids_dir = Path(args.bids_dir).expanduser().resolve()
    ses_dir = bids_dir / f"sub-{subject}" / f"ses-{session}"
    if not ses_dir.is_dir():
        raise SystemExit(f"error: {ses_dir} does not exist")
    deriv = Path(args.deriv_dir).expanduser().resolve() if args.deriv_dir else \
        bids_dir / "derivatives" / "dofmricnap"
    if (deriv / f"sub-{subject}" / f"ses-{session}").exists() and not args.overwrite:
        raise SystemExit(f"error: {deriv / f'sub-{subject}' / f'ses-{session}'} exists; add "
                         "--overwrite to replace it")
    try:
        settings = preprocess_settings(args, config)
    except ValueError as e:
        raise SystemExit(f"error: {e}") from None
    print(f"[dofmricnap] motion correction: {settings['motion_correction']}; per-run phase-encode "
          f"correction: {'on' if settings['pe_correction'] else 'off'}"
          + ("; one TOPUP field per field-map scan (sdc_fields nearest)"
             if settings["sdc_fields"] == "nearest" else ""))
    if settings["motion_correction"] == "spm_unwarp":
        from .spm import SpmError, find_matlab, find_spm, spm_version

        try:   # found now, so that a missing MATLAB/SPM stops the run before anything else
            settings["matlab"] = find_matlab(settings.get("matlab"))
            settings["spm_dir"] = find_spm(settings.get("spm_dir"))
        except SpmError as e:
            raise SystemExit(f"error: {e}") from None
        print(f"[dofmricnap] SPM Realign & Unwarp: MATLAB {settings['matlab']}, "
              f"{spm_version(settings['spm_dir'])[1]} {settings['spm_dir']}")
    workflow_cls = PreprocessFieldGroups if settings["sdc_fields"] == "nearest" else Preprocess
    wf = workflow_cls(session_dir=str(ses_dir), subject=subject, session=session,
                      settings=settings, fingerprint=session_fingerprint(ses_dir))
    out = _submit(wf, args, "preprocess")
    for w in out.plan.get("warnings", []):
        print(f"[dofmricnap] note: {w}")
    dst = publish_derivatives(out, deriv, bids_dir, subject, session, settings,
                              overwrite=args.overwrite)
    print(f"[dofmricnap] TOPUP scheme: {out.plan['scheme']}; reference run: "
          f"{out.plan['reference']['name']}")
    for g in out.plan.get("field_groups") or []:
        print(f"[dofmricnap] field group {g['label']}: {g['topup']['opposite']['name']} -> "
              f"{len(g['runs'])} run(s), reference {g['reference']['name']}"
              + (" (the session's)" if g["session"] else ""))
    print(f"[dofmricnap] derivatives written: {dst}")
    return dst


def cmd_fields(args, config: dict) -> Path:
    """Step 2 of several field-map scans: does each scan measure a different field? TOPUP on
    every scan (one field group each, as with --sdc-fields nearest), the fields moved into the
    session reference's head position, and their local differences compared with TOPUP's own
    noise (fieldcheck.py). Writes a report and maps into --out; changes nothing else."""
    from .fieldcheck import analyse, write_report
    from .plan import PreprocConfig
    from .steps import split_half_reason
    from .workflows import FieldMaps, session_fingerprint

    subject, session = _label(args.subject, "sub"), _label(args.session, "ses")
    ses_dir = Path(args.bids_dir).expanduser().resolve() / f"sub-{subject}" / f"ses-{session}"
    if not ses_dir.is_dir():
        raise SystemExit(f"error: {ses_dir} does not exist")
    out = Path(args.out).expanduser().resolve()
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise SystemExit(f"error: {out} exists and is not an empty folder (--out must be new or empty)")
    roi = Path(args.roi).expanduser().resolve() if args.roi else None
    if roi is not None and not roi.is_file():
        raise SystemExit(f"error: --roi {roi}: not a file")
    settings = dict(config.get("preprocess", {}))
    ignored = sorted(k for k in ("sdc", "fmap", "motion_correction", "sdc_fields", "spm_options")
                     if k in settings)
    settings.update(sdc=True, sdc_fields="nearest", motion_correction="flirt", fmap=None)
    settings.pop("spm_options", None)
    try:
        settings = PreprocConfig.from_dict(settings).as_dict()
    except ValueError as e:
        raise SystemExit(f"error: {e}") from None
    if ignored:
        print(f"[dofmricnap] note: 'fields' ignores these settings of the config: {', '.join(ignored)}")
    wf = FieldMaps(session_dir=str(ses_dir), subject=subject, session=session, settings=settings,
                   fingerprint=session_fingerprint(ses_dir), split_half=not args.no_split_half)
    res = _submit(wf, args, "fields")
    plan = res.plan
    why = [None if a is not None else ("--no-split-half" if args.no_split_half else
                                       split_half_reason(g, settings["reference_method"],
                                                         settings["reference_volumes"]))
           for g, a in zip(plan["field_groups"], res.half_a)]
    out.mkdir(parents=True, exist_ok=True)
    summary = json.loads(Path(os.fspath(res.summary)).read_text())
    rep = analyse(plan, list(res.fields), list(res.half_a), list(res.half_b),
                  res.session_undistorted, summary, out, roi=roi, why_no_halves=why)
    for g, f in zip(plan["field_groups"], res.in_session):
        shutil.copy2(os.fspath(f), out / "maps" / f"boldref_undistorted_{g['label']}.nii.gz")
    _, text = write_report(rep, out)
    print("\n" + Path(text).read_text())
    print(f"[dofmricnap] report and maps written: {out}")
    return out


def cmd_mrtools(args) -> Path:
    """An mrTools session folder from the BIDS session and its dofmricnap derivatives."""
    from .mrtools import ExportError, export_session

    subject, session = _label(args.subject, "sub"), _label(args.session, "ses")
    print(f"[dofmricnap] writing the mrTools session {Path(args.out).expanduser()}:")
    try:
        r = export_session(args.bids_dir, subject, session, args.out, deriv_dir=args.deriv_dir,
                           names=args.names, etc_files=args.etc or [])
    except ExportError as e:
        raise SystemExit(f"error: {e}") from None
    except Exception as e:  # noqa: BLE001 - report every failure the same way
        if args.verbose:
            raise
        print(f"\n[dofmricnap] mrtools FAILED: {type(e).__name__}: {e}\n"
              "(add -v for the full traceback; nothing was left half-written)", file=sys.stderr)
        raise SystemExit(1) from None
    print(f"[dofmricnap] mrTools session written: {r['out']}\n"
          f"[dofmricnap] {len(r['scans'])} scans in Raw/TSeries; the motion reference is scan "
          f"{r['base_scan']} (params.baseScan). Next, in MATLAB: cd to that folder and run "
          "mrInit (it lists the scans in this order and offers the stimfiles in Etc/).")
    return r["out"]


def cmd_doctor(args) -> int:
    from importlib import metadata

    from .fslrun import FSL_TOOLS, find_tool

    ok = True
    report: list[str] = []

    def say(text: str) -> None:
        print(text)
        report.append(text)

    def line(name, good, detail):
        nonlocal ok
        ok &= bool(good)
        say(f"  [{'ok' if good else '!!'}] {name:<14} {detail}")

    def dist_version(dist: str) -> str | None:
        try:
            return metadata.version(dist)
        except metadata.PackageNotFoundError:
            return None

    say(f"dofmricnap {__version__}, Python {sys.version.split()[0]} ({sys.executable})")
    line("python", sys.version_info >= (3, 11), "needs 3.11 or newer")
    # Pydra 1.0 is a namespace package without pydra.__version__: ask the installed metadata
    v = dist_version("pydra")
    line("pydra", bool(v) and v.startswith("1.0"),
         f"{v or 'not installed'}" + ("" if v == "1.0a13" else " (this package is written for 1.0a13)"))
    for mod, dist in (("nibabel", "nibabel"), ("numpy", "numpy"), ("yaml", "PyYAML"),
                      ("fileformats", "fileformats")):
        try:
            __import__(mod)
            line(mod, True, dist_version(dist) or "")
        except ImportError as e:
            line(mod, False, str(e))
    fsldir = os.environ.get("FSLDIR")
    line("FSLDIR", bool(fsldir) and Path(fsldir).is_dir(), fsldir or "not set (FSL is not set "
         "up in this shell: in tcsh, setenv FSLDIR to the FSL folder, then source "
         "$FSLDIR/etc/fslconf/fsl.csh)")
    for tool in FSL_TOOLS + ["dcm2niix"]:
        try:
            line(tool, True, find_tool(tool))
        except FileNotFoundError as e:
            line(tool, False, str(e))
    fsl_version = None
    if fsldir:
        ver = Path(fsldir) / "etc" / "fslversion"
        fsl_version = ver.read_text().strip() if ver.exists() else None
        say(f"  [--] {'FSL version':<14} {fsl_version or 'unknown'}")
        cnf = sorted((Path(fsldir) / "etc" / "flirtsch").glob("b02b0*.cnf"))
        line("topup configs", bool(cnf), ", ".join(p.name for p in cnf)
             or "no b02b0*.cnf in $FSLDIR/etc/flirtsch")
        for p in cnf:   # into the saved report only: their settings, for reference
            report.append(f"--- {p.name}:\n{p.read_text().strip()}")
    # --dfout/--rbmout/--jacout exist since FSL 5.0.6 but topup --help does not list them
    nums = [int(x) for x in re.findall(r"\d+", fsl_version or "")[:3]]
    if len(nums) == 3:
        line("topup options", tuple(nums) >= (5, 0, 6),
             "--dfout --rbmout --jacout (FSL >= 5.0.6; not listed by topup --help)")
    else:
        say(f"  [--] {'topup options':<14} FSL version unknown: --dfout/--rbmout/--jacout "
            "(FSL >= 5.0.6) are checked when topup runs")
    try:
        from .steps import topup_supports_nthr

        say(f"  [--] {'topup threads':<14} "
            + ("--nthr available: TOPUP will use up to 8 threads" if topup_supports_nthr()
               else "no --nthr: TOPUP runs single-threaded"))
    except FileNotFoundError:
        pass
    try:
        v = subprocess.run([find_tool("dcm2niix"), "--version"], capture_output=True, text=True)
        out = (v.stdout + v.stderr).strip().splitlines()
        say(f"  [--] {'dcm2niix ver':<14} {out[-1] if out else '?'}")
    except (FileNotFoundError, OSError):
        pass
    from .spm import SpmError, find_matlab, find_spm, spm_version

    for name, finder in (("MATLAB", find_matlab), ("SPM", find_spm)):
        try:     # optional: only motion_correction: spm_unwarp needs them
            found = finder()
            version = f"{spm_version(found)[1]} " if name == "SPM" else ""
            say(f"  [--] {name:<14} {version}{found} (for motion_correction: spm_unwarp)")
        except SpmError:
            say(f"  [--] {name:<14} not found (needed only for motion_correction: spm_unwarp)")
    say("all required tools found" if ok else "some checks failed (see '!!' above)")
    # in a source checkout (editable install), keep the report where it can be read later
    repo = Path(__file__).resolve().parents[2]
    target = os.environ.get("DOFMRICNAP_DOCTOR_REPORT")
    if target or ((repo / "pyproject.toml").exists() and (repo / "src" / "dofmricnap").is_dir()):
        out_file = Path(target) if target else repo / "validation" / "out" / "doctor.txt"
        out_file.parent.mkdir(parents=True, exist_ok=True)
        env = {k: os.environ.get(k, "") for k in ("FSLDIR", "FSLOUTPUTTYPE", "PATH", "SHELL")}
        out_file.write_text("\n".join(report) + "\n\nenvironment:\n"
                            + "\n".join(f"  {k}={v}" for k, v in env.items()) + "\n")
        print(f"(report saved to {out_file})")
    return 0 if ok else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="dofmricnap", description=DESCRIPTION,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--version", action="version", version=f"dofmricnap {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    def common(sp, bids=True):
        sp.add_argument("--config", help="YAML file with 'ingest' and/or 'preprocess' settings")
        sp.add_argument("--work-dir", help="Pydra cache and scratch (default: next to the BIDS "
                                           "folder, <bids-dir>_work); can be deleted afterwards")
        sp.add_argument("--worker", choices=["cf", "debug"], default="cf",
                        help="cf: parallel processes (default); debug: one task at a time")
        sp.add_argument("--n-procs", type=int, default=max(1, (os.cpu_count() or 2) - 2),
                        help="parallel processes for the cf worker (default: CPUs - 2)")
        sp.add_argument("-v", "--verbose", action="store_true",
                        help="Pydra's own log messages and full tracebacks")
        if bids:
            sp.add_argument("--bids-dir", required=True, help="BIDS dataset root (created if needed)")
            sp.add_argument("--subject", required=True, help="BIDS subject label, e.g. 01")
            sp.add_argument("--session", required=True, help="BIDS session label, e.g. 01")

    def motion_options(sp):
        sp.add_argument("--pe-correction", action=argparse.BooleanOptionalAction, default=None,
                        help="each run's phase-encode stretch/shears relative to the reference, "
                             "in every volume's single transformation (setting pe_correction). On "
                             "by default with --motion-correction flirt and a BOLD reference; "
                             "--no-pe-correction turns it off")
        sp.add_argument("--motion-correction", choices=["flirt", "spm_unwarp"],
                        help="flirt (default): FLIRT per volume + one combined warp; "
                             "spm_unwarp: SPM Realign & Unwarp of all runs (needs MATLAB + SPM)")
        sp.add_argument("--sdc-fields", choices=["one", "nearest"],
                        help="one (default): one TOPUP field for the session, from the field-map "
                             "scan nearest the reference run; nearest: one field per field-map "
                             "scan, every run corrected with the field of its nearest scan "
                             "(setting sdc_fields; see 'dofmricnap fields')")

    sp = sub.add_parser("run", help="archive -> BIDS -> preprocessed derivatives")
    sp.add_argument("archive", help="XNAT download (.tgz, .tar.gz, .tar or .zip)")
    common(sp)
    sp.add_argument("--task", help="BIDS task label for the BOLD runs (letters/digits), when "
                                   "the series descriptions do not name the task")
    sp.add_argument("--deriv-dir", help="default: <bids-dir>/derivatives/dofmricnap")
    sp.add_argument("--no-sdc", action="store_true", help="motion correction only, no TOPUP")
    motion_options(sp)
    sp.add_argument("--overwrite", action="store_true",
                    help="replace this session's existing derivatives")
    sp.add_argument("--overwrite-bids", action="store_true",
                    help="rebuild the BIDS session from the archive even if it exists "
                         "(deletes files you added to it)")

    sp = sub.add_parser("ingest", help="archive -> BIDS session")
    sp.add_argument("archive", help="XNAT download (.tgz, .tar.gz, .tar or .zip)")
    common(sp)
    sp.add_argument("--task", help="BIDS task label for the BOLD runs (letters/digits), when "
                                   "the series descriptions do not name the task")
    sp.add_argument("--dry-run", action="store_true",
                    help="convert and show the decisions, write nothing into --bids-dir")
    sp.add_argument("--overwrite", action="store_true",
                    help="replace an existing BIDS session (deletes files you added to it)")

    sp = sub.add_parser("preprocess", help="BIDS session -> preprocessed derivatives")
    common(sp)
    sp.add_argument("--deriv-dir", help="default: <bids-dir>/derivatives/dofmricnap")
    sp.add_argument("--no-sdc", action="store_true", help="motion correction only, no TOPUP")
    motion_options(sp)
    sp.add_argument("--overwrite", action="store_true",
                    help="replace this session's existing derivatives")

    sp = sub.add_parser(
        "fields", help="compare the fields of a session's field-map scans (before --sdc-fields nearest)",
        description="For a session with several field-map (blip-reverse) scans: TOPUP on each "
                    "scan, every field moved into the motion reference's head position, and their "
                    "local differences -- what is left after the constant shift and the stretch/"
                    "shears that motion correction and pe_correction already handle -- compared "
                    "with TOPUP's own noise (two half-data estimates of each field). Writes "
                    "fields_report.txt/.json and maps into --out; nothing else changes.")
    common(sp)
    sp.add_argument("--out", required=True, help="folder for the report and maps (new or empty)")
    sp.add_argument("--roi", help="optional mask (NIfTI, on the motion reference's grid) to report too")
    sp.add_argument("--no-split-half", action="store_true",
                    help="skip the noise estimate (two extra TOPUPs per scan)")

    sp = sub.add_parser(
        "mrtools", help="BIDS session + derivatives -> mrTools session folder",
        description="Writes an mrTools session folder for mrInit: Raw/TSeries (the preprocessed "
                    "runs, uncompressed, each with a motionComp-style .mat holding FLIRT's motion "
                    "as mrTools transforms), Anatomy (the BIDS anat images and the undistorted "
                    "motion reference) and Etc (the blip-reverse scans, --etc files, and "
                    "dofmricnap_export.json). Reads the BIDS session and derivatives only.")
    sp.add_argument("--bids-dir", required=True, help="BIDS dataset root")
    sp.add_argument("--subject", required=True, help="BIDS subject label, e.g. 01")
    sp.add_argument("--session", required=True, help="BIDS session label, e.g. 01")
    sp.add_argument("--deriv-dir", help="default: <bids-dir>/derivatives/dofmricnap")
    sp.add_argument("--out", required=True,
                    help="the mrTools session folder to create (it must not exist, or be empty)")
    sp.add_argument("--names", choices=["series", "bids"], default="series",
                    help="series (default): 3-digit series number + dcm2niix name, e.g. "
                         "006_Run01_1p8mm_MB2_iPAT3_TR1p5_198.nii; bids: the BIDS names")
    sp.add_argument("--etc", nargs="+", action="extend", metavar="FILE",
                    help="more files to copy into Etc/, e.g. the runs' stimfiles (mrInit "
                         "matches stimfiles in Etc/ to the scans)")
    sp.add_argument("-v", "--verbose", action="store_true", help="full tracebacks")

    sub.add_parser("doctor", help="check Python packages, FSL and dcm2niix")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "doctor":
        return cmd_doctor(args)
    if args.command == "mrtools":
        cmd_mrtools(args)
        return 0
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING)
    if not args.work_dir:
        args.work_dir = str(Path(args.bids_dir).expanduser().resolve()) + "_work"
    config = load_config(args.config)
    if args.command == "ingest":
        cmd_ingest(args, config)
    elif args.command == "preprocess":
        cmd_preprocess(args, config)
    elif args.command == "fields":
        cmd_fields(args, config)
    elif args.command == "run":
        cmd_run(args, config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
