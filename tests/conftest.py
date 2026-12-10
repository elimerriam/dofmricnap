import os
import stat
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
REPO = HERE.parent
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

FAKE_TOOLS = ["fslroi", "fslsplit", "fslmerge", "fslmaths", "flirt", "convertwarp",
              "applywarp", "topup", "dcm2niix"]

# Every failure's full report is appended here (git-ignored), so it can be read without
# copying terminal output: one header per pytest session that had a failure.
# DOFMRICNAP_TEST_FAILURES redirects it (e.g. for test runs that should not write into the repo).
FAILURES = Path(os.environ.get("DOFMRICNAP_TEST_FAILURES",
                               REPO / "validation" / "out" / "pytest_failures.txt"))
_session_header = []


def pytest_sessionstart(session):
    import datetime
    import platform

    _session_header[:] = [f"##### pytest session {datetime.datetime.now():%Y-%m-%d %H:%M:%S} on "
                          f"{platform.node()} (Python {platform.python_version()})  "
                          f"args: {' '.join(session.config.invocation_params.args)}\n"]


def pytest_collection_modifyitems(config, items):
    """Tests marked 'spm' (real MATLAB + SPM, minutes) run only when -m names spm: neither
    `-m "not fsl"` nor `-m fsl` nor a bare `pytest` starts MATLAB (an early run of
    `-m "not fsl"` did)."""
    if "spm" in (config.getoption("markexpr", "") or ""):
        return
    keep = [it for it in items if it.get_closest_marker("spm") is None]
    if len(keep) != len(items):
        config.hook.pytest_deselected(items=[it for it in items if it.get_closest_marker("spm") is not None])
        items[:] = keep


def pytest_runtest_logreport(report):
    if not report.failed:
        return
    FAILURES.parent.mkdir(parents=True, exist_ok=True)
    with open(FAILURES, "a") as f:
        if _session_header:
            f.write(_session_header.pop())
        f.write(f"=== FAILED {report.nodeid} ({report.when})\n{report.longreprtext}\n")
        for name, content in report.sections:
            f.write(f"--- {name}\n{content}\n")
        f.write("\n")


@pytest.fixture
def fake_fsl(tmp_path, monkeypatch):
    """Put stand-ins for the FSL tools and dcm2niix first on PATH; FSLDIR points at them.

    Returns the path of the call log (one JSON list per call).
    """
    fsldir = tmp_path / "fakefsldir"
    bindir = fsldir / "bin"
    bindir.mkdir(parents=True)
    (fsldir / "etc" / "flirtsch").mkdir(parents=True)
    for name in ("b02b0.cnf", "b02b0_1.cnf", "b02b0_2.cnf", "b02b0_4.cnf"):
        (fsldir / "etc" / "flirtsch" / name).write_text("# fake\n")
    # FSL >= 6.0.6's 7T config: subsampling by 2 on its first eight levels
    (fsldir / "etc" / "flirtsch" / "b02b0_7T.cnf").write_text(
        "# fake\n--subsamp=2,2,2,2,2,2,2,2,1,1,1,1\n")
    for tool in FAKE_TOOLS:
        w = bindir / tool
        w.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{HERE / "fakefsl.py"}" {tool} "$@"\n')
        w.chmod(w.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    log = tmp_path / "fakefsl_calls.log"
    monkeypatch.setenv("FSLDIR", str(fsldir))
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ.get('PATH', '')}")
    monkeypatch.setenv("FAKEFSL_LOG", str(log))
    pp = os.pathsep.join(p for p in sys.path if p)
    monkeypatch.setenv("PYTHONPATH", pp)
    return log


@pytest.fixture
def in_tmp(tmp_path, monkeypatch):
    """Run the test with the working directory in a fresh folder (as Pydra does)."""
    d = tmp_path / "work"
    d.mkdir()
    monkeypatch.chdir(d)
    return d


@pytest.fixture
def fake_matlab(tmp_path, monkeypatch):
    """A stand-in 'matlab' (tests/fakematlab.py: no realignment, no unwarping) and an SPM
    folder that find_spm accepts. Returns (matlab, spm_dir); calls go to FAKEMATLAB_LOG."""
    bindir = tmp_path / "fakematlab_bin"
    bindir.mkdir()
    exe = bindir / "matlab"
    exe.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{HERE / "fakematlab.py"}" "$@"\n')
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    spm = tmp_path / "fakespm"
    spm.mkdir()
    (spm / "spm_uw_estimate.m").write_text("% stand-in\n")
    monkeypatch.setenv("FAKEMATLAB_LOG", str(tmp_path / "fakematlab_calls.log"))
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(p for p in sys.path if p))
    return str(exe), str(spm)
