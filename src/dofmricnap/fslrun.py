"""Running FSL and dcm2niix: tool lookup, environment, logging, errors."""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

__all__ = ["CommandError", "find_tool", "run", "fsl_env", "FSL_TOOLS"]

FSL_TOOLS = ["topup", "flirt", "convertwarp", "applywarp", "fslroi", "fslsplit", "fslmerge", "fslmaths"]


class CommandError(RuntimeError):
    """A command returned a non-zero exit status."""


def fsl_env() -> dict:
    env = dict(os.environ)
    env["FSLOUTPUTTYPE"] = "NIFTI_GZ"
    return env


def find_tool(name: str) -> str:
    """Absolute path of a command.

    FSL tools: $FSLDIR/bin first, then PATH. dcm2niix: PATH first, then the Python
    environment's own bin folder (``pip install dcm2niix`` puts it there), then $FSLDIR/bin.
    """
    fsldir = os.environ.get("FSLDIR")
    candidates = []
    if name == "dcm2niix":
        found = shutil.which(name)
        if found:
            candidates.append(Path(found))
        candidates.append(Path(sys.prefix) / "bin" / name)
        if fsldir:
            candidates.append(Path(fsldir) / "bin" / name)
    else:
        if fsldir:
            candidates.append(Path(fsldir) / "bin" / name)
        found = shutil.which(name)
        if found:
            candidates.append(Path(found))
    for c in candidates:
        if c.is_file() and os.access(c, os.X_OK):
            return str(c)
    hint = ("install it with 'python -m pip install dcm2niix' in the venv"
            if name == "dcm2niix" else "set FSLDIR and source $FSLDIR/etc/fslconf/fsl.csh")
    raise FileNotFoundError(f"command {name!r} not found ({hint})")


def run(args: list, log: str | os.PathLike | None = "commands.log", check: bool = True,
        cwd: str | os.PathLike | None = None, env: dict | None = None) -> subprocess.CompletedProcess:
    """Run a command (no shell), append it and its output to ``log``, raise on failure.

    FSL writes images in the format FSLOUTPUTTYPE names whatever extension an output file
    name has; ``env`` overrides it (or anything else) for one call.
    """
    args = [os.fspath(a) if isinstance(a, os.PathLike) else str(a) for a in args]
    exe = args[0] if os.path.isabs(args[0]) else find_tool(args[0])
    cmd = [exe] + args[1:]
    proc = subprocess.run(cmd, capture_output=True, text=True, env={**fsl_env(), **(env or {})},
                          cwd=cwd)
    if log is not None:
        with open(log, "a") as f:
            f.write("$ " + shlex.join(cmd) + "\n")
            if proc.stdout:
                f.write(proc.stdout if proc.stdout.endswith("\n") else proc.stdout + "\n")
            if proc.stderr:
                f.write(proc.stderr if proc.stderr.endswith("\n") else proc.stderr + "\n")
            f.write(f"[exit {proc.returncode}]\n")
    if check and proc.returncode != 0:
        tail = "\n".join((proc.stderr or proc.stdout or "").strip().splitlines()[-20:])
        raise CommandError(
            f"{Path(exe).name} failed with exit status {proc.returncode}\n"
            f"$ {shlex.join(cmd)}\n{tail}"
        )
    return proc
