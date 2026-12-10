"""Unpacking an XNAT download and finding its DICOM series folders.

XNAT archives come as .zip or .tar.gz/.tgz and usually look like

    <session>/scans/<scan id>-<scan type>/resources/DICOM/files/*.dcm

(older servers: ``<session>/SCANS/<id>/DICOM/...``), sometimes with extra resources
(SNAPSHOTS with GIF/PNG previews, NIFTI, BIDS). Only folders that hold DICOM files are
returned, so the layout does not matter.

The archive is untrusted input: members with absolute paths, ``..`` components, links or
device files are refused (tarfile's ``data`` filter where Python has it, a manual check
otherwise), and extraction always goes into a new, empty folder.
"""

from __future__ import annotations

import os
import re
import shutil
import stat
import tarfile
import zipfile
from pathlib import Path, PurePosixPath

__all__ = [
    "UnsafeArchiveError",
    "extract_archive",
    "find_dicom_dirs",
    "is_dicom_file",
    "xnat_scan_label",
]


class UnsafeArchiveError(ValueError):
    """The archive contains a member that could write outside the extraction folder."""


def _check_member_name(name: str) -> PurePosixPath:
    """Return the member's relative path, or raise for absolute paths and '..'."""
    norm = name.replace("\\", "/")
    p = PurePosixPath(norm)
    if norm.startswith("/") or re.match(r"^[A-Za-z]:", norm) or p.is_absolute():
        raise UnsafeArchiveError(f"absolute path in archive: {name!r}")
    if any(part == ".." for part in p.parts):
        raise UnsafeArchiveError(f"'..' in archive member: {name!r}")
    return p


def _extract_tar(archive: Path, dest: Path) -> None:
    with tarfile.open(archive, "r:*") as tf:
        members = tf.getmembers()
        for m in members:
            _check_member_name(m.name)
            if m.issym() or m.islnk():
                raise UnsafeArchiveError(f"link in archive: {m.name!r} -> {m.linkname!r}")
            if not (m.isfile() or m.isdir()):
                raise UnsafeArchiveError(f"special file in archive: {m.name!r}")
        if hasattr(tarfile, "data_filter"):  # Python >= 3.12, 3.11.4, 3.10.12
            tf.extractall(dest, members=members, filter="data")
        else:  # pragma: no cover - old Pythons; members were checked above
            tf.extractall(dest, members=members)


def _extract_zip(archive: Path, dest: Path) -> None:
    with zipfile.ZipFile(archive) as zf:
        infos = zf.infolist()
        for info in infos:
            _check_member_name(info.filename)
            mode = (info.external_attr >> 16) & 0xFFFF
            if mode and stat.S_ISLNK(mode):
                raise UnsafeArchiveError(f"link in archive: {info.filename!r}")
        root = dest.resolve()
        for info in infos:
            target = (dest / _check_member_name(info.filename)).resolve()
            if root != target and root not in target.parents:
                raise UnsafeArchiveError(f"member escapes the folder: {info.filename!r}")
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, open(target, "wb") as out:
                shutil.copyfileobj(src, out, length=1 << 20)


def extract_archive(archive: str | os.PathLike, dest: str | os.PathLike) -> Path:
    """Extract a .tgz/.tar.gz/.tar/.zip archive into ``dest``, which must be new or empty.

    The format is recognised from the content, not the name. Returns ``dest``.
    """
    archive = Path(archive)
    dest = Path(dest)
    if not archive.is_file():
        raise FileNotFoundError(f"archive not found: {archive}")
    if dest.exists() and any(dest.iterdir()):
        raise FileExistsError(f"extraction folder is not empty: {dest}")
    dest.mkdir(parents=True, exist_ok=True)
    if zipfile.is_zipfile(archive):
        _extract_zip(archive, dest)
    elif tarfile.is_tarfile(archive):
        _extract_tar(archive, dest)
    else:
        raise ValueError(f"not a zip or tar archive: {archive}")
    return dest


def is_dicom_file(path: str | os.PathLike) -> bool:
    """True for files with the DICOM preamble ('DICM' at byte 128)."""
    try:
        with open(path, "rb") as f:
            f.seek(128)
            return f.read(4) == b"DICM"
    except OSError:
        return False


_SKIP_DIRS = {"__MACOSX", ".DS_Store"}


def find_dicom_dirs(root: str | os.PathLike, probe: int = 8) -> list[Path]:
    """Folders under ``root`` that directly contain DICOM files, sorted by path.

    Up to ``probe`` files per folder are checked for the DICOM preamble; files ending in .dcm
    or .ima count without a check (XNAT stores them that way).
    """
    found = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_DIRS and not d.startswith("."))
        files = sorted(f for f in filenames if not f.startswith("."))
        if not files:
            continue
        if any(f.lower().endswith((".dcm", ".ima")) for f in files) or any(
            is_dicom_file(Path(dirpath) / f) for f in files[:probe]
        ):
            found.append(Path(dirpath))
    return sorted(found)


_XNAT_SCAN = re.compile(r"^(?P<id>[^-/]+)(?:-(?P<type>.+))?$")
_GENERIC_DIRS = {"dicom", "files", "resources", "secondary", "dcm", "data"}


def xnat_scan_label(dicom_dir: str | os.PathLike) -> str:
    """A label for a series folder, for logging and for naming the conversion folders.

    XNAT's standard layout (…/scans/<id>-<type>/resources/DICOM/files) gives '<id>-<type>';
    other exports (e.g. <session>/<series number>/DICOM, as the NIH XNAT zips) give the
    nearest folder name that is not a generic one (DICOM, files, resources, ...).
    """
    parts = Path(dicom_dir).parts
    lower = [p.lower() for p in parts]
    if "scans" in lower:
        i = len(lower) - 1 - lower[::-1].index("scans")
        if i + 1 < len(parts):
            return parts[i + 1]
    for p in reversed(parts):
        if p.lower() not in _GENERIC_DIRS:
            return p
    return parts[-1] if parts else ""


def safe_label(text: str, maxlen: int = 60) -> str:
    """Filesystem-friendly version of a label: letters, digits, '-', '_' only."""
    s = re.sub(r"[^A-Za-z0-9_-]+", "_", text).strip("_")
    return s[:maxlen] or "series"
