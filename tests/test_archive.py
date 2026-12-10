import io
import os
import tarfile
import zipfile

import pytest

from dofmricnap.archive import (
    UnsafeArchiveError,
    extract_archive,
    find_dicom_dirs,
    is_dicom_file,
    safe_label,
    xnat_scan_label,
)


def _dicom_bytes():
    b = bytearray(140)
    b[128:132] = b"DICM"
    return bytes(b)


def _add(tf, name, data=b"x", **kw):
    info = tarfile.TarInfo(name)
    info.size = len(data)
    for k, v in kw.items():
        setattr(info, k, v)
    tf.addfile(info, io.BytesIO(data))


def test_extract_xnat_tgz_and_find_series(tmp_path):
    arc = tmp_path / "session.tgz"
    with tarfile.open(arc, "w:gz") as tf:
        for sid, typ in (("3", "cmrr_mbep2d_bold_AP"), ("4", "cmrr_mbep2d_bold_PA")):
            base = f"S01/scans/{sid}-{typ}/resources"
            _add(tf, f"{base}/DICOM/files/a.dcm", _dicom_bytes())
            _add(tf, f"{base}/DICOM/files/b.dcm", _dicom_bytes())
            _add(tf, f"{base}/SNAPSHOTS/files/thumb.gif", b"GIF89a")
        _add(tf, "S01/scans/9-noext/resources/DICOM/files/IM0001", _dicom_bytes())
    out = extract_archive(arc, tmp_path / "x")
    dirs = find_dicom_dirs(out)
    assert [xnat_scan_label(d) for d in dirs] == ["3-cmrr_mbep2d_bold_AP", "4-cmrr_mbep2d_bold_PA", "9-noext"]
    assert all(d.name == "files" for d in dirs)
    assert is_dicom_file(dirs[2] / "IM0001")


def test_extract_zip(tmp_path):
    arc = tmp_path / "session.zip"
    with zipfile.ZipFile(arc, "w") as zf:
        zf.writestr("S01/scans/5-T1/resources/DICOM/files/x.dcm", _dicom_bytes())
    out = extract_archive(arc, tmp_path / "x")
    assert [xnat_scan_label(d) for d in find_dicom_dirs(out)] == ["5-T1"]


@pytest.mark.parametrize("name", ["../evil.txt", "/abs/evil.txt", "a/../../evil.txt"])
def test_unsafe_tar_members_are_refused(tmp_path, name):
    arc = tmp_path / "bad.tgz"
    with tarfile.open(arc, "w:gz") as tf:
        _add(tf, name)
    with pytest.raises(UnsafeArchiveError):
        extract_archive(arc, tmp_path / "x")
    assert not (tmp_path / "evil.txt").exists()


def test_tar_links_are_refused(tmp_path):
    arc = tmp_path / "link.tgz"
    with tarfile.open(arc, "w:gz") as tf:
        info = tarfile.TarInfo("S01/link")
        info.type = tarfile.SYMTYPE
        info.linkname = "/etc/passwd"
        tf.addfile(info)
    with pytest.raises(UnsafeArchiveError):
        extract_archive(arc, tmp_path / "x")


def test_unsafe_zip_member_is_refused(tmp_path):
    arc = tmp_path / "bad.zip"
    with zipfile.ZipFile(arc, "w") as zf:
        zf.writestr("../evil.txt", "x")
    with pytest.raises(UnsafeArchiveError):
        extract_archive(arc, tmp_path / "x")
    assert not (tmp_path / "evil.txt").exists()


def test_destination_must_be_empty(tmp_path):
    arc = tmp_path / "a.tgz"
    with tarfile.open(arc, "w:gz") as tf:
        _add(tf, "S01/x.dcm", _dicom_bytes())
    dest = tmp_path / "x"
    dest.mkdir()
    (dest / "keep").write_text("mine")
    with pytest.raises(FileExistsError):
        extract_archive(arc, dest)
    assert (dest / "keep").read_text() == "mine"


def test_not_an_archive(tmp_path):
    p = tmp_path / "plain.tgz"
    p.write_text("hello")
    with pytest.raises(ValueError):
        extract_archive(p, tmp_path / "x")


def test_labels():
    assert xnat_scan_label("/a/S/scans/12-bold run/resources/DICOM/files") == "12-bold run"
    assert xnat_scan_label("/a/b/series7") == "series7"
    # NIH XNAT zips: <session>/<series number>/DICOM/*.dcm
    assert xnat_scan_label("/x/extracted/MR0000000001_20000101_120000000000/20/DICOM") == "20"
    assert safe_label("12-bold run/AP") == "12-bold_run_AP"
    assert safe_label("///") == "series"
