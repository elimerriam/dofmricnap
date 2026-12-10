import pytest

from dofmricnap import cli


def test_code_key_is_stable_and_short():
    k = cli.code_key()
    assert k == cli.code_key() and len(k) == 12


def test_labels():
    assert cli._label("sub-001", "sub") == "001"
    assert cli._label("01", "ses") == "01"
    with pytest.raises(SystemExit):
        cli._label("0_1", "sub")


def test_doctor_runs(fake_fsl, capsys, tmp_path, monkeypatch):
    report = tmp_path / "doctor.txt"
    monkeypatch.setenv("DOFMRICNAP_DOCTOR_REPORT", str(report))   # not the repo's real report
    rc = cli.main(["doctor"])
    out = capsys.readouterr().out
    assert rc in (0, 1) and "topup" in out and "dcm2niix" in out
    text = report.read_text()
    assert "FSLDIR" in text and "environment:" in text
    assert "pydra ? " not in text                          # version from package metadata


def test_ingest_refuses_an_existing_session_before_computing(tmp_path):
    ses = tmp_path / "bids" / "sub-01" / "ses-01"
    ses.mkdir(parents=True)
    arc = tmp_path / "x.tgz"
    arc.write_bytes(b"")
    with pytest.raises(SystemExit, match="exists"):
        cli.main(["ingest", str(arc), "--subject", "01", "--session", "01",
                  "--bids-dir", str(tmp_path / "bids"), "--work-dir", str(tmp_path / "w")])


def test_pe_correction_flags_and_settings():
    """--pe-correction / --no-pe-correction override the config only when given; without
    either, the default (on with FLIRT and a BOLD reference) or the config's value holds."""
    base = ["preprocess", "--bids-dir", "b", "--subject", "01", "--session", "01"]
    p = cli.build_parser()
    assert p.parse_args(base).pe_correction is None
    assert p.parse_args(base + ["--pe-correction"]).pe_correction is True
    assert p.parse_args(base + ["--no-pe-correction"]).pe_correction is False
    assert cli.build_parser().parse_args(["run", "x.tgz"] + base[1:] + ["--no-pe-correction"]).pe_correction is False

    def settings(argv, config=None):
        return cli.preprocess_settings(p.parse_args(base + argv), config or {})
    assert settings([])["pe_correction"] is True
    assert settings(["--no-pe-correction"])["pe_correction"] is False
    assert settings([], {"preprocess": {"pe_correction": False}})["pe_correction"] is False
    assert settings(["--pe-correction"], {"preprocess": {"pe_correction": False}})["pe_correction"] is True
    assert settings(["--no-sdc"])["pe_correction"] is True and settings(["--no-sdc"])["sdc"] is False
    # SPM's Unwarp turns it off unless it is asked for, which is refused
    s = settings(["--motion-correction", "spm_unwarp"])
    assert s["pe_correction"] is False and s["motion_correction"] == "spm_unwarp"
    with pytest.raises(ValueError, match="flirt"):
        settings(["--motion-correction", "spm_unwarp", "--pe-correction"])
