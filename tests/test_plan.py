import json

import numpy as np
import pytest

from dofmricnap.plan import PlanError, PreprocConfig, plan_session, readout_time
from synth import coarse_phantom, make_bids_session

SMALL = {"shape": (16, 16, 8), "vox": (10.0, 10.0, 10.0), "n_vols": 4, "noise": 0.0}


def _session(tmp_path, scheme, **kw):
    info = make_bids_session(tmp_path / "bids", coarse_phantom(), scheme=scheme, **{**SMALL, **kw})
    return info["session_dir"]


def _edit_json(path, **changes):
    d = json.loads(path.read_text())
    for k, v in changes.items():
        if v is None:
            d.pop(k, None)
        else:
            d[k] = v
    path.write_text(json.dumps(d))


def test_reverse_scheme(tmp_path):
    ses = _session(tmp_path, "reverse")
    p = plan_session(ses, "01", "01")
    assert p["scheme"] == "reverse"
    assert p["topup"]["same"] is None
    assert p["topup"]["opposite"]["name"] == "sub-01_ses-01_dir-PA_run-01_epi.nii.gz"
    assert p["reference"]["name"] == "sub-01_ses-01_task-synth_run-01_bold.nii.gz"
    assert p["runs"][0]["readout"] == pytest.approx(0.05) and p["runs"][0]["tr"] == pytest.approx(2.0)
    assert p["reference"]["field_strength"] is None
    json.dumps(p)  # must be JSON-serialisable


def test_field_strength_from_the_sidecar(tmp_path):
    ses = _session(tmp_path, "reverse", field_strength=6.98)
    assert plan_session(ses, "01", "01")["reference"]["field_strength"] == pytest.approx(6.98)


def test_pair_scheme(tmp_path):
    ses = _session(tmp_path, "pair")
    p = plan_session(ses, "01", "01")
    assert p["scheme"] == "pair"
    assert p["topup"]["same"]["name"].endswith("dir-AP_run-01_epi.nii.gz")
    assert p["topup"]["opposite"]["name"].endswith("dir-PA_run-01_epi.nii.gz")


def test_no_reverse_scan(tmp_path):
    ses = _session(tmp_path, "none")
    with pytest.raises(PlanError, match="opposite"):
        plan_session(ses, "01", "01")
    p = plan_session(ses, "01", "01", PreprocConfig(sdc=False))
    assert p["scheme"] == "none" and p["topup"] is None


def test_reverse_scan_off_grid_is_refused(tmp_path):
    import nibabel as nib

    ses = _session(tmp_path, "reverse")
    f = ses / "fmap" / "sub-01_ses-01_dir-PA_run-01_epi.nii.gz"
    img = nib.load(f)
    aff = img.affine.copy()
    aff[1, 3] += 3.0
    nib.save(nib.Nifti1Image(np.asarray(img.dataobj), aff), f)
    with pytest.raises(PlanError, match="not on the BOLD grid"):
        plan_session(ses, "01", "01")


def test_pair_readout_mismatch_is_refused(tmp_path):
    ses = _session(tmp_path, "pair")
    _edit_json(ses / "fmap" / "sub-01_ses-01_dir-AP_run-01_epi.json", TotalReadoutTime=0.06)
    with pytest.raises(PlanError, match="mm/Hz"):
        plan_session(ses, "01", "01")


def test_missing_readout(tmp_path):
    ses = _session(tmp_path, "reverse")
    _edit_json(ses / "func" / "sub-01_ses-01_task-synth_run-01_bold.json", TotalReadoutTime=None)
    with pytest.raises(PlanError, match="assume_equal_readout"):
        plan_session(ses, "01", "01")
    p = plan_session(ses, "01", "01", PreprocConfig(assume_equal_readout=True))
    assert p["reference"]["readout"] == 0.05 and any("0.05" in w for w in p["warnings"])


def test_readout_time_fallbacks():
    assert readout_time({"TotalReadoutTime": 0.04}) == 0.04
    assert readout_time({"EffectiveEchoSpacing": 0.0005, "ReconMatrixPE": 101}) == pytest.approx(0.05)
    assert readout_time({"EffectiveEchoSpacing": 0.0005, "PhaseEncodingDirection": "j-"},
                        shape=(64, 81, 30)) == pytest.approx(0.04)
    assert readout_time({}) is None


def test_reference_run_and_mixed_polarity(tmp_path):
    ses = _session(tmp_path, "reverse")
    src = ses / "func" / "sub-01_ses-01_task-synth_run-01_bold"
    for ext in (".nii.gz", ".json"):
        dst = ses / "func" / f"sub-01_ses-01_task-synth_run-02_bold{ext}"
        dst.write_bytes(src.with_name(src.name + ext).read_bytes())
    _edit_json(ses / "func" / "sub-01_ses-01_task-synth_run-02_bold.json", SeriesNumber=9)
    p = plan_session(ses, "01", "01", PreprocConfig(reference_run="run-02"))
    assert p["reference"]["name"].endswith("run-02_bold.nii.gz") and len(p["runs"]) == 2
    _edit_json(ses / "func" / "sub-01_ses-01_task-synth_run-02_bold.json", PhaseEncodingDirection="j")
    with pytest.raises(PlanError, match="phase-encoded differently"):
        plan_session(ses, "01", "01")
    with pytest.raises(PlanError, match="matches 0"):
        plan_session(ses, "01", "01", PreprocConfig(reference_run="run-07", sdc=False))


def test_config_validation():
    with pytest.raises(ValueError):
        PreprocConfig.from_dict({"reference_method": "first"})
    with pytest.raises(ValueError):
        PreprocConfig.from_dict({"bogus": 1})
    assert PreprocConfig.from_dict({"interpolation": "trilinear"}).interpolation == "trilinear"
    # the default final interpolation: a 5th-order B-spline (since 2026-12-08);
    # FSL's cubic spline stays available
    assert PreprocConfig().interpolation == "bspline5"
    assert PreprocConfig.from_dict({"interpolation": "spline"}).interpolation == "spline"
    with pytest.raises(ValueError, match="bspline5, spline, trilinear, sinc, nn"):
        PreprocConfig.from_dict({"interpolation": "cubic"})


def _regrid(path, vox):
    import nibabel as nib

    img = nib.load(path)
    aff = np.diag([-vox, vox, vox, 1.0])
    aff[:3, 3] = img.affine[:3, 3]
    nib.save(nib.Nifti1Image(np.asarray(img.dataobj), aff), path)


def test_pair_on_other_voxel_size_is_refused(tmp_path):
    """Same readout but 12 mm field-map voxels vs 10 mm BOLD voxels: TOPUP's warp (mm) for
    the field map is 1.2 times what the BOLD needs."""
    ses = _session(tmp_path, "pair")
    for d in ("AP", "PA"):
        _regrid(ses / "fmap" / f"sub-01_ses-01_dir-{d}_run-01_epi.nii.gz", 12.0)
    with pytest.raises(PlanError, match="mm/Hz"):
        plan_session(ses, "01", "01")


def test_reverse_scan_with_other_contrast_is_refused(tmp_path):
    ses = _session(tmp_path, "reverse")
    _edit_json(ses / "fmap" / "sub-01_ses-01_dir-PA_run-01_epi.json", ScanningSequence="SE_EP")
    with pytest.raises(PlanError, match="contrast"):
        plan_session(ses, "01", "01")
    _edit_json(ses / "fmap" / "sub-01_ses-01_dir-PA_run-01_epi.json", ScanningSequence="EP",
               EchoTime=0.060)
    _edit_json(ses / "func" / "sub-01_ses-01_task-synth_run-01_bold.json", EchoTime=0.025)
    with pytest.raises(PlanError, match="contrast"):
        plan_session(ses, "01", "01")


def test_fmap_setting_selects_the_reverse_scan_only(tmp_path):
    ses = _session(tmp_path, "pair")
    p = plan_session(ses, "01", "01", PreprocConfig(fmap="dir-PA"))
    assert p["scheme"] == "pair"
    with pytest.raises(PlanError, match="matches no"):
        plan_session(ses, "01", "01", PreprocConfig(fmap="dir-LR"))


def test_pair_partner_must_match_the_reverse_scans_contrast(tmp_path):
    """A spin-echo AP scan cannot pair with a gradient-echo PA scan; the PA scan, acquired
    like the BOLD and on its grid, is then paired with the BOLD reference instead."""
    ses = _session(tmp_path, "pair")
    _edit_json(ses / "fmap" / "sub-01_ses-01_dir-AP_run-01_epi.json", ScanningSequence="SE_EP")
    p = plan_session(ses, "01", "01")
    assert p["scheme"] == "reverse" and p["topup"]["opposite"]["name"].endswith("dir-PA_run-01_epi.nii.gz")


def test_sbref_found_for_part_mag_runs(tmp_path):
    ses = _session(tmp_path, "reverse")
    func = ses / "func"
    for ext in (".nii.gz", ".json"):
        (func / f"sub-01_ses-01_task-synth_run-01_bold{ext}").rename(
            func / f"sub-01_ses-01_task-synth_run-01_part-mag_bold{ext}")
    sb = func / "sub-01_ses-01_task-synth_run-01_sbref.nii.gz"
    sb.write_bytes((func / "sub-01_ses-01_task-synth_run-01_part-mag_bold.nii.gz").read_bytes())
    p = plan_session(ses, "01", "01", PreprocConfig(reference_method="sbref"))
    assert p["sbref"] == str(sb.resolve())
