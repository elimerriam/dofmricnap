"""Field groups (sdc_fields: nearest): one TOPUP field per field-map scan, every run corrected
with the field of its nearest scan. The plan's choices here; the steps with stand-in FSL tools
below; the Pydra wiring in test_pydra_smoke.py, the numbers with real FSL in
test_fsl_fieldmaps.py."""

import json
from pathlib import Path

import numpy as np
import pytest

from dofmricnap.plan import PlanError, PreprocConfig, plan_session
from synth import coarse_phantom, make_layout_session, rigid

SMALL = {"shape": (16, 16, 8), "vox": (10.0, 10.0, 10.0), "n_vols": 4, "noise": 0.0}
# acquisition order: series 1 .. 7
THREE_BLIPS = ["blip", "bold", "bold", "blip", "bold", "bold", "blip"]


def _session(tmp_path, layout=THREE_BLIPS, **kw):
    return make_layout_session(tmp_path / "bids", coarse_phantom(), layout, **{**SMALL, **kw})


def _plan(ses, **settings):
    return plan_session(ses["session_dir"], "01", "01", PreprocConfig.from_dict(settings))


def _edit_json(path, **changes):
    d = json.loads(path.read_text())
    d.update(changes)
    path.write_text(json.dumps(d))


def test_runs_go_to_their_nearest_scan(tmp_path):
    ses = _session(tmp_path)
    p = _plan(ses, sdc_fields="nearest")
    groups = p["field_groups"]
    # run-01 (series 2) is nearest to blip 1 (series 1); run-02 (3) and run-03 (5) to blip 2 (4);
    # run-04 (6) to blip 3 (7)
    assert [g["topup"]["opposite"]["name"] for g in groups] == [
        f"sub-01_ses-01_dir-PA_run-0{n}_epi.nii.gz" for n in (1, 2, 3)]
    assert [r["field_group"] for r in p["runs"]] == [0, 1, 1, 2]
    assert [len(g["runs"]) for g in groups] == [1, 2, 1]
    assert [g["session"] for g in groups] == [True, False, False]
    # each group's reference: the session's for the reference run's group, else the nearest
    # run (a tie between run-02 and run-03 goes to the one after the scan: TOPUP pairs the scan
    # with that run's reference image, which should share its head pose)
    assert groups[0]["reference"]["name"] == p["reference"]["name"] == "sub-01_ses-01_task-synth_run-01_bold.nii.gz"
    assert groups[1]["reference"]["name"] == "sub-01_ses-01_task-synth_run-03_bold.nii.gz"
    assert groups[2]["reference"]["name"] == "sub-01_ses-01_task-synth_run-04_bold.nii.gz"
    assert all(g["scheme"] == "reverse" for g in groups)
    assert set(groups[1]["assigned_by"].values()) == {"nearest"}
    # the session-level choice is the reference run's group
    assert p["scheme"] == "reverse" and p["topup"] == groups[0]["topup"]
    assert len({g["label"] for g in groups}) == 3
    json.dumps(p)


def test_reference_run_picks_the_session_group(tmp_path):
    ses = _session(tmp_path)
    p = _plan(ses, sdc_fields="nearest", reference_run="run-03")
    groups = p["field_groups"]
    assert [g["session"] for g in groups] == [False, True, False]
    assert groups[1]["reference"]["name"] == p["reference"]["name"] == "sub-01_ses-01_task-synth_run-03_bold.nii.gz"
    assert p["topup"]["opposite"]["name"] == "sub-01_ses-01_dir-PA_run-02_epi.nii.gz"
    # sdc_fields one: the single field from the scan nearest the reference run, as before
    one = _plan(ses, reference_run="run-03")
    assert "field_groups" not in one and all("field_group" not in r for r in one["runs"])
    assert one["topup"]["opposite"]["name"] == "sub-01_ses-01_dir-PA_run-02_epi.nii.gz"


def test_b0fieldsource_overrides_nearest(tmp_path):
    ses = _session(tmp_path)
    d = ses["session_dir"]
    _edit_json(d / "fmap" / "sub-01_ses-01_dir-PA_run-01_epi.json", B0FieldIdentifier="first")
    _edit_json(d / "func" / "sub-01_ses-01_task-synth_run-02_bold.json", B0FieldSource="first")
    p = _plan(ses, sdc_fields="nearest")
    assert [r["field_group"] for r in p["runs"]] == [0, 0, 1, 2]
    assert p["field_groups"][0]["label"] == "first"
    assert p["field_groups"][0]["assigned_by"]["sub-01_ses-01_task-synth_run-02_bold.nii.gz"] == "B0FieldSource"
    # a source naming no usable scan falls back to the nearest
    _edit_json(d / "func" / "sub-01_ses-01_task-synth_run-02_bold.json", B0FieldSource="nothing")
    assert [r["field_group"] for r in _plan(ses, sdc_fields="nearest")["runs"]] == [0, 1, 1, 2]


def test_one_scan_makes_one_group_equal_to_the_single_field(tmp_path):
    ses = _session(tmp_path, ["blip", "bold", "bold"])
    one, near = _plan(ses), _plan(ses, sdc_fields="nearest")
    assert len(near["field_groups"]) == 1 and near["field_groups"][0]["session"]
    assert [r["field_group"] for r in near["runs"]] == [0, 0]
    assert near["topup"] == one["topup"] and near["scheme"] == one["scheme"]
    assert near["reference"] == one["reference"]
    assert any("one field" in w for w in near["warnings"])
    assert not any("one field" in w for w in one["warnings"])


def test_a_scan_no_run_is_nearest_to_is_not_used(tmp_path):
    ses = _session(tmp_path, ["blip", "blip", "bold", "bold"])
    p = _plan(ses, sdc_fields="nearest")
    assert len(p["field_groups"]) == 1
    assert p["field_groups"][0]["topup"]["opposite"]["name"] == "sub-01_ses-01_dir-PA_run-02_epi.nii.gz"
    assert any("dir-PA_run-01_epi" in w and "no run is nearest" in w for w in p["warnings"])


def test_pair_groups(tmp_path):
    # series: PA 1, AP 2, run-01 3, run-02 4, PA 5, AP 6, run-03 7
    ses = _session(tmp_path, ["pair", "bold", "bold", "pair", "bold"])
    p = _plan(ses, sdc_fields="nearest")
    g = p["field_groups"]
    assert [x["scheme"] for x in g] == ["pair", "pair"]
    assert g[1]["topup"]["same"]["name"] == "sub-01_ses-01_dir-AP_run-02_epi.nii.gz"
    assert [r["field_group"] for r in p["runs"]] == [0, 1, 1]
    assert g[1]["reference"]["name"] == "sub-01_ses-01_task-synth_run-02_bold.nii.gz"


def test_a_lone_blip_does_not_borrow_another_scans_partner(tmp_path):
    """pair, two runs, a lone blip: the blip is used alone (reverse scheme), not paired with
    the first pair's AP, which was acquired with the head elsewhere (review, 2026-12-12)."""
    ses = _session(tmp_path, ["pair", "bold", "bold", "blip", "bold", "bold"])
    p = _plan(ses, sdc_fields="nearest")
    g = p["field_groups"]
    assert [x["scheme"] for x in g] == ["pair", "reverse"]
    assert g[0]["topup"]["same"]["name"] == "sub-01_ses-01_dir-AP_run-01_epi.nii.gz"
    assert g[1]["topup"]["same"] is None
    # series: PA 1, AP 2, run-01 3 (as near to PA 1 as to the blip, 5: the earlier wins),
    # run-02 4, the blip 5, run-03 6, run-04 7
    assert [r["field_group"] for r in p["runs"]] == [0, 1, 1, 1]


def test_pair_partners_follow_their_identifiers(tmp_path):
    """blip, three runs, PA + AP: with ingest's B0FieldIdentifiers the blip stays alone and
    the PA/AP pair stays together; the runs follow their B0FieldSource."""
    ses = _session(tmp_path, ["blip", "bold", "bold", "bold", "pair", "bold"])
    d = ses["session_dir"]
    _edit_json(d / "fmap" / "sub-01_ses-01_dir-PA_run-01_epi.json", B0FieldIdentifier="pepolar01")
    for n in ("PA", "AP"):
        _edit_json(d / "fmap" / f"sub-01_ses-01_dir-{n}_run-02_epi.json", B0FieldIdentifier="pepolar02")
    for run, src in ((1, "pepolar01"), (2, "pepolar01"), (3, ["pepolar02"]), (4, "pepolar02")):
        _edit_json(d / "func" / f"sub-01_ses-01_task-synth_run-0{run}_bold.json", B0FieldSource=src)
    p = _plan(ses, sdc_fields="nearest")
    g = p["field_groups"]
    assert [(x["label"], x["scheme"]) for x in g] == [("pepolar01", "reverse"), ("pepolar02", "pair")]
    assert [r["field_group"] for r in p["runs"]] == [0, 0, 1, 1]
    assert set(g[1]["assigned_by"].values()) == {"B0FieldSource"}      # a list works too


def test_labels_are_unique(tmp_path):
    ses = _session(tmp_path)
    _edit_json(ses["session_dir"] / "fmap" / "sub-01_ses-01_dir-PA_run-01_epi.json",
               B0FieldIdentifier="fmap02")
    labels = [g["label"] for g in _plan(ses, sdc_fields="nearest")["field_groups"]]
    assert labels[0] == "fmap02" and len(set(labels)) == 3


def test_missing_series_numbers_are_refused(tmp_path):
    ses = _session(tmp_path)
    _edit_json(ses["session_dir"] / "fmap" / "sub-01_ses-01_dir-PA_run-02_epi.json", SeriesNumber=None)
    with pytest.raises(PlanError, match="SeriesNumber"):
        _plan(ses, sdc_fields="nearest")


def test_unknown_readout(tmp_path):
    ses = _session(tmp_path)
    _edit_json(ses["session_dir"] / "fmap" / "sub-01_ses-01_dir-PA_run-03_epi.json",
               TotalReadoutTime=None)
    with pytest.raises(PlanError, match="TotalReadoutTime"):
        _plan(ses, sdc_fields="nearest")
    p = _plan(ses, sdc_fields="nearest", assume_equal_readout=True)
    assert all(g["topup"]["opposite"]["readout"] == pytest.approx(0.05) for g in p["field_groups"])
    assert all(g["reference"]["readout"] == pytest.approx(0.05) for g in p["field_groups"])


@pytest.mark.parametrize("settings, why", [
    ({"sdc": False}, "sdc"),
    ({"motion_correction": "spm_unwarp"}, "Unwarp"),
    ({"fmap": "run-02"}, "fmap"),
    ({"reference_method": "sbref"}, "SBRef"),
    ({"sdc_fields": "all"}, None),
])
def test_settings_that_cannot_combine(settings, why):
    with pytest.raises(ValueError, match=why or "sdc_fields must be"):
        PreprocConfig.from_dict({"sdc_fields": "nearest", **settings})


def test_off_grid_blip_is_not_used(tmp_path):
    import nibabel as nib

    ses = _session(tmp_path)
    f = ses["session_dir"] / "fmap" / "sub-01_ses-01_dir-PA_run-03_epi.nii.gz"
    img = nib.load(f)
    aff = img.affine.copy()
    aff[:3, 3] += 5.0                      # shifted field of view: not the BOLD grid
    nib.save(nib.Nifti1Image(np.asarray(img.dataobj), aff, img.header), f)
    p = _plan(ses, sdc_fields="nearest")
    assert len(p["field_groups"]) == 2 and [r["field_group"] for r in p["runs"]] == [0, 1, 1, 1]
    assert any("dir-PA_run-03_epi" in w and "not used" in w for w in p["warnings"])


def _set_times(ses, times):
    """AcquisitionTime (HH:MM:SS) of each scan, by series number, as dcm2niix writes it."""
    d = ses["session_dir"]
    for js in list((d / "func").glob("*_bold.json")) + list((d / "fmap").glob("*_epi.json")):
        sn = json.loads(js.read_text())["SeriesNumber"]
        if sn in times:
            _edit_json(js, AcquisitionTime=times[sn])


def test_nearest_in_time_when_the_sidecars_have_acquisition_times(tmp_path):
    """A break after run-02: by series numbers run-02 would go to the second scan, by time it
    belongs with the first; run-04 is nearer in time to the last scan; the second group's
    reference is its run nearest in time to the scan (run-03)."""
    ses = _session(tmp_path)          # series: blip 1, run-01 2, run-02 3, blip 4, run-03 5, run-04 6, blip 7
    times = {1: "10:00:00", 2: "10:01:00", 3: "10:02:00", 4: "10:30:00", 5: "10:31:00",
             6: "10:32:00", 7: "10:33:00"}
    _set_times(ses, times)
    p = _plan(ses, sdc_fields="nearest")
    g = p["field_groups"]
    assert [r["field_group"] for r in p["runs"]] == [0, 0, 1, 2]
    assert g[1]["reference"]["name"] == "sub-01_ses-01_task-synth_run-03_bold.nii.gz"
    assert {x["nearest_by"] for x in g} == {"acquisition time"}
    # one time missing, or times that do not follow the series numbers (past midnight): series
    times[6] = "00:02:00"
    _set_times(ses, times)
    p = _plan(ses, sdc_fields="nearest")
    assert {x["nearest_by"] for x in p["field_groups"]} == {"series number"}
    assert [r["field_group"] for r in p["runs"]] == [0, 1, 1, 2]


def test_acquisition_midpoint_and_order():
    from dofmricnap.niftiutil import acquisition_midpoint, times_follow_series

    assert acquisition_midpoint({"AcquisitionTime": "10:24:55.3625"}, 144, 2.0) == pytest.approx(
        10 * 3600 + 24 * 60 + 55.3625 + 144.0)
    assert acquisition_midpoint({"AcquisitionTime": "n/a"}, 10, 2.0) is None
    assert acquisition_midpoint({}, 10, 2.0) is None
    assert times_follow_series([(1, 10.0), (2, 20.0), (2, 20.0), (3, 30.0)])
    assert not times_follow_series([(1, 10.0), (2, 5.0)])
    assert not times_follow_series([(1, 10.0), (2, None)])


def test_ingest_uses_acquisition_times(tmp_path):
    """With acquisition times, the lone blip's partner tag goes to the run nearest in time:
    here the run before it (a pause came after the blip); B0FieldSource likewise."""
    from dofmricnap.bids import build_session
    from test_bids import EPI, _epi, _series, _table

    root = tmp_path / "conv"
    conv = []
    for sn, kind, t in ((1, "bold", "10:00:00"), (2, "blip", "10:01:00"), (3, "bold", "10:10:00")):
        meta = {**EPI, "SeriesNumber": sn, "PhaseEncodingDirection": "j" if kind == "bold" else "j-",
                "SeriesDescription": "Run_task_PA" if kind == "bold" else "BlipReverse_AP",
                "AcquisitionTime": t}
        conv.append(_series(root, f"{sn}-{kind}", _epi(24 if kind == "bold" else 5, 0, sn), meta))
    build_session(conv, tmp_path / "bids", "01", "01")
    ses = tmp_path / "bids" / "sub-01" / "ses-01"
    side = {n: json.loads((ses / r["bids_name"].replace(".nii.gz", ".json")).read_text())
            for n, r in _table(ses).items()}
    assert side[1].get("B0FieldIdentifier") == side[2]["B0FieldIdentifier"]
    assert "B0FieldIdentifier" not in side[3]


def test_ingest_tags_the_run_after_a_scan_between_two(tmp_path):
    """A lone blip exactly between two runs: ingest's B0FieldIdentifier goes to the run after it,
    the run the plan pairs it with (sdc_fields nearest)."""
    from dofmricnap.bids import build_session
    from test_bids import EPI, _epi, _series, _table

    root = tmp_path / "conv"
    conv = []
    for sn, kind in enumerate(["bold", "blip", "bold"], start=1):
        meta = {**EPI, "SeriesNumber": sn, "PhaseEncodingDirection": "j" if kind == "bold" else "j-",
                "SeriesDescription": "Run_task_PA" if kind == "bold" else "BlipReverse_AP"}
        conv.append(_series(root, f"{sn}-{kind}", _epi(24 if kind == "bold" else 5, 0, sn), meta))
    build_session(conv, tmp_path / "bids", "01", "01")
    ses = tmp_path / "bids" / "sub-01" / "ses-01"
    t = _table(ses)
    side = {n: json.loads((ses / r["bids_name"].replace(".nii.gz", ".json")).read_text())
            for n, r in t.items()}
    blip_id = side[2]["B0FieldIdentifier"]
    assert side[3].get("B0FieldIdentifier") == blip_id and "B0FieldIdentifier" not in side[1]


def test_rigid_helper_pitch_roll():
    from synth import pitch_roll

    assert pitch_roll(rigid(rx=2.0, ry=-1.5)) == pytest.approx((2.0, -1.5))


# ----------------------------------------------------------------------------- steps (stand-in FSL)
def _calls(log, tool):
    return [json.loads(ln) for ln in log.read_text().splitlines() if json.loads(ln)[0] == tool] \
        if log.exists() else []


@pytest.mark.parametrize("subset, picked", [("first", [0, 1, 2]), ("even", [0, 2, 4]),
                                            ("odd", [1, 3, 5])])
def test_prepare_topup_halves(fake_fsl, in_tmp, tmp_path, subset, picked):
    import nibabel as nib

    from dofmricnap import steps

    ses = _session(tmp_path, fmap_vols=6)
    group = _plan(ses, sdc_fields="nearest")["field_groups"][1]
    ref = tmp_path / "ref.nii.gz"
    img = nib.load(ses["session_dir"] / "func" / "sub-01_ses-01_task-synth_run-02_bold.nii.gz")
    nib.save(img.slicer[..., 0], ref)
    r = steps.prepare_topup(group, ref, 3, subset)
    assert nib.load(r["imain"]).shape[3] == 1 + 3
    assert len(open(r["datain"]).read().split("\n")) - 1 == 4
    rois = [c for c in _calls(fake_fsl, "fslroi") if "dir-PA_run-02_epi" in c[1]]
    if subset == "first":
        assert [(int(c[3]), int(c[4])) for c in rois] == [(0, 3)]
    else:
        assert [(int(c[3]), int(c[4])) for c in rois] == [(j, 1) for j in picked]


def test_topup_indices():
    from dofmricnap.steps import _topup_indices, split_half_reason

    assert _topup_indices(15, 3, "first") == [0, 1, 2]
    assert _topup_indices(15, 3, "even") == [0, 2, 4] and _topup_indices(15, 3, "odd") == [1, 3, 5]
    assert _topup_indices(3, 3, "even") == [0, 2] and _topup_indices(3, 3, "odd") == [1]
    with pytest.raises(ValueError):
        _topup_indices(1, 3, "odd")
    g = {"scheme": "reverse", "topup": {"opposite": {"n_vols": 15}, "same": None}}
    assert split_half_reason(g, "mean", 50) is None
    assert "single volume" in split_half_reason(g, "middle", 50)
    assert "single volume" in split_half_reason({**g, "topup": {"opposite": {"n_vols": 1}}}, "mean", 50)


def _image(path, data, affine):
    from synth import save_nifti

    return str(save_nifti(np.asarray(data, np.float32), affine, path))


def test_world_pose_recovers_a_known_head_rotation(tmp_path):
    from dofmricnap.fslxfm import scaled_voxel_matrix
    from dofmricnap.steps import world_pose
    from synth import make_affine

    shape, vox = (20, 24, 12), (2.0, 2.0, 2.5)
    for radiological in (True, False):
        a = make_affine(shape, vox, radiological)
        f = _image(tmp_path / f"g{radiological}.nii.gz", np.ones(shape), a)
        s = scaled_voxel_matrix(shape, vox, a)
        head = rigid(1.0, -0.5, 0.3, 2.0, -1.0, 0.5)          # session pose -> group pose
        link = s @ np.linalg.inv(a) @ np.linalg.inv(head) @ a @ np.linalg.inv(s)
        p = world_pose(link, f, f)
        assert (p["pitch_deg"], p["roll_deg"], p["yaw_deg"]) == pytest.approx((2.0, -1.0, 0.5), abs=1e-6)
        r = head[:3, :3]
        assert p["rotation_deg"] == pytest.approx(np.degrees(np.arccos((np.trace(r) - 1) / 2)), abs=1e-6)
        c = a @ np.append((np.array(shape) - 1) / 2.0, 1.0)
        assert p["centre_shift_mm"] == pytest.approx(np.linalg.norm((head @ c - c)[:3]), abs=1e-6)


def test_motion_table_with_the_group_link(fake_fsl, in_tmp, tmp_path):
    import csv

    from dofmricnap import fslxfm, steps
    from synth import make_affine

    a = make_affine((16, 16, 8), (2.0, 2.0, 2.0))
    ref = _image(tmp_path / "ref.nii.gz", np.ones((16, 16, 8)), a)
    m1 = fslxfm.write_mat(tmp_path / "m1.mat", np.eye(4))
    shift = np.eye(4)
    shift[0, 3] = 0.7
    m2 = fslxfm.write_mat(tmp_path / "m2.mat", shift)
    link = np.eye(4)
    link[1, 3] = 1.5
    lk = fslxfm.write_mat(tmp_path / "link.mat", link)

    def table(path):
        return list(csv.DictReader(open(path), delimiter="\t"))

    plain = table(steps.motion_tsv([m1, m2], ref, "plain.tsv"))
    linked = table(steps.motion_tsv([m1, m2], ref, "linked.tsv", link=lk))
    assert [float(r["trans_x"]) for r in plain] == pytest.approx([0.0, 0.7])
    assert [float(r["trans_y"]) for r in linked] == pytest.approx([1.5, 1.5])
    assert [float(r["trans_x"]) for r in linked] == pytest.approx([0.0, 0.7])
    # the link is constant within a run: the frame-to-frame motion does not change
    assert [float(r["framewise_displacement"]) for r in linked] == pytest.approx(
        [float(r["framewise_displacement"]) for r in plain])


def _group_inputs(tmp_path, n=3, session=0):
    from dofmricnap import fslxfm
    from synth import make_affine

    shape = (16, 16, 8)
    a = make_affine(shape, (2.0, 2.0, 2.0))
    rng = np.random.default_rng(0)
    d = {k: [] for k in ("refs", "pre", "post", "warps", "und", "ljac", "lfld", "tjac", "tfld")}
    groups = []
    for g in range(n):
        p = tmp_path / f"in{g}"
        p.mkdir()
        d["refs"].append(_image(p / "ref.nii.gz", rng.normal(100, 5, shape), a))
        d["und"].append(_image(p / "und.nii.gz", rng.normal(100, 5, shape), a))
        d["warps"].append(_image(p / "warp.nii.gz", np.zeros(shape + (3,)), a))
        d["ljac"].append(_image(p / "ljac.nii.gz", np.ones(shape), a))
        d["lfld"].append(_image(p / "lfld.nii.gz", np.ones(shape), a))
        d["tjac"].append([_image(p / "tjac1.nii.gz", np.ones(shape), a)])
        d["tfld"].append(_image(p / "tfld.nii.gz", np.ones(shape), a))
        pm = np.eye(4)
        pm[2, 3] = 0.1 * g
        d["pre"].append(fslxfm.write_mat(p / "pre.mat", pm))
        d["post"].append(fslxfm.write_mat(p / "post.mat", np.linalg.inv(pm)))
        groups.append({"label": f"g{g}", "session": g == session, "runs": [f"run{g}"],
                       "reference": {"name": f"run{g}"}, "topup": {"opposite": {"name": f"blip{g}"},
                                                                   "same": None}})
    return groups, d


def test_group_links_compose_the_postmat_with_the_link(fake_fsl, in_tmp, tmp_path, monkeypatch):
    from dofmricnap import fslxfm, steps

    groups, d = _group_inputs(tmp_path, session=1)
    link = rigid(0.5, 0.0, -0.4, 1.0, 0.0, 0.0)

    def fake_flirt(volume, reference, out_mat="flirt.mat", **kw):    # a known link
        return str(fslxfm.write_mat(out_mat, link)), None

    monkeypatch.setattr(steps, "flirt_rigid", fake_flirt)
    r = steps.group_links(groups, d["refs"], d["pre"], d["post"], d["warps"], d["und"], d["ljac"],
                          d["lfld"], d["tjac"], d["tfld"], [0, 0, 0], jacobian_modulation=True,
                          interp="trilinear")
    # the session's group (1): its own files, an identity link
    assert r["postmats"][1] == str(Path(d["post"][1]).resolve())
    assert r["jacobians"][1] == str(Path(d["ljac"][1]).resolve())
    assert r["fields"][1] == str(Path(d["lfld"][1]).resolve())
    assert r["in_session"][1] == str(Path(d["und"][1]).resolve())
    assert np.allclose(fslxfm.read_mat(r["links"][1]), np.eye(4))
    # the others: Q_g = L_g (B_g A_g)^-1, and their maps resampled onto the session grid with it
    for g in (0, 2):
        q = fslxfm.read_mat(r["postmats"][g])
        assert np.allclose(q, link @ fslxfm.read_mat(d["post"][g]))
        assert Path(r["jacobians"][g]).exists() and Path(r["in_session"][g]).exists()
    warps = [c for c in _calls(fake_fsl, "applywarp") if "--premat=" + r["postmats"][0] in c]
    assert len(warps) == 2                       # Jacobian and field of group 0, with Q_0
    summ = json.loads(Path(r["summary_file"]).read_text())
    assert [s["session"] for s in summ] == [False, True, False]
    assert summ[1]["pose_vs_session"]["rotation_deg"] == pytest.approx(0.0, abs=1e-9)
    assert summ[0]["pose_vs_session"]["rotation_deg"] == pytest.approx(1.0, abs=1e-6)


# ----------------------------------------------------------------------------- derivatives
def _fake_outputs(tmp_path, plan):
    """What PreprocessFieldGroups returns, as small stand-in files."""
    from types import SimpleNamespace

    d = tmp_path / "cache"
    d.mkdir()

    def f(name, text="x"):
        p = d / name
        p.write_text(text)
        return str(p)

    n_g, n_r = len(plan["field_groups"]), len(plan["runs"])
    stems = [r["name"].replace("_bold.nii.gz", "") for r in plan["runs"]]
    return SimpleNamespace(
        plan=plan, reference=f("ref.nii.gz"), premat_base=f("pre.mat"), postmat=f("post.mat"),
        warp=f("warp.nii.gz"), sdc_warp=f("sdc.nii.gz"), reference_undistorted=f("und.nii.gz"),
        jacobian=f("jac.nii.gz"), field_hz=f("field.nii.gz"), ref_to_topup=None,
        topup_files=[f("topup_datain.txt")],
        preproc_bold=[f(f"{s}_preproc.nii.gz") for s in stems],
        mean_bold=[f(f"{s}_mean.nii.gz") for s in stems],
        motion_tsv=[f(f"{s}.tsv") for s in stems],
        mats=[[f(f"{s}_m0.mat"), f(f"{s}_m1.mat")] for s in stems],
        pecorr_mats=[f(f"{s}_pe.mat") for s in stems],
        pecorr_reports=[f(f"{s}_pe.json", json.dumps({"enabled": True, "applied": True})) for s in stems],
        spm_files=[],
        group_references=[f(f"g{g}_ref.nii.gz") for g in range(n_g)],
        group_premats=[f(f"g{g}_pre.mat") for g in range(n_g)],
        group_postmats=[f(f"g{g}_post.mat") for g in range(n_g)],
        group_warps=[f(f"g{g}_warp.nii.gz") for g in range(n_g)],
        group_links=[f(f"g{g}_link.mat") for g in range(n_g)],
        group_jacobians=[f(f"g{g}_jac.nii.gz") for g in range(n_g)],
        group_fields=[f(f"g{g}_field.nii.gz") for g in range(n_g)],
        group_in_session=[f(f"g{g}_ins.nii.gz") for g in range(n_g)],
        group_ref_to_topup=[None] * n_g,
        group_topup_files=[[f(f"g{g}_topup.log")] for g in range(n_g)],
        group_summary=f("field_groups.json", "[]"),
    ), n_r


@pytest.mark.parametrize("layout", [THREE_BLIPS, ["blip", "bold", "bold"]])
def test_published_group_files(tmp_path, layout):
    from dofmricnap.derivatives import GROUPED_MOTION_COLUMNS, MOTION_COLUMNS, publish_derivatives

    ses = _session(tmp_path, layout)
    plan = _plan(ses, sdc_fields="nearest")
    out, n_runs = _fake_outputs(tmp_path, plan)
    settings = PreprocConfig.from_dict({"sdc_fields": "nearest"}).as_dict()
    dst = publish_derivatives(out, tmp_path / "deriv", tmp_path / "bids", "01", "01", settings)
    pre = "sub-01_ses-01"
    labels = [g["label"] for g in plan["field_groups"]]
    grouped = len(labels) > 1
    for lab in labels:
        for rel in (f"{pre}_fmapid-{lab}_desc-distorted_boldref.nii.gz",
                    f"{pre}_fmapid-{lab}_desc-undistorted_boldref.nii.gz",
                    f"{pre}_fmapid-{lab}_desc-sdc_jacobian.nii.gz",
                    f"xfm/{pre}_fmapid-{lab}_desc-link_xfm.mat",
                    f"xfm/{pre}_fmapid-{lab}_desc-postmat_xfm.mat",
                    f"topup/fmapid-{lab}/{'g%d_topup.log' % labels.index(lab)}"):
            assert (dst / rel).exists() == grouped, rel
    assert (dst / f"{pre}_desc-fieldgroups.json").exists() == grouped
    assert (dst / "xfm" / f"{pre}_desc-postmat_xfm.mat").exists()      # session level, always
    for run in plan["runs"]:
        stem = run["name"].replace("_bold.nii.gz", "")
        meta = json.loads((dst / "func" / f"{stem}_desc-preproc_bold.json").read_text())
        motion = json.loads((dst / "func" / f"{stem}_desc-motion_timeseries.json").read_text())
        if grouped:
            g = plan["field_groups"][run["field_group"]]
            assert meta["FieldGroup"] == g["label"] and meta["FieldGroupReference"] == g["reference"]["name"]
            assert meta["FieldMapScans"] == [g["topup"]["opposite"]["name"]]
            assert f"field group {g['label']}" in meta["Description"]
            assert motion == GROUPED_MOTION_COLUMNS
        else:
            assert "FieldGroup" not in meta and motion == MOTION_COLUMNS
    assert n_runs == len(plan["runs"])
