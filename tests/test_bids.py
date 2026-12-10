import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from dofmricnap.bids import IngestConfig, build_session, publish_bids, task_label_from_description
from synth import make_affine, save_nifti

SHAPE = (16, 16, 8)
AFF = make_affine(SHAPE, (2.5, 2.5, 2.5))
EPI = {"ScanningSequence": "EP", "SequenceName": "epfid2d1_16", "TotalReadoutTime": 0.03,
       "RepetitionTime": 1.5, "ImageType": ["ORIGINAL", "PRIMARY", "M", "ND", "MOSAIC"],
       "ConversionSoftwareVersion": "v1.0.20261029"}


def _epi(n_signal, n_noise, seed):
    rng = np.random.default_rng(seed)
    i, j, k = np.meshgrid(*[np.arange(s) for s in SHAPE], indexing="ij")
    blob = 800.0 * np.exp(-((i - 8) ** 2 + (j - 8) ** 2) / 20.0)
    vols = [blob + rng.rayleigh(15.0, SHAPE) for _ in range(n_signal)]
    vols += [rng.rayleigh(15.0, SHAPE) for _ in range(n_noise)]
    return np.stack(vols, axis=3) if len(vols) > 1 else vols[0]


def _series(root, label, data, meta, name=None):
    d = Path(root) / label
    d.mkdir(parents=True)
    name = name or label
    save_nifti(np.asarray(data), AFF, d / f"{name}.nii.gz", tr=meta.get("RepetitionTime"),
               dtype=np.int16)
    (d / f"{name}.json").write_text(json.dumps(meta))
    return str(d)


@pytest.fixture
def conversions(tmp_path):
    root = tmp_path / "conv"
    s = []
    s.append(_series(root, "1-localizer", _epi(1, 0, 1)[..., :3], {
        "SeriesNumber": 1, "SeriesDescription": "localizer", "ScanningSequence": "GR",
        "SequenceName": "*fl2d1", "ImageType": ["ORIGINAL", "PRIMARY", "M", "ND"]}))
    s.append(_series(root, "2-T1_mprage", _epi(1, 0, 2), {
        "SeriesNumber": 2, "SeriesDescription": "T1_mprage_sag", "ScanningSequence": "GR_IR",
        "SequenceName": "*tfl3d1_16ns", "ImageType": ["ORIGINAL", "PRIMARY", "M", "ND", "NORM"]}))
    s.append(_series(root, "3-bold_SBRef", _epi(1, 0, 3), {
        **EPI, "SeriesNumber": 3, "SeriesDescription": "cmrr_mbep2d_bold_retinotopy_AP_SBRef",
        "PhaseEncodingDirection": "j-"}))
    s.append(_series(root, "4-bold", _epi(22, 2, 4), {
        **EPI, "SeriesNumber": 4, "SeriesDescription": "cmrr_mbep2d_bold_retinotopy_AP",
        "PhaseEncodingDirection": "j-"}))
    s.append(_series(root, "5-bold", _epi(22, 2, 5), {
        **EPI, "SeriesNumber": 5, "SeriesDescription": "cmrr_mbep2d_bold_retinotopy_AP",
        "PhaseEncodingDirection": "j-"}))
    s.append(_series(root, "6-bold_phase", _epi(24, 0, 6), {
        **EPI, "SeriesNumber": 6, "SeriesDescription": "cmrr_mbep2d_bold_retinotopy_AP",
        "PhaseEncodingDirection": "j-", "ImageType": ["ORIGINAL", "PRIMARY", "P", "ND"]}))
    s.append(_series(root, "7-MoCo", _epi(24, 0, 7), {
        **EPI, "SeriesNumber": 7, "SeriesDescription": "MoCoSeries", "PhaseEncodingDirection": "j-",
        "ImageType": ["DERIVED", "PRIMARY", "M", "ND", "MOCO"]}))
    s.append(_series(root, "8-PA_CAL", _epi(3, 2, 8), {
        **EPI, "SeriesNumber": 8, "SeriesDescription": "cmrr_mbep2d_bold_PA_CAL",
        "PhaseEncodingDirection": "j"}))
    s.append(_series(root, "9-MT", _epi(24, 0, 9), {
        **EPI, "SeriesNumber": 9, "SeriesDescription": "cmrr_mbep2d_bold_MT_localizer_AP",
        "PhaseEncodingDirection": "j-"}))
    s.append(_series(root, "10-se_AP", _epi(3, 0, 10), {
        **EPI, "SeriesNumber": 10, "SeriesDescription": "se_epi_AP", "PhaseEncodingDirection": "j-"}))
    return s


def _table(ses):
    lines = (ses / "sub-01_ses-01_conversion.tsv").read_text().splitlines()
    head = lines[0].split("\t")
    rows = (dict(zip(head, ln.split("\t"))) for ln in lines[1:])
    return {int(r["series_number"]): r for r in rows if r["series_number"] != "n/a"}


def test_task_labels():
    assert task_label_from_description("cmrr_mbep2d_bold_0p8iso_retinotopy_AP") == "retinotopy"
    assert task_label_from_description("fMRI_rest_PA") == "rest"
    assert task_label_from_description("ep2d_bold_moco") == "task"
    assert task_label_from_description("cmrr_mbep2d_bold_MT_localizer_AP") == "mtlocalizer"
    assert task_label_from_description("Retinotopy_run1_mb4_p2") == "retinotopy"


def test_build_session_classifies_names_and_splits_noise(tmp_path, conversions):
    out = tmp_path / "bids"
    summary = build_session(conversions, out, "01", "01")
    ses = out / "sub-01" / "ses-01"
    t = _table(ses)
    roles = {n: r["role"] for n, r in t.items()}
    assert roles == {1: "skip", 2: "T1w", 3: "sbref", 4: "bold", 5: "bold", 6: "phase",
                     7: "skip", 8: "fmap", 9: "bold", 10: "fmap"}
    names = {n: r["bids_name"] for n, r in t.items()}
    assert names[2] == "anat/sub-01_ses-01_T1w.nii.gz"
    assert names[3] == "func/sub-01_ses-01_task-retinotopy_run-01_sbref.nii.gz"
    assert names[4] == "func/sub-01_ses-01_task-retinotopy_run-01_bold.nii.gz"
    assert names[5] == "func/sub-01_ses-01_task-retinotopy_run-02_part-mag_bold.nii.gz"
    assert names[6] == "func/sub-01_ses-01_task-retinotopy_run-02_part-phase_bold.nii.gz"
    assert names[8] == "fmap/sub-01_ses-01_dir-PA_run-01_epi.nii.gz"
    assert names[9] == "func/sub-01_ses-01_task-mtlocalizer_run-01_bold.nii.gz"
    assert names[10] == "fmap/sub-01_ses-01_dir-AP_run-01_epi.nii.gz"

    # trailing noise volumes split off (BOLD 22 + 2, fmap 3 + 2; phase follows magnitude)
    def nvol(rel):
        return nib.load(ses / rel).shape[3]
    assert nvol(names[4]) == 22 and nvol(names[4].replace("_bold", "_noRF")) == 2
    assert nvol(names[6]) == 22
    assert nvol(names[8]) == 3 and nvol(names[8].replace("_epi", "_noRF")) == 2
    assert nvol(names[9]) == 24
    assert summary["noise_volumes"] == {names[4]: 2, names[5]: 2, names[6]: 2, names[8]: 2}

    side = lambda rel: json.loads((ses / rel.replace(".nii.gz", ".json")).read_text())  # noqa: E731
    assert side(names[4])["TaskName"] == "retinotopy"
    assert side(names[4])["NumberOfTrailingNoiseVolumesRemoved"] == 2
    assert side(names[4])["B0FieldSource"] == "ses01pepolar01"
    pa, ap = side(names[8]), side(names[10])
    assert pa["B0FieldIdentifier"] == ap["B0FieldIdentifier"] == "ses01pepolar01"
    assert "B0FieldIdentifier" not in side(names[4])     # a pair estimates the field by itself
    assert sorted(pa["IntendedFor"]) == sorted(f"ses-01/{names[n]}" for n in (4, 5, 9))

    assert (out / "dataset_description.json").exists()
    assert (out / "participants.tsv").read_text() == "participant_id\nsub-01\n"
    raw = out / "sourcedata" / "dcm2niix" / "sub-01" / "ses-01"
    assert sorted(p.name for p in raw.iterdir()) == sorted(Path(c).name for c in conversions)
    scans = (ses / "sub-01_ses-01_scans.tsv").read_text().splitlines()
    assert scans[0].startswith("filename\tacq_time")
    assert any(ln.startswith("func/sub-01_ses-01_task-retinotopy_run-01_noRF.nii.gz") for ln in scans)


def test_config_overrides(tmp_path, conversions):
    cfg = IngestConfig.from_dict({"tasks": {"(?i)retinotopy": "ret"}, "series": {9: "skip"}})
    build_session(conversions, tmp_path / "bids", "01", "01", cfg)
    t = _table(tmp_path / "bids" / "sub-01" / "ses-01")
    assert t[4]["bids_name"] == "func/sub-01_ses-01_task-ret_run-01_bold.nii.gz"
    assert t[9]["role"] == "skip"
    with pytest.raises(ValueError):
        IngestConfig.from_dict({"tasks": {"x": "not-ok"}})
    with pytest.raises(ValueError):
        IngestConfig.from_dict({"nonsense": 1})


def test_task_rule_does_not_turn_a_short_scan_into_bold(tmp_path, conversions):
    # the rule matches the 5-volume PA_CAL scan's name too, but it is too short for BOLD
    cfg = IngestConfig.from_dict({"tasks": {"(?i)mbep2d": "ret"}})
    build_session(conversions, tmp_path / "bids", "01", "01", cfg)
    t = _table(tmp_path / "bids" / "sub-01" / "ses-01")
    assert t[8]["role"] == "fmap" and t[4]["bids_name"].endswith("task-ret_run-01_bold.nii.gz")


def test_long_reverse_wedge_run_stays_bold_and_hints_force_fmap(tmp_path):
    root = tmp_path / "conv"
    conv = [_series(root, "4-wedge", _epi(24, 0, 4), {
        **EPI, "SeriesNumber": 4, "SeriesDescription": "cmrr_bold_wedge_reverse_AP",
        "PhaseEncodingDirection": "j-"})]
    build_session(conv, tmp_path / "a", "01", "01")
    assert _table(tmp_path / "a" / "sub-01" / "ses-01")[4]["role"] == "bold"
    build_session(conv, tmp_path / "b", "01", "01", IngestConfig.from_dict({"fmap_hints": ["wedge"]}))
    assert _table(tmp_path / "b" / "sub-01" / "ses-01")[4]["role"] == "fmap"


def test_sbref_of_an_aborted_run_is_not_attached_to_the_next_run(tmp_path):
    root = tmp_path / "conv"
    desc = "cmrr_mbep2d_bold_task_AP"
    conv = [
        _series(root, "3-sbref", _epi(1, 0, 3), {**EPI, "SeriesNumber": 3, "SeriesDescription": desc + "_SBRef",
                                                 "PhaseEncodingDirection": "j-"}),
        _series(root, "5-sbref", _epi(1, 0, 5), {**EPI, "SeriesNumber": 5, "SeriesDescription": desc + "_SBRef",
                                                 "PhaseEncodingDirection": "j-"}),
        _series(root, "6-bold", _epi(24, 0, 6), {**EPI, "SeriesNumber": 6, "SeriesDescription": desc,
                                                 "PhaseEncodingDirection": "j-"}),
    ]
    build_session(conv, tmp_path / "bids", "01", "01")
    t = _table(tmp_path / "bids" / "sub-01" / "ses-01")
    assert t[3]["role"] == "skip" and "followed by series 5" in t[3]["reason"]
    assert t[5]["bids_name"] == "func/sub-01_ses-01_task-task_run-01_sbref.nii.gz"


def test_phase_sidecar_has_taskname_and_lone_reverse_scan_tags_a_bold_run(tmp_path, conversions):
    keep = [c for c in conversions if not Path(c).name.startswith("10-")]   # no AP partner
    build_session(keep, tmp_path / "bids", "01", "01")
    ses = tmp_path / "bids" / "sub-01" / "ses-01"
    side = lambda rel: json.loads((ses / rel.replace(".nii.gz", ".json")).read_text())  # noqa: E731
    assert side("func/sub-01_ses-01_task-retinotopy_run-02_part-phase_bold.nii.gz")["TaskName"] == "retinotopy"
    pa = side("fmap/sub-01_ses-01_dir-PA_run-01_epi.nii.gz")
    run2 = side("func/sub-01_ses-01_task-retinotopy_run-02_part-mag_bold.nii.gz")
    mt = side("func/sub-01_ses-01_task-mtlocalizer_run-01_bold.nii.gz")
    # the BOLD run nearest the lone PA scan (series 9 vs 8) contributes to its field estimate
    assert mt.get("B0FieldIdentifier") == pa["B0FieldIdentifier"] and "B0FieldIdentifier" not in run2
    assert run2["B0FieldSource"] == pa["B0FieldIdentifier"]


def test_session_like_a_real_7t_session(tmp_path):
    """The naming of a real 7T session (an orientation task): a reverse-PE
    'BlipReverse' scan, two aborted starts of Run01 (24 and 18 of 198 volumes, same name and
    phase encoding as the real Run01), runs whose names carry no task, an MP2RAGE named
    't1_mp2r_...' with gradient-distortion-uncorrected '_ND' twins and DERIVED UNI images."""
    root = tmp_path / "conv"
    run = "Run{:02d}_1p8mm_MB2_iPAT3_TR1p5_198"
    epi = {**EPI, "SequenceName": "epfid2d1_120", "TotalReadoutTime": 0.0404597, "EchoTime": 0.0222,
           "ImageType": ["ORIGINAL", "PRIMARY", "M", "MB", "ND", "MOSAIC", "MAGNITUDE"]}
    mp2r = {"ScanningSequence": "GR\\IR", "SequenceName": "*tfl3d1_16"}
    conv = [
        _series(root, "1", _epi(1, 0, 1), {"SeriesNumber": 1, "SeriesDescription": "localizer",
                                           "ScanningSequence": "GR", "SequenceName": "*qfl2d1",
                                           "ImageType": ["ORIGINAL", "PRIMARY", "M", "ND"]}),
        _series(root, "3", _epi(15, 0, 3), {**epi, "SeriesNumber": 3, "PhaseEncodingDirection": "j-",
                                            "SeriesDescription": "BlipReverse_1p8mm_MB2_iPAT3_TR1p5"}),
        _series(root, "4", _epi(24, 0, 4), {**epi, "SeriesNumber": 4, "PhaseEncodingDirection": "j",
                                            "SeriesDescription": run.format(1)}),
        _series(root, "5", _epi(18, 0, 5), {**epi, "SeriesNumber": 5, "PhaseEncodingDirection": "j",
                                            "SeriesDescription": run.format(1)}),
    ]
    for k, sn in enumerate((6, 7, 8), start=1):
        conv.append(_series(root, str(sn), _epi(198, 0, sn), {
            **epi, "SeriesNumber": sn, "PhaseEncodingDirection": "j", "SeriesDescription": run.format(k)}))
    for sn, desc, it in (
            (22, "t1_mp2r_ax_p3_0p5mm_v2_INV1_ND", ["ORIGINAL", "PRIMARY", "M", "ND"]),
            (23, "t1_mp2r_ax_p3_0p5mm_v2_UNI_Images_ND", ["DERIVED", "PRIMARY", "M", "ND", "UNI"]),
            (24, "t1_mp2r_ax_p3_0p5mm_v2_INV2_ND", ["ORIGINAL", "PRIMARY", "M", "ND"]),
            (25, "t1_mp2r_ax_p3_0p5mm_v2_INV1", ["ORIGINAL", "PRIMARY", "M", "DIS3D", "DIS2D"]),
            (26, "t1_mp2r_ax_p3_0p5mm_v2_INV2", ["ORIGINAL", "PRIMARY", "M", "DIS3D", "DIS2D"]),
            (27, "t1_mp2r_ax_p3_0p5mm_v2_UNI_Images", ["DERIVED", "PRIMARY", "M", "UNI", "DIS3D"])):
        conv.append(_series(root, str(sn), _epi(1, 0, sn), {**mp2r, "SeriesNumber": sn,
                                                            "SeriesDescription": desc, "ImageType": it}))
    assert task_label_from_description(run.format(1)) == "task"       # nothing names the task
    build_session(conv, tmp_path / "bids", "001", "01", IngestConfig.from_dict({"default_task": "ori"}))
    ses = tmp_path / "bids" / "sub-001" / "ses-01"
    lines = (ses / "sub-001_ses-01_conversion.tsv").read_text().splitlines()
    head = lines[0].split("\t")
    t = {}
    for ln in lines[1:]:
        r = dict(zip(head, ln.split("\t")))
        t[int(r["series_number"])] = r
    names = {n: r["bids_name"] for n, r in t.items()}
    assert t[1]["role"] == "skip"
    assert names[3] == "fmap/sub-001_ses-01_dir-AP_run-01_epi.nii.gz"
    for n, total in ((4, 24), (5, 18)):
        assert t[n]["role"] == "skip" and f"aborted run ({total} of 198" in t[n]["reason"]
    for k, sn in enumerate((6, 7, 8), start=1):
        assert names[sn] == f"func/sub-001_ses-01_task-ori_run-{k:02d}_bold.nii.gz"
    assert names[22] == "anat/sub-001_ses-01_rec-nd_inv-1_MP2RAGE.nii.gz"
    assert names[23] == "anat/sub-001_ses-01_rec-nd_UNIT1.nii.gz"
    assert names[24] == "anat/sub-001_ses-01_rec-nd_inv-2_MP2RAGE.nii.gz"
    assert names[25] == "anat/sub-001_ses-01_inv-1_MP2RAGE.nii.gz"
    assert names[26] == "anat/sub-001_ses-01_inv-2_MP2RAGE.nii.gz"
    assert names[27] == "anat/sub-001_ses-01_UNIT1.nii.gz"
    side = lambda rel: json.loads((ses / rel.replace(".nii.gz", ".json")).read_text())  # noqa: E731
    run1 = side(names[6])
    assert run1["TaskName"] == "ori"
    assert run1["B0FieldIdentifier"] == side(names[3])["B0FieldIdentifier"]  # contributes to TOPUP
    with pytest.raises(ValueError, match="letters and digits"):
        IngestConfig.from_dict({"default_task": "ori task"})


def test_b1_and_t2star_maps_are_not_anatomicals(tmp_path):
    root = tmp_path / "conv"
    conv = [
        _series(root, "2-b1", _epi(1, 0, 2), {"SeriesNumber": 2, "SeriesDescription": "tfl_b1map",
                                              "SequenceName": "*tfl2d1_16", "ImageType": ["ORIGINAL", "PRIMARY", "M"]}),
        _series(root, "3-t2s", _epi(1, 0, 3), {"SeriesNumber": 3, "SeriesDescription": "t2star_swi",
                                               "SequenceName": "*swi3d1r", "ImageType": ["ORIGINAL", "PRIMARY", "M"]}),
    ]
    build_session(conv, tmp_path / "bids", "01", "01")
    t = _table(tmp_path / "bids" / "sub-01" / "ses-01")
    assert t[2]["role"] == "skip" and t[3]["role"] == "skip"


def test_labels_must_be_alphanumeric(tmp_path, conversions):
    with pytest.raises(ValueError):
        build_session(conversions, tmp_path / "bids", "sub_01", "01")


def test_publish_merges_and_refuses_overwrite(tmp_path, conversions):
    src = tmp_path / "bids"
    build_session(conversions, src, "01", "01")
    root = tmp_path / "root"
    publish_bids(src, root, "01", "01")
    assert (root / "sub-01" / "ses-01" / "func").is_dir()
    assert (root / "sourcedata" / "dcm2niix" / "sub-01" / "ses-01").is_dir()
    with pytest.raises(FileExistsError):
        publish_bids(src, root, "01", "01")
    publish_bids(src, root, "01", "01", overwrite=True)
    src2 = tmp_path / "bids2"
    build_session(conversions, src2, "02", "01")
    publish_bids(src2, root, "02", "01")
    assert (root / "participants.tsv").read_text().splitlines() == ["participant_id", "sub-01", "sub-02"]
