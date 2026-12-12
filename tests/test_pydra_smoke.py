"""Pydra wiring with stand-in FSL tools: CLI end to end, the parallel worker, caching.

Needs Pydra (skipped without it). Seconds, no FSL needed.
"""

import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

pydra = pytest.importorskip("pydra")
pytestmark = pytest.mark.pydra

from dofmricnap import cli  # noqa: E402
from dofmricnap.plan import PreprocConfig  # noqa: E402
from synth import (  # noqa: E402
    coarse_phantom, make_affine, make_bids_session, make_fake_xnat_archive, rigid, simulate_epi,
)

SHAPE, VOX = (16, 16, 8), (10.0, 10.0, 10.0)
EPI = {"ScanningSequence": "EP", "SequenceName": "epfid2d1_16", "TotalReadoutTime": 0.05,
       "RepetitionTime": 2.0, "ImageType": ["ORIGINAL", "PRIMARY", "M", "ND", "MOSAIC"],
       "ConversionSoftwareVersion": "fake"}


def _archive(tmp_path):
    ph, aff, rng = coarse_phantom(), make_affine(SHAPE, VOX), np.random.default_rng(0)

    def epi(n, sign, n_noise=0):
        vols = [simulate_epi(ph, SHAPE, aff, rigid(0.3 * t), sign, 0.05, 1.0, rng) for t in range(n)]
        vols += [rng.rayleigh(1.0, SHAPE) for _ in range(n_noise)]
        return np.stack(vols, axis=3)

    def s(sid, typ, desc, data, **meta):
        return {"id": sid, "type": typ, "name": f"{sid}_{typ}", "data": data, "affine": aff,
                "zooms": VOX, "meta": {"SeriesNumber": int(sid), "SeriesDescription": desc, **meta}}

    series = [
        s("1", "localizer", "localizer", epi(1, -1)[..., 0], ScanningSequence="GR",
          SequenceName="*fl2d1", ImageType=["ORIGINAL", "PRIMARY", "M", "ND"]),
        s("2", "bold", "cmrr_mbep2d_bold_synth_AP", epi(22, -1, 2), **EPI, PhaseEncodingDirection="j-"),
        s("3", "bold", "cmrr_mbep2d_bold_synth_AP", epi(22, -1, 2), **EPI, PhaseEncodingDirection="j-"),
        s("4", "cal", "cmrr_mbep2d_bold_PA_CAL", epi(3, +1, 2), **EPI, PhaseEncodingDirection="j"),
    ]
    return make_fake_xnat_archive(tmp_path / "session.tgz", series)


def _calls(log):
    return [json.loads(ln)[0] for ln in log.read_text().splitlines()] if log.exists() else []


def test_cli_run_end_to_end_and_cache(fake_fsl, tmp_path):
    arc = _archive(tmp_path)
    bids, work = tmp_path / "bids", tmp_path / "work"
    argv = ["run", str(arc), "--subject", "01", "--session", "01", "--bids-dir", str(bids),
            "--work-dir", str(work), "--worker", "debug"]
    assert cli.main(argv) == 0
    ses = bids / "sub-01" / "ses-01"
    for r in ("01", "02"):
        assert nib.load(ses / "func" / f"sub-01_ses-01_task-synth_run-{r}_bold.nii.gz").shape[3] == 22
        assert nib.load(ses / "func" / f"sub-01_ses-01_task-synth_run-{r}_noRF.nii.gz").shape[3] == 2
    assert nib.load(ses / "fmap" / "sub-01_ses-01_dir-PA_run-01_epi.nii.gz").shape[3] == 3
    der = bids / "derivatives" / "dofmricnap" / "sub-01" / "ses-01"
    plan = json.loads((der / "sub-01_ses-01_desc-plan.json").read_text())
    assert plan["scheme"] == "reverse" and len(plan["runs"]) == 2
    for r in ("01", "02"):
        stem = der / "func" / f"sub-01_ses-01_task-synth_run-{r}"
        img = nib.load(f"{stem}_desc-preproc_bold.nii.gz")
        assert img.shape == SHAPE + (22,) and img.header.get_zooms()[3] == pytest.approx(2.0)
        assert len(Path(f"{stem}_desc-motion_timeseries.tsv").read_text().splitlines()) == 23
        assert len(list(Path(f"{stem}_desc-flirt_xfm").iterdir())) == 22
    for f in ("desc-sdc_warp.nii.gz", "desc-premat_xfm.mat", "desc-postmat_xfm.mat"):
        assert (der / "xfm" / f"sub-01_ses-01_{f}").exists()
    assert (der / "sub-01_ses-01_desc-undistorted_boldref.nii.gz").exists()
    assert (der / "topup" / "topup_datain.txt").exists()

    # a second run finds everything in the cache: no tool is called again, whether the BIDS
    # session is rebuilt from the archive (--overwrite-bids) or reused as it is
    n_calls = len(_calls(fake_fsl))
    assert cli.main(argv + ["--overwrite", "--overwrite-bids"]) == 0
    assert cli.main(argv + ["--overwrite"]) == 0
    assert len(_calls(fake_fsl)) == n_calls
    # without --overwrite the existing derivatives are not replaced (checked before computing)
    with pytest.raises(SystemExit, match="exists"):
        cli.main(argv)

    # motion correction only
    argv2 = ["preprocess", "--bids-dir", str(bids), "--subject", "01", "--session", "01",
             "--work-dir", str(work), "--worker", "debug", "--deriv-dir", str(tmp_path / "moco"),
             "--no-sdc"]
    assert cli.main(argv2) == 0
    der2 = tmp_path / "moco" / "sub-01" / "ses-01"
    assert json.loads((der2 / "sub-01_ses-01_desc-plan.json").read_text())["scheme"] == "none"
    assert not (der2 / "xfm" / "sub-01_ses-01_desc-sdc_warp.nii.gz").exists()


def test_ingest_dry_run_writes_nothing(fake_fsl, tmp_path, capsys):
    arc = _archive(tmp_path)
    bids = tmp_path / "bids"
    assert cli.main(["ingest", str(arc), "--subject", "01", "--session", "01", "--bids-dir",
                     str(bids), "--work-dir", str(tmp_path / "work"), "--worker", "debug",
                     "--dry-run"]) == 0
    assert not bids.exists()
    out = capsys.readouterr().out
    assert "func/sub-01_ses-01_task-synth_run-01_bold.nii.gz" in out and "localizer" in out


def test_parallel_worker_pair_scheme(fake_fsl, tmp_path):
    from dofmricnap.workflows import Preprocess, session_fingerprint

    info = make_bids_session(tmp_path / "bids", coarse_phantom(), scheme="pair", shape=SHAPE, vox=VOX,
                             n_vols=6, noise=1.0)
    ses = info["session_dir"]
    wf = Preprocess(session_dir=str(ses), subject="01", session="01",
                    settings=PreprocConfig(reference_volumes=4).as_dict(),
                    fingerprint=session_fingerprint(ses))
    out = wf(cache_root=tmp_path / "cache", worker="cf", n_procs=2)
    assert out.plan["scheme"] == "pair"
    assert len(out.preproc_bold) == 1 and len(out.mats[0]) == 6 and len(out.premats[0]) == 6
    assert nib.load(out.preproc_bold[0]).shape == SHAPE + (6,)
    assert out.ref_to_topup is not None
    names = sorted(Path(str(f)).name for f in out.topup_files)
    assert names == sorted(["topup_imain.nii.gz", "topup_datain.txt", "topup_fieldcoef.nii.gz",
                            "topup_movpar.txt", "topup_field.nii.gz", "topup_corrected.nii.gz",
                            "topup.log", "topup_info.json"])


def test_pe_correction_and_spm_unwarp_through_pydra(fake_fsl, fake_matlab, tmp_path, capsys):
    """The motion options through the CLI and Pydra: the per-run phase-encode fit (on by
    default since 2026-12-10, published next to each run), --no-pe-correction, and
    --motion-correction spm_unwarp (one SPM task for all runs; stand-in MATLAB), which turns
    the per-run fit off by itself; then the mrTools export of the latter."""
    make_bids_session(tmp_path / "bids", coarse_phantom(), scheme="reverse", shape=SHAPE, vox=VOX,
                      n_vols=6, noise=1.0)
    bids, work = tmp_path / "bids", tmp_path / "work"
    base = ["preprocess", "--bids-dir", str(bids), "--subject", "01", "--session", "01",
            "--work-dir", str(work), "--worker", "debug"]
    stem = "sub-01_ses-01_task-synth_run-01"

    assert cli.main(base + ["--deriv-dir", str(tmp_path / "default")]) == 0      # no flag: on
    assert "per-run phase-encode correction: on" in capsys.readouterr().out
    func = tmp_path / "default" / "sub-01" / "ses-01" / "func"
    report = json.loads((func / f"{stem}_desc-pecorr.json").read_text())
    # fitted (and applied, or refused with a reason: on 10-mm voxels either may happen)
    assert report["enabled"] and "applied" in report and (len(report.get("g", [])) == 3 or report["reason"])
    assert (func / f"{stem}_desc-pecorr_xfm.mat").exists()
    meta = json.loads((func / f"{stem}_desc-preproc_bold.json").read_text())
    assert meta["MotionCorrection"] == "flirt" and meta["PhaseEncodeCorrection"]
    assert len(list((func / f"{stem}_desc-flirt_xfm").iterdir())) == 6
    # --pe-correction says the same as the default: the same tasks, found in the cache
    n_calls = len(_calls(fake_fsl))
    assert cli.main(base + ["--deriv-dir", str(tmp_path / "pe"), "--pe-correction"]) == 0
    assert len(_calls(fake_fsl)) == n_calls

    assert cli.main(base + ["--deriv-dir", str(tmp_path / "off"), "--no-pe-correction"]) == 0
    assert "per-run phase-encode correction: off" in capsys.readouterr().out
    func0 = tmp_path / "off" / "sub-01" / "ses-01" / "func"
    assert not (func0 / f"{stem}_desc-pecorr_xfm.mat").exists()
    assert json.loads((func0 / f"{stem}_desc-preproc_bold.json").read_text())["PhaseEncodeCorrection"] is None

    matlab, spm_dir = fake_matlab
    cfg = tmp_path / "spm.yaml"
    cfg.write_text(f"preprocess:\n  matlab: {matlab}\n  spm_dir: {spm_dir}\n")
    assert cli.main(base + ["--deriv-dir", str(tmp_path / "spm"), "--motion-correction",
                            "spm_unwarp", "--config", str(cfg)]) == 0
    assert "per-run phase-encode correction: off" in capsys.readouterr().out
    der = tmp_path / "spm" / "sub-01" / "ses-01"
    assert not (der / "func" / f"{stem}_desc-pecorr_xfm.mat").exists()
    assert len(list((der / "func" / f"{stem}_desc-spm_xfm").iterdir())) == 6
    assert not (der / "func" / f"{stem}_desc-flirt_xfm").exists()
    for f in ("unwarp_ds.mat", "vdm5_reference.nii", "spm_unwarp_config.json", "mats_final.txt"):
        assert (der / "spm" / f).exists(), f
    meta = json.loads((der / "func" / f"{stem}_desc-preproc_bold.json").read_text())
    assert meta["MotionCorrection"] == "spm_unwarp" and "SPM Realign & Unwarp" in meta["Description"]
    img = nib.load(der / "func" / f"{stem}_desc-preproc_bold.nii.gz")
    assert img.shape == SHAPE + (6,) and np.isfinite(np.asarray(img.dataobj)).all()
    assert cli.main(["mrtools", "--bids-dir", str(bids), "--subject", "01", "--session", "01",
                     "--deriv-dir", str(tmp_path / "spm"), "--out", str(tmp_path / "mrt")]) == 0
    assert len(list((tmp_path / "mrt" / "Raw" / "TSeries").glob("*.mat"))) == 1


# ----------------------------------------------------------------------------- field groups
def _layout_session(tmp_path, layout):
    from synth import make_layout_session

    return make_layout_session(tmp_path / "bids", coarse_phantom(), layout, shape=SHAPE, vox=VOX,
                               n_vols=5, noise=1.0)


def _same_files(a: Path, b: Path):
    """Two derivative folders hold the same results (images by value, text by content)."""
    names = sorted(p.relative_to(a) for p in a.rglob("*") if p.is_file())
    assert names == sorted(p.relative_to(b) for p in b.rglob("*") if p.is_file())
    for rel in names:
        if rel.name.endswith(".nii.gz"):
            assert np.array_equal(np.asarray(nib.load(a / rel).dataobj),
                                  np.asarray(nib.load(b / rel).dataobj)), rel
        elif rel.name.endswith(("desc-plan.json", "desc-preproc_bold.json")):
            continue                          # they record the setting itself
        else:
            assert (a / rel).read_bytes() == (b / rel).read_bytes(), rel


def test_fields_with_pair_scans_and_a_middle_reference(fake_fsl, tmp_path):
    """Pair-scheme groups need no half references (a one-volume reference made `fields` fail,
    review 2026-12-12); their odd half is moved into the even half's frame by a FLIRT of the
    same-polarity scan's volume 1 to its volume 0."""
    _layout_session(tmp_path, ["pair", "bold", "bold", "pair", "bold", "bold"])
    cfg = tmp_path / "middle.yaml"
    cfg.write_text("preprocess:\n  reference_method: middle\n")
    assert cli.main(["fields", "--bids-dir", str(tmp_path / "bids"), "--subject", "01",
                     "--session", "01", "--work-dir", str(tmp_path / "work"), "--worker", "debug",
                     "--config", str(cfg), "--out", str(tmp_path / "fields")]) == 0
    rep = json.loads((tmp_path / "fields" / "fields_report.json").read_text())
    assert [g["split_half"]["available"] for g in rep["groups"]] == [True, True]
    calls = [json.loads(ln) for ln in fake_fsl.read_text().splitlines()]
    odd_to_even = [c for c in calls if c[0] == "flirt" and c[c.index("-in") + 1].endswith("volume_0001.nii.gz")]
    assert len(odd_to_even) == 2
    assert all(c[c.index("-ref") + 1].endswith("volume_0000.nii.gz") for c in odd_to_even)


def test_sdc_fields_nearest_with_one_scan_is_the_single_field(fake_fsl, tmp_path, capsys):
    """One field-map scan: --sdc-fields nearest computes exactly what the single field does
    (other cache entries, the same numbers and the same published files)."""
    _layout_session(tmp_path, ["blip", "bold", "bold"])
    base = ["preprocess", "--bids-dir", str(tmp_path / "bids"), "--subject", "01", "--session",
            "01", "--work-dir", str(tmp_path / "work"), "--worker", "debug"]
    assert cli.main(base + ["--deriv-dir", str(tmp_path / "one")]) == 0
    assert cli.main(base + ["--deriv-dir", str(tmp_path / "near"), "--sdc-fields", "nearest"]) == 0
    out = capsys.readouterr().out
    assert "one TOPUP field per field-map scan" in out and "so the session has one field" in out
    _same_files(tmp_path / "one" / "sub-01" / "ses-01", tmp_path / "near" / "sub-01" / "ses-01")


def test_sdc_fields_nearest_and_the_field_comparison(fake_fsl, tmp_path, capsys):
    """Three field-map scans: `fields` (TOPUP per scan + split halves, the report) and then
    `preprocess --sdc-fields nearest`, which finds the groups' TOPUPs in the cache; the
    published per-group files; the mrTools export of the result."""
    _layout_session(tmp_path, ["blip", "bold", "bold", "blip", "bold", "bold", "blip"])
    bids, work = tmp_path / "bids", tmp_path / "work"
    common = ["--bids-dir", str(bids), "--subject", "01", "--session", "01",
              "--work-dir", str(work), "--worker", "debug"]
    assert cli.main(["fields", *common, "--out", str(tmp_path / "fields")]) == 0
    rep = json.loads((tmp_path / "fields" / "fields_report.json").read_text())
    assert len(rep["groups"]) == 3 and len(rep["pairs"]) == 3
    assert all(g["split_half"]["available"] for g in rep["groups"])
    assert (tmp_path / "fields" / "fields_report.txt").read_text().startswith("dofmricnap fields")
    maps = tmp_path / "fields" / "maps"
    labels = [g["label"] for g in rep["groups"]]
    for lab in labels:
        assert (maps / f"boldref_undistorted_{lab}.nii.gz").exists()
        assert (maps / f"splithalf_{lab}_local_mm.nii.gz").exists()
    n_topup = sum(1 for c in _calls(fake_fsl) if c == "topup")
    assert n_topup == 3 * 3                    # each scan: the field and its two halves
    # --out must be new or empty
    with pytest.raises(SystemExit, match="empty"):
        cli.main(["fields", *common, "--out", str(tmp_path / "fields")])

    assert cli.main(["preprocess", *common, "--sdc-fields", "nearest"]) == 0
    assert sum(1 for c in _calls(fake_fsl) if c == "topup") == n_topup     # TOPUPs reused
    der = bids / "derivatives" / "dofmricnap" / "sub-01" / "ses-01"
    plan = json.loads((der / "sub-01_ses-01_desc-plan.json").read_text())
    assert [r["field_group"] for r in plan["runs"]] == [0, 1, 1, 2]
    for lab in labels:
        assert (der / "xfm" / f"sub-01_ses-01_fmapid-{lab}_desc-link_xfm.mat").exists()
        assert (der / f"sub-01_ses-01_fmapid-{lab}_desc-sdc_jacobian.nii.gz").exists()
    for run in plan["runs"]:
        stem = run["name"].replace("_bold.nii.gz", "")
        meta = json.loads((der / "func" / f"{stem}_desc-preproc_bold.json").read_text())
        assert meta["FieldGroup"] == labels[run["field_group"]]
        assert nib.load(der / "func" / f"{stem}_desc-preproc_bold.nii.gz").shape == SHAPE + (5,)
    assert cli.main(["mrtools", "--bids-dir", str(bids), "--subject", "01", "--session", "01",
                     "--out", str(tmp_path / "mrt")]) == 0
    assert len(list((tmp_path / "mrt" / "Raw" / "TSeries").glob("*.mat"))) == 4
    # spm_unwarp cannot use field groups: refused before anything runs
    with pytest.raises(SystemExit, match="sdc_fields"):
        cli.main(["preprocess", *common, "--sdc-fields", "nearest", "--motion-correction",
                  "spm_unwarp", "--deriv-dir", str(tmp_path / "x")])
