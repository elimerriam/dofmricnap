"""motion_correction: spm_unwarp (spm.py): conversions, options, discovery, and the step with a
stand-in MATLAB (tests/fakematlab.py). Real SPM runs in tests/test_spm_synthetic.py."""

import json
import os
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from dofmricnap import fslxfm, spm
from dofmricnap.plan import PlanError, PreprocConfig, plan_session
from synth import Phantom, fsl_true_matrix, make_affine, make_bids_session, rigid, save_nifti, coarse_phantom


def test_vdm_from_warp(tmp_path):
    shape, vox = (10, 12, 6), (2.0, 2.5, 3.0)
    aff = make_affine(shape, vox)
    ref = save_nifti(np.ones(shape), aff, tmp_path / "ref.nii.gz")
    w = np.zeros(shape + (3,))
    w[..., 1] = np.linspace(-5, 5, shape[1])[None, :, None]       # mm along j (FSL scaled y)
    w[..., 0] = 7.0                                               # not along PE: ignored
    warp = save_nifti(w, aff, tmp_path / "warp.nii.gz")
    out = spm.vdm_from_warp(warp, ref, str(tmp_path / "vdm5_ref.nii"))
    img = nib.load(out)
    assert out.endswith(".nii") and img.get_data_dtype() == np.float32
    assert np.allclose(np.asarray(img.dataobj), w[..., 1] / 2.5)  # voxels along j, same sign
    assert np.allclose(img.affine, aff) and int(img.header["sform_code"]) == 1
    with pytest.raises(spm.SpmError, match="warp on the reference grid"):
        spm.vdm_from_warp(ref, ref, str(tmp_path / "bad.nii"))


@pytest.mark.parametrize("radiological", [True, False])
def test_flirt_from_spm_known_motion(radiological):
    """SPM ends with each image's 1-based voxel-to-world matrix realigned to the reference;
    the conversion must give FLIRT's matrix of the same motion."""
    shape, vox = (40, 44, 20), (2.5, 2.5, 3.0)
    aff = make_affine(shape, vox, radiological)
    s = fslxfm.scaled_voxel_matrix(shape, vox, aff)
    t = np.eye(4)
    t[:3, 3] = -1.0
    mat_ref = aff @ t                                             # SPM's 1-based matrix
    for pose in (rigid(1.2, -0.8, 0.5, 2.0, -1.0, 1.5), rigid(-2.0, 0.3, 1.1, -1.5, 0.7, -2.2)):
        m_true = fsl_true_matrix(aff, shape, vox, pose, np.eye(4))
        v = np.linalg.inv(s) @ np.linalg.inv(m_true) @ s           # reference voxel -> source voxel
        one = np.eye(4)
        one[:3, 3] = 1.0
        mat_src = mat_ref @ one @ np.linalg.inv(v) @ np.linalg.inv(one)
        assert np.allclose(spm.flirt_from_spm(mat_ref, mat_src, s, s), m_true, atol=1e-9)


def test_spm_options():
    o = spm.spm_options(None, "bspline5")
    assert o["write"] == {"mask": 1, "wrap": [0, 0, 0], "interp": 5}       # no jm: SPM's is off
    assert o["realign"]["rtm"] == 0 and o["unwarp"]["fot"] == [4, 5]
    o = spm.spm_options({"unwarp": {"fot": [4, 5, 6], "noi": 3, "expround": "first",
                                    "basfcn": [10, 10, 8]}, "write": {"mask": 0}}, "spline")
    assert o["unwarp"]["fot"] == [4, 5, 6] and o["unwarp"]["noi"] == 3
    assert o["unwarp"]["expround"] == "First" and o["unwarp"]["basfcn"] == [10, 10, 8]
    assert o["write"]["interp"] == 3 and o["write"]["mask"] == 0
    assert spm.SPM_DEFAULTS["unwarp"]["noi"] == 5                 # the defaults are not changed
    for bad, msg in ((({"realign": {"nope": 1}}, "bspline5"), "unknown realign option"),
                     (({"warp": {}}, "bspline5"), "unknown group"),
                     ((None, "sinc"), "no SPM equivalent"),
                     (({"unwarp": {"fot": []}}, "bspline5"), "noi: 0"),       # SPM: [] -> [4 5]
                     (({"unwarp": {"expround": "mean"}}, "bspline5"), "Average, First or Last"),
                     (({"unwarp": {"basfcn": [12]}}, "bspline5"), "2 or 3 positive integers"),
                     (({"unwarp": {"noi": 2.5}}, "bspline5"), "integer"),
                     (({"realign": {"rtm": 1}}, "bspline5"), "register to the reference"),
                     (({"realign": {"quality": 0}}, "bspline5"), r"\(0, 1\]"),
                     (({"write": {"mask": 2}}, "bspline5"), "0 or 1"),
                     (({"write": {"wrap": [0, 1]}}, "bspline5"), "three 0/1")):
        with pytest.raises(spm.SpmError, match=msg):
            spm.spm_options(bad[0], bad[1])
    with pytest.raises(ValueError, match="no SPM equivalent"):
        PreprocConfig.from_dict({"motion_correction": "spm_unwarp", "interpolation": "sinc"})


def test_find_matlab_and_spm(tmp_path, monkeypatch):
    exe = tmp_path / "bin" / "matlab"
    exe.parent.mkdir()
    exe.write_text("#!/bin/sh\n")
    assert spm.find_matlab(str(exe)) == str(exe)
    with pytest.raises(spm.SpmError, match="MATLAB not found at"):
        spm.find_matlab(str(tmp_path / "nothing"))
    monkeypatch.setenv("PATH", str(exe.parent))
    exe.chmod(0o755)
    assert spm.find_matlab() == str(exe)
    home = tmp_path / "home"
    for name in ("spm12", "spm"):
        (home / "proj" / name).mkdir(parents=True)
        (home / "proj" / name / "spm_uw_estimate.m").write_text("%")
    assert Path(spm.find_spm(home=home)).name == "spm12"          # no versions: highest name first
    (home / "proj" / "spm" / "Contents.m").write_text("% Statistical Parametric Mapping\n"
                                                      "% Version 26.10.01 (SPM26) 13-Oct-2026\n")
    (home / "proj" / "spm12" / "Contents.m").write_text("% Version 7771 (SPM12) 13-Jan-2020\n")
    assert spm.spm_version(home / "proj" / "spm") == (26, "SPM26 26.10.01")
    assert Path(spm.find_spm(home=home)).name == "spm"            # the newest release
    (home / "proj" / "spm12" / f"spm_bsplinc.{spm.mex_extension()}").write_text("")
    assert Path(spm.find_spm(home=home)).name == "spm12"          # ... among those that can run
    assert spm.find_spm(str(home / "proj" / "spm")) == str(home / "proj" / "spm")
    with pytest.raises(spm.SpmError, match="not an SPM folder"):
        spm.find_spm(str(home))
    with pytest.raises(spm.SpmError, match="SPM not found"):
        spm.find_spm(home=tmp_path / "empty")


def _session(tmp_path, n_runs=2, n_vols=4):
    shape, vox = (16, 18, 10), (4.0, 4.0, 4.0)
    aff = make_affine(shape, vox)
    rng = np.random.default_rng(3)
    runs = []
    for k in range(n_runs):
        f = save_nifti(rng.normal(100, 5, shape + (n_vols,)).astype(np.int16), aff,
                       tmp_path / f"bold{k}.nii.gz", tr=1.5, dtype=np.int16)
        runs.append({"path": str(f), "name": f"bold{k}.nii.gz", "pe_dir": "j", "tr": 1.5})
    ref = save_nifti(rng.normal(100, 5, shape), aff, tmp_path / "ref.nii.gz")
    w = np.zeros(shape + (3,))
    w[..., 1] = 1.5
    warp = save_nifti(w, aff, tmp_path / "sdc_warp.nii.gz")
    return runs, ref, warp, shape


def test_spm_unwarp_step_with_stand_in(fake_matlab, tmp_path, monkeypatch):
    matlab, spm_dir = fake_matlab
    runs, ref, warp, shape = _session(tmp_path)
    jac = save_nifti(np.full(shape, 1.25), make_affine(shape, (4.0, 4.0, 4.0)), tmp_path / "jac.nii.gz")
    work = tmp_path / "task"
    work.mkdir()
    log = tmp_path / "fakematlab.log"
    monkeypatch.setenv("FAKEMATLAB_LOG", str(log))
    monkeypatch.setenv("FAKEMATLAB_SHIFT", "0.8 0 0")             # every run volume moved 0.8 mm
    opts = spm.spm_options(None, "bspline5")
    out = spm.spm_unwarp(runs, ref, warp, matlab, spm_dir, opts, work, jacobian=jac)
    cfg = json.loads((work / "spm_unwarp_config.json").read_text())
    assert cfg["reference"].endswith("reference.nii") and len(cfg["runs"]) == 2
    assert [r["n"] for r in cfg["runs"]] == [4, 4] and cfg["write"]["interp"] == 5
    assert "jm" not in cfg["write"] and cfg["jacobian_modulation"].startswith("TOPUP")
    vdm = nib.load(cfg["vdm"])
    assert np.allclose(np.asarray(vdm.dataobj), 1.5 / 4.0)       # 1.5 mm along j = 0.375 voxel
    # MATLAB started in this environment: R2025b finds its service host through TMPDIR (a
    # changed TMPDIR crashed it at startup, R2025b on macOS)
    assert json.loads(log.read_text().splitlines()[-1])[-1] == "TMPDIR=" + os.environ.get("TMPDIR", "")
    ref_hdr = nib.load(str(ref)).header
    for k in range(2):
        img = nib.load(out["preproc_bold"][k])
        data = np.asarray(img.dataobj)
        raw = np.asarray(nib.load(runs[k]["path"]).dataobj, dtype=np.float32)
        assert img.shape == shape + (4,) and img.get_data_dtype() == np.float32
        assert np.isfinite(data).all() and np.all(data[:, :, 0] == 0)   # SPM's NaN mask -> 0
        assert np.allclose(data[:, :, 1:], 1.25 * raw[:, :, 1:])          # TOPUP's Jacobian
        assert img.header.get_zooms()[3] == pytest.approx(1.5)
        assert img.header.get_xyzt_units() == ("mm", "sec")
        # the reference's header, not SPM's realigned copy's (sform code 2, 'aligned')
        for h in (img.header, nib.load(out["mean_bold"][k]).header):
            assert int(h["sform_code"]) == int(ref_hdr["sform_code"]) != 2
            assert int(h["qform_code"]) == int(ref_hdr["qform_code"])
        assert nib.load(out["mean_bold"][k]).shape == shape
        assert len(out["mats"][k]) == 4
        m = fslxfm.read_mat(out["mats"][k][0])
        # the world shift of the source's matrix appears as FLIRT's translation (scaled mm)
        assert np.allclose(m[:3, :3], np.eye(3), atol=1e-9)
        assert np.isclose(abs(m[0, 3]), 0.8, atol=1e-9) and np.allclose(m[1:3, 3], 0, atol=1e-9)
        tsv = Path(out["motion_tsv"][k]).read_text().splitlines()
        assert len(tsv) == 5
    names = {Path(f).name for f in out["spm_files"]}
    assert {"spm_unwarp_config.json", "spm_unwarp_log.txt", "mats_final.txt", "unwarp_ds.mat",
            "rp_reference.txt", "vdm5_reference.nii"} <= names
    # the ~0.6 GB-per-run float copies, SPM's outputs and temporaries are not left in the cache
    for pat in ("run0?.nii", "urun0?.nii", "run0?.mat", "ureference.nii", "meanu*"):
        assert not list(work.glob(pat)), pat


def test_spm_unwarp_without_mask_and_disk_check(fake_matlab, tmp_path, monkeypatch):
    matlab, spm_dir = fake_matlab
    runs, ref, warp, shape = _session(tmp_path, n_runs=1)
    work = tmp_path / "task"
    work.mkdir()
    opts = spm.spm_options({"write": {"mask": 0}}, "bspline5")
    out = spm.spm_unwarp(runs, ref, warp, matlab, spm_dir, opts, work)
    assert len(out["preproc_bold"]) == 1 and not list(work.glob("meanu*"))  # the mean SPM made: gone
    big = spm._space_needed(runs, ref)
    assert big == int(1.1 * 2 * 4 * int(np.prod(shape)) * 5) + 256 * 2 ** 20   # 4 volumes + the reference

    class Usage:
        free = big - 1
    monkeypatch.setattr(spm.shutil, "disk_usage", lambda p: Usage())
    with pytest.raises(spm.SpmError, match="GB free"):
        spm.spm_unwarp(runs, ref, warp, matlab, spm_dir, opts, tmp_path / "task")


def test_spm_unwarp_refuses_other_pe_axes(fake_matlab, tmp_path):
    matlab, spm_dir = fake_matlab
    runs, ref, warp, _ = _session(tmp_path, n_runs=1)
    runs[0]["pe_dir"] = "i-"
    with pytest.raises(spm.SpmError, match="second"):
        spm.spm_unwarp(runs, ref, warp, matlab, spm_dir, spm.spm_options(None, "bspline5"),
                       tmp_path)


def test_spm_failure_shows_the_log(tmp_path):
    runs, ref, warp, _ = _session(tmp_path, n_runs=1)
    bad = tmp_path / "matlab"
    bad.write_text("#!/bin/sh\necho 'Undefined function spm_realign'\nexit 1\n")
    bad.chmod(0o755)
    with pytest.raises(spm.SpmError, match="Undefined function spm_realign"):
        spm.spm_unwarp(runs, ref, None, str(bad), str(tmp_path),
                       spm.spm_options(None, "bspline5"), tmp_path)
    assert not list(tmp_path.glob("run0?.nii"))                  # the big copies removed after a failure


def test_plan_refuses_spm_unwarp_for_other_pe_axes(tmp_path):
    info = make_bids_session(tmp_path / "bids", coarse_phantom(), shape=(16, 16, 8),
                             vox=(10.0, 10.0, 10.0), n_vols=4)
    ses = info["session_dir"]
    plan_session(str(ses), "01", "01", PreprocConfig.from_dict({"motion_correction": "spm_unwarp"}))
    js = ses / "func" / "sub-01_ses-01_task-synth_run-01_bold.json"
    meta = json.loads(js.read_text())
    meta["PhaseEncodingDirection"] = "i-"
    js.write_text(json.dumps(meta))
    with pytest.raises(PlanError, match="second"):
        plan_session(str(ses), "01", "01",
                     PreprocConfig.from_dict({"motion_correction": "spm_unwarp", "sdc": False}))
    plan_session(str(ses), "01", "01", PreprocConfig.from_dict({"sdc": False}))   # FLIRT: fine


def _second_run(ses, data, affine, series=6):
    name = "sub-01_ses-01_task-synth_run-02_bold"
    save_nifti(data, affine, ses / "func" / f"{name}.nii.gz", tr=2.0)
    (ses / "func" / f"{name}.json").write_text(json.dumps({
        "PhaseEncodingDirection": "j-", "TotalReadoutTime": 0.05, "RepetitionTime": 2.0,
        "TaskName": "synth", "SeriesNumber": series}))


def test_plan_refuses_spm_unwarp_for_runs_stored_otherwise(tmp_path):
    """SPM writes every run on the first image's matrix (spm_uw_apply reshapes to it): a run
    with another matrix size would fail after hours; refused when planning."""
    info = make_bids_session(tmp_path / "bids", coarse_phantom(), shape=(16, 16, 8),
                             vox=(10.0, 10.0, 10.0), n_vols=4)
    ses = info["session_dir"]
    _second_run(ses, info["raw"][:, :, :7], info["affine"])
    cfg = {"motion_correction": "spm_unwarp", "sdc": False}
    with pytest.raises(PlanError, match="matrix size or direction of j"):
        plan_session(str(ses), "01", "01", PreprocConfig.from_dict(cfg))
    plan_session(str(ses), "01", "01", PreprocConfig.from_dict({"sdc": False}))   # FLIRT: fine


def test_plan_warns_when_pe_correction_cannot_fit_a_run(tmp_path):
    """pe_correction is on by default, so a run whose phase-encode axis is not along a voxel
    axis of the reference grid must not stop the session: the plan warns, and that run's fit
    writes the identity (tests/test_pecorr.py)."""
    info = make_bids_session(tmp_path / "bids", coarse_phantom(), shape=(16, 16, 8),
                             vox=(10.0, 10.0, 10.0), n_vols=4)
    ses = info["session_dir"]
    turned = info["affine"].copy()
    c, s_ = np.cos(np.radians(30.0)), np.sin(np.radians(30.0))
    turned[:3, :3] = np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1]]) @ turned[:3, :3]
    _second_run(ses, info["raw"], turned)
    plan = plan_session(str(ses), "01", "01", PreprocConfig.from_dict({"sdc": False}))
    assert any("run-02" in w and "pe_correction is not applied" in w for w in plan["warnings"])
    plan = plan_session(str(ses), "01", "01", PreprocConfig.from_dict({"sdc": False, "pe_correction": False}))
    assert not any("pe_correction" in w for w in plan["warnings"])


def test_plan_warns_about_pe_correction_with_an_sbref_reference(tmp_path):
    info = make_bids_session(tmp_path / "bids", coarse_phantom(), shape=(16, 16, 8),
                             vox=(10.0, 10.0, 10.0), n_vols=4)
    ses = info["session_dir"]
    sbref = ses / "func" / "sub-01_ses-01_task-synth_run-01_sbref.nii.gz"
    save_nifti(info["raw"][..., 0], info["affine"], sbref)
    off = plan_session(str(ses), "01", "01", PreprocConfig.from_dict({"reference_method": "sbref"}))
    assert not any("SBRef" in w for w in off["warnings"])                 # off by default with an SBRef
    on = plan_session(str(ses), "01", "01", PreprocConfig.from_dict({"reference_method": "sbref",
                                                                      "pe_correction": True}))
    assert any("pe_correction with an SBRef reference" in w for w in on["warnings"])


def test_space_check_counts_matlabs_temporary_folder(tmp_path, monkeypatch):
    """SPM writes its smoothed copies with tempname (MATLAB's temporary folder): when that is on
    another disk than the task's folder, it is checked too."""
    runs, ref, _, shape = _session(tmp_path, n_runs=1)
    data = spm._data_bytes(runs, ref)
    assert data == 4 * int(np.prod(shape)) * 5
    other = tmp_path / "othertmp"
    other.mkdir()
    monkeypatch.setenv("TMPDIR", str(other))
    assert spm.matlab_tempdir() == other
    monkeypatch.setattr(spm, "_device", lambda p: 2 if str(p) == str(other) else 1)   # another disk

    class Usage:
        def __init__(self, free):
            self.free = free
    sizes = {str(tmp_path): 10 * data + 2 ** 31, str(other): data // 2}
    monkeypatch.setattr(spm.shutil, "disk_usage", lambda p: Usage(sizes[str(p)]))
    with pytest.raises(spm.SpmError, match="smoothed temporary copies"):
        spm._check_space(tmp_path, runs, ref)
    sizes[str(other)] = 2 * data + 2 ** 30
    spm._check_space(tmp_path, runs, ref)           # enough everywhere
