"""The processing steps with stand-in FSL tools: file names, command lines, matrix algebra."""

import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from dofmricnap import fslxfm, steps
from dofmricnap.plan import plan_session
from synth import coarse_phantom, make_affine, make_bids_session, rigid, save_nifti


def _calls(log, tool):
    if not log.exists():                 # no stand-in tool called yet
        return []
    return [c[1:] for c in (json.loads(ln) for ln in log.read_text().splitlines()) if c[0] == tool]


def _run4d(path, n=7, shape=(16, 16, 8)):
    data = np.random.default_rng(0).normal(100, 5, shape + (n,))
    return save_nifti(data, make_affine(shape, (2, 2, 2)), path, tr=2.0)


def test_split_extract_and_reference_volumes(fake_fsl, in_tmp, tmp_path):
    bold = _run4d(tmp_path / "bold.nii.gz", n=7)
    vols = steps.split_4d(bold, "vol")
    assert len(vols) == 7 and vols[0].endswith("vol0000.nii.gz")
    blk, target = steps.reference_volumes(bold, "mean", 3)
    assert len(blk) == 3 and target == blk[1]               # middle (3) of a block starting at 2
    assert _calls(fake_fsl, "fslroi")[-1][2:] == ["2", "3"]
    one, t1 = steps.reference_volumes(bold, "middle", 50)
    assert one == [t1] and _calls(fake_fsl, "fslroi")[-1][2:] == ["3", "1"]


def test_flirt_command(fake_fsl, in_tmp, tmp_path):
    bold = _run4d(tmp_path / "bold.nii.gz", n=2)
    mat, img = steps.flirt_rigid(bold, bold, "a.mat", cost="corratio", search=False)
    assert np.allclose(fslxfm.read_mat(mat), np.eye(4)) and img is None
    args = _calls(fake_fsl, "flirt")[-1]
    assert "-nosearch" in args and args[args.index("-dof") + 1] == "6" and "-usesqform" in args
    steps.flirt_rigid(bold, bold, "b.mat", search=True, out_image="b.nii.gz")
    args = _calls(fake_fsl, "flirt")[-1]
    assert "-searchrx" in args and args[args.index("-out") + 1] == "b.nii.gz"


@pytest.mark.parametrize("interp", ["bspline5", "spline"])
@pytest.mark.parametrize("with_warp", [True, False])
def test_resample_volume_composes_matrices(fake_fsl, in_tmp, tmp_path, with_warp, interp):
    aff = make_affine((8, 8, 4), (2, 2, 2))
    vol = save_nifti(np.ones((8, 8, 4)), aff, tmp_path / "v.nii.gz")
    m = rigid(0.4, -0.3, 0.2, 1.0, 0.5, -0.7)
    p0 = rigid(1.5, 0.2, -0.4, 0.3, -0.2, 0.9)
    fslxfm.write_mat(tmp_path / "m.mat", m)
    fslxfm.write_mat(tmp_path / "p0.mat", p0)
    fslxfm.write_mat(tmp_path / "q.mat", np.linalg.inv(p0))
    warp = save_nifti(np.zeros((8, 8, 4, 3)), aff, tmp_path / "w.nii.gz") if with_warp else None
    out, premat = steps.resample_volume(vol, tmp_path / "m.mat", vol, tmp_path / "p0.mat",
                                        tmp_path / "q.mat", warp, interp=interp)
    assert np.allclose(fslxfm.read_mat(premat), p0 @ m, atol=1e-9)   # P_i = B A M_i
    if with_warp:
        cw = _calls(fake_fsl, "convertwarp")[-1]
        assert f"--premat={premat}" in cw and f"--warp1={warp}" in cw
        assert any(a.startswith("--postmat=") for a in cw) and "--rel" in cw and "--relout" in cw
        assert "--out=warp" in cw                     # uncompressed via FSLOUTPUTTYPE=NIFTI
        assert not list(in_tmp.glob("warp.nii*"))     # deleted after use
    else:
        assert not _calls(fake_fsl, "convertwarp")
    if interp == "spline":                            # FSL's applywarp does the interpolation
        apply = _calls(fake_fsl, "applywarp")[-1]
        assert "--interp=spline" in apply and "--datatype=float" in apply
        if with_warp:
            assert any(a.startswith("--warp=") and a.endswith("/warp.nii") for a in apply) and "--rel" in apply
        else:
            assert f"--premat={premat}" in apply
    else:                                             # dofmricnap's B-spline: no applywarp
        assert not _calls(fake_fsl, "applywarp")
        img, ref = nib.load(out), nib.load(vol)
        assert np.allclose(img.affine, ref.affine) and int(img.header["sform_code"]) == 1
        data = np.asarray(img.dataobj)
        if with_warp:                                 # the stand-in's zero warp: identity
            assert np.allclose(data, 1.0, atol=1e-10)
        else:                                         # P_i itself: 1 inside, 0 outside
            from dofmricnap.bspline import coords_from_matrix
            c = coords_from_matrix(p0 @ m, ref, ref)
            inside = np.all((c >= -0.5) & (c <= np.array([7.5, 7.5, 3.5])[:, None]), axis=0).reshape(8, 8, 4)
            assert np.allclose(data[inside], 1.0, atol=1e-10) and np.all(data[~inside] == 0)
            assert 0 < (~inside).sum() < inside.sum()
    assert nib.load(out).get_data_dtype() == np.float32


@pytest.mark.parametrize("interp", ["bspline5", "spline"])
def test_resample_volume_jacobian_modulation(fake_fsl, in_tmp, tmp_path, interp):
    aff = make_affine((8, 8, 4), (2, 2, 2))
    vol = save_nifti(np.full((8, 8, 4), 3.0), aff, tmp_path / "v.nii.gz")
    jac = save_nifti(np.linspace(0.5, 1.5, 256).reshape(8, 8, 4), aff, tmp_path / "jac.nii.gz")
    warp = save_nifti(np.zeros((8, 8, 4, 3)), aff, tmp_path / "w.nii.gz")
    for name in ("m.mat", "p0.mat", "q.mat"):
        fslxfm.write_mat(tmp_path / name, np.eye(4))
    out, _ = steps.resample_volume(vol, tmp_path / "m.mat", vol, tmp_path / "p0.mat",
                                   tmp_path / "q.mat", warp, jacobian=jac, interp=interp)
    tools = [json.loads(ln)[0] for ln in fake_fsl.read_text().splitlines()]
    if interp == "spline":
        assert tools[-3:] == ["convertwarp", "applywarp", "fslmaths"]   # after the one interpolation
        assert _calls(fake_fsl, "fslmaths")[-1] == ["corrected.nii.gz", "-mul", str(jac),
                                                    "corrected.nii.gz"]
    else:                                  # the product is taken in numpy, after the interpolation
        assert tools[-1] == "convertwarp" and "applywarp" not in tools and "fslmaths" not in tools
    expected = 3.0 * np.asarray(nib.load(jac).dataobj)
    assert np.allclose(np.asarray(nib.load(out).dataobj), expected, rtol=1e-6)
    with pytest.raises(ValueError, match="needs the distortion-correction warp"):
        steps.resample_volume(vol, tmp_path / "m.mat", vol, tmp_path / "p0.mat",
                              tmp_path / "q.mat", None, jacobian=jac, interp=interp)


def test_unknown_interpolation_is_refused(fake_fsl, in_tmp, tmp_path):
    vol = save_nifti(np.ones((8, 8, 4)), make_affine((8, 8, 4), (2, 2, 2)), tmp_path / "v.nii.gz")
    with pytest.raises(ValueError, match="interpolation must be one of"):
        steps.apply_interpolation(vol, vol, "o.nii.gz", "cubic", premat=np.eye(4))


def _small_session(tmp_path, scheme):
    info = make_bids_session(tmp_path / "bids", coarse_phantom(), scheme=scheme, shape=(16, 16, 8),
                             vox=(10.0, 10.0, 10.0), n_vols=4, noise=0.0, fmap_vols=5)
    return plan_session(info["session_dir"], "01", "01"), info


def test_prepare_topup_reverse(fake_fsl, in_tmp, tmp_path):
    plan, info = _small_session(tmp_path, "reverse")
    ref = save_nifti(np.ones((16, 16, 8)), info["affine"], tmp_path / "ref.nii.gz")
    r = steps.prepare_topup(plan, ref, max_volumes=3)
    assert nib.load(r["imain"]).shape[3] == 4
    rows = open(r["datain"]).read().splitlines()
    assert rows == ["0 -1 0 0.050000"] + ["0 1 0 0.050000"] * 3
    assert r["same_index"] == 0
    t = steps.run_topup(r["imain"], r["datain"], "auto")
    assert t["config"] == "b02b0_4.cnf"
    assert json.loads(open(t["info"]).read())["padding"] == [0, 0, 0]


def _imain(path, shape, radiological=True):
    aff = make_affine(shape, (2, 2, 2), radiological=radiological)
    return save_nifti(np.random.default_rng(0).normal(100, 1, tuple(shape) + (2,)), aff, path)


def _topup_info(t):
    return json.loads(open(t["info"]).read())


def test_config_subsampling(fake_fsl, tmp_path):
    import os
    from pathlib import Path

    flirtsch = Path(os.environ["FSLDIR"]) / "etc" / "flirtsch"
    (flirtsch / "b02b0_7T.cnf").write_text("# comment\n--warpres=20,16\n--subsamp=4,4,2,2,1,1\n")
    assert steps.config_subsampling("b02b0_7T.cnf") == 4             # read from the file
    for name, f in (("b02b0_4.cnf", 4), ("b02b0_2.cnf", 2), ("b02b0.cnf", 2), ("b02b0_1.cnf", 1)):
        assert steps.config_subsampling(name) == f                  # stock names
    own = tmp_path / "mine.cnf"
    own.write_text("--subsamp=8,2,1\n")
    assert steps.config_subsampling(str(own)) == 8


@pytest.mark.parametrize("shape,radiological,config,pad", [
    ((16, 16, 8), True, "b02b0_4.cnf", [0, 0, 0]),
    ((16, 16, 7), True, "b02b0_4.cnf", [0, 0, 1]),     # one slice added
    ((18, 16, 8), True, "b02b0_2.cnf", [0, 0, 0]),     # b02b0_4 would need 2 voxels
    ((17, 16, 8), True, "b02b0_2.cnf", [1, 0, 0]),     # x may be padded (det < 0)
    ((17, 16, 8), False, "b02b0_1.cnf", [0, 0, 0]),    # x may not be padded (det > 0)
])
def test_auto_config_choice(fake_fsl, in_tmp, tmp_path, shape, radiological, config, pad):
    imain = _imain(tmp_path / "imain.nii.gz", shape, radiological)
    datain = tmp_path / "datain.txt"
    datain.write_text("0 -1 0 0.05\n0 1 0 0.05\n")
    t = steps.run_topup(imain, datain, "auto")
    assert (t["config"], _topup_info(t)["padding"]) == (config, pad)
    assert nib.load(t["warps"][0]).shape[:3] == shape


@pytest.mark.parametrize("field_strength,has_7t,config,pad", [
    (6.98, True, "b02b0_7T.cnf", [0, 0, 1]),           # 7T data: FSL's 7T config, z padded
    (2.89, True, "b02b0_4.cnf", [0, 0, 1]),            # 3T: the fastest stock config
    (None, True, "b02b0_4.cnf", [0, 0, 1]),            # unknown field strength: stock
    (6.98, False, "b02b0_4.cnf", [0, 0, 1]),           # older FSL without the 7T config
])
def test_auto_config_uses_7t_config_for_7t_data(fake_fsl, in_tmp, tmp_path, field_strength,
                                                has_7t, config, pad):
    import os
    from pathlib import Path

    if not has_7t:
        (Path(os.environ["FSLDIR"]) / "etc" / "flirtsch" / "b02b0_7T.cnf").unlink()
    imain = _imain(tmp_path / "imain.nii.gz", (16, 16, 7))
    datain = tmp_path / "datain.txt"
    datain.write_text("0 -1 0 0.05\n0 1 0 0.05\n")
    t = steps.run_topup(imain, datain, "auto", field_strength=field_strength)
    info = _topup_info(t)
    assert (t["config"], info["padding"], info["field_strength"]) == (config, pad, field_strength)
    assert ("7T data" in info["why"]) == (config == "b02b0_7T.cnf")


def test_explicit_config_is_padded_to_its_subsampling(fake_fsl, in_tmp, tmp_path):
    import os
    from pathlib import Path

    (Path(os.environ["FSLDIR"]) / "etc" / "flirtsch" / "b02b0_7T.cnf").write_text("--subsamp=4,2,1\n")
    imain = _imain(tmp_path / "imain.nii.gz", (16, 16, 6))
    datain = tmp_path / "datain.txt"
    datain.write_text("0 -1 0 0.05\n0 1 0 0.05\n")
    t = steps.run_topup(imain, datain, "b02b0_7T.cnf")
    assert _topup_info(t)["padding"] == [0, 0, 2]                    # 6 -> 8 slices
    assert any(a.endswith("b02b0_7T.cnf") for a in _calls(fake_fsl, "topup")[-1])
    assert nib.load(t["field"]).shape == (16, 16, 6)
    neuro = _imain(tmp_path / "neuro.nii.gz", (17, 16, 8), radiological=False)
    with pytest.raises(ValueError, match="cannot be padded"):
        steps.run_topup(neuro, datain, "b02b0_7T.cnf")


@pytest.mark.parametrize("has_nthr", [True, False])
def test_topup_threads_automatic(fake_fsl, in_tmp, tmp_path, monkeypatch, has_nthr):
    import os

    if not has_nthr:
        monkeypatch.setenv("FAKE_TOPUP_NO_NTHR", "1")
    steps._NTHR.clear()
    imain = _imain(tmp_path / "imain.nii.gz", (16, 16, 8))
    datain = tmp_path / "datain.txt"
    datain.write_text("0 -1 0 0.05\n0 1 0 0.05\n")
    t = steps.run_topup(imain, datain, "auto", threads=0)
    args = [a for a in _calls(fake_fsl, "topup")[-1] if a.startswith("--nthr=")]
    expected = min(8, os.cpu_count() or 1)
    if has_nthr and expected > 1:
        assert args == [f"--nthr={expected}"] and _topup_info(t)["threads"] == expected
    else:
        assert args == [] and _topup_info(t)["threads"] == (expected if has_nthr else 1)
    steps._NTHR.clear()


def test_topup_pads_odd_dimensions_and_crops_back(fake_fsl, in_tmp, tmp_path):
    aff = make_affine((16, 16, 7), (2, 2, 2))
    imain = save_nifti(np.random.default_rng(0).normal(100, 1, (16, 16, 7, 2)), aff,
                       tmp_path / "imain.nii.gz")
    datain = tmp_path / "datain.txt"
    datain.write_text("0 -1 0 0.05\n0 1 0 0.05\n")
    t = steps.run_topup(imain, datain, "auto")
    assert t["config"] == "b02b0_4.cnf"                                # 16 x 16 x 8 after padding
    args = _calls(fake_fsl, "topup")[-1]
    assert any(a.startswith("--imain=") and a.endswith("topup_imain_padded.nii.gz") for a in args)
    assert nib.load(in_tmp / "topup_imain_padded.nii.gz").shape == (16, 16, 8, 2)
    for f in t["warps"] + t["jacobians"] + [t["field"], t["corrected"]]:
        assert nib.load(f).shape[:3] == (16, 16, 7)
    assert nib.load(t["warps"][0]).shape == (16, 16, 7, 3)
    assert np.allclose(nib.load(t["field"]).affine, aff)
    assert json.loads(open(t["info"]).read())["padding"] == [0, 0, 1]
    # an explicit config is used as given, without padding
    steps.run_topup(imain, datain, "b02b0_1.cnf")
    assert any(a.endswith("imain.nii.gz") and "padded" not in a for a in _calls(fake_fsl, "topup")[-1])


def test_prepare_topup_pair_and_link(fake_fsl, in_tmp, tmp_path):
    plan, info = _small_session(tmp_path, "pair")
    ref = save_nifti(np.ones((16, 16, 8)), info["affine"], tmp_path / "ref.nii.gz")
    r = steps.prepare_topup(plan, ref, max_volumes=2)
    assert nib.load(r["imain"]).shape[3] == 4
    assert open(r["datain"]).read().splitlines() == ["0 -1 0 0.050000"] * 2 + ["0 1 0 0.050000"] * 2
    t = steps.run_topup(r["imain"], r["datain"], "b02b0_1.cnf")
    assert len(t["warps"]) == len(t["rbms"]) == len(t["jacobians"]) == 4
    assert t["warps"][0].endswith("topup_warp_01.nii.gz")
    topup_args = _calls(fake_fsl, "topup")[-1]
    assert any(a.startswith("--config=") and a.endswith("b02b0_1.cnf") for a in topup_args)
    link = steps.link_reference(ref, plan, r["imain"], 0, t["warps"], t["rbms"], t["jacobians"],
                                t["field"])
    assert link["ref_to_topup"] is not None                            # pair: FLIRT ref -> T_k
    assert np.allclose(fslxfm.read_mat(link["premat_base"]), np.eye(4))
    assert np.allclose(fslxfm.read_mat(link["postmat"]), np.eye(4))
    assert link["warp"] == t["warps"][0]
    for k in ("sdc_warp", "reference_undistorted", "jacobian", "field_hz"):
        assert nib.load(link[k]).shape[:3] == (16, 16, 8)


def test_link_reverse_uses_identity_A(fake_fsl, in_tmp, tmp_path):
    plan, info = _small_session(tmp_path, "reverse")
    ref = save_nifti(np.ones((16, 16, 8)), info["affine"], tmp_path / "ref.nii.gz")
    r = steps.prepare_topup(plan, ref)
    t = steps.run_topup(r["imain"], r["datain"], "auto")
    n_flirt = len(_calls(fake_fsl, "flirt"))
    link = steps.link_reference(ref, plan, r["imain"], 0, t["warps"], t["rbms"], t["jacobians"],
                                t["field"])
    assert link["ref_to_topup"] is None and len(_calls(fake_fsl, "flirt")) == n_flirt
    assert not _calls(fake_fsl, "fslmaths")
    # the undistorted reference is interpolated like the BOLD: by default dofmricnap's B-spline
    # (no applywarp for it; the Jacobian product in numpy), with 'spline' applywarp + fslmaths
    n_apply = len(_calls(fake_fsl, "applywarp"))
    out = steps.link_reference(ref, plan, r["imain"], 0, t["warps"], t["rbms"], t["jacobians"],
                               t["field"], jacobian_modulation=True)
    assert not _calls(fake_fsl, "fslmaths")
    assert [a[-1] for a in _calls(fake_fsl, "applywarp")[n_apply:]] \
        == ["--out=sdc_jacobian.nii.gz", "--out=topup_field_on_reference.nii.gz"]
    assert np.allclose(np.asarray(nib.load(out["reference_undistorted"]).dataobj), 1.0)  # ones x ones
    steps.link_reference(ref, plan, r["imain"], 0, t["warps"], t["rbms"], t["jacobians"],
                         t["field"], jacobian_modulation=True, interp="spline")
    assert "--interp=spline" in _calls(fake_fsl, "applywarp")[-1]
    assert _calls(fake_fsl, "fslmaths")[-1] == ["reference_undistorted.nii.gz", "-mul",
                                                str(Path("sdc_jacobian.nii.gz").resolve()),
                                                "reference_undistorted.nii.gz"]


def test_merge_mean_motion(fake_fsl, in_tmp, tmp_path):
    vols = [save_nifti(np.full((8, 8, 4), float(i)), make_affine((8, 8, 4), (2, 2, 2)),
                       tmp_path / f"v{i}.nii.gz") for i in range(3)]
    merged = steps.merge_4d(vols, "m.nii.gz", 1.7)
    img = nib.load(merged)
    assert img.shape == (8, 8, 4, 3) and img.header.get_zooms()[3] == pytest.approx(1.7)
    mean = steps.temporal_mean(merged, "mean.nii.gz")
    assert np.allclose(np.asarray(nib.load(mean).dataobj), 1.0)
    mats = []
    for i, tx in enumerate((0.0, 1.0)):
        m = np.eye(4)
        m[0, 3] = tx
        mats.append(fslxfm.write_mat(tmp_path / f"m{i}.mat", m))
    tsv = steps.motion_tsv(mats, vols[0])
    lines = open(tsv).read().splitlines()
    assert len(lines) == 3 and lines[0].startswith("trans_x")


def test_run_stem_names_per_run_outputs():
    """MergeRun names its outputs after the run: Pydra gathers a split task's outputs in one
    folder and renames equal names to "preproc_bold.nii (1).gz", which nibabel cannot open."""
    runs = ["/x/sub-01_ses-01_task-synth_run-01_bold.nii.gz", "/x/sub-01_ses-01_task-synth_run-02_bold.nii.gz"]
    stems = [steps.run_stem(r) for r in runs]
    assert stems == ["sub-01_ses-01_task-synth_run-01", "sub-01_ses-01_task-synth_run-02"]
    assert steps.run_stem("/x/sub-01_task-a_part-mag_bold.nii") == "sub-01_task-a_part-mag"
    assert steps.run_stem("plain.nii.gz") == "plain"
    for s in stems:                                 # the names MergeRun writes are valid NIfTI names
        assert nib.filename_parser.splitext_addext(f"{s}_preproc_bold.nii.gz")[1:] == (".nii", ".gz")
