"""dofmricnap mrtools: the mrTools session folder, its motionComp sidecars, the MAT writer.

A synthetic BIDS session + derivatives tree (two runs, one on another grid; MP2RAGE parts;
a blip-reverse scan) whose FLIRT matrices are the TRUE motion, so the transforms written for
mrTools can be checked exactly against the motion computed in world coordinates, and by
resampling the moved volumes as mrTools' warpAffine3 does.

The MAT-files are read back with mrPyTools' reader (an independent implementation checked
against MATLAB-written files), found next to this repository or via MRPYTOOLS_SRC; those
tests are skipped without it. test_matlab_check_data writes a small session for
validation/mrtools_export_check.m, which checks the same things with MATLAB and mrTools.
"""

import gzip
import hashlib
import json
import os
import shutil
import struct
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from dofmricnap import cli
from dofmricnap import mrtools as mt
from dofmricnap.fslxfm import scaled_voxel_matrix, write_mat
from dofmricnap.matfile import savemat
from synth import Phantom, make_affine, rigid, save_nifti, truth_image, warp_affine3, write_json

REPO = Path(__file__).resolve().parents[1]
SUB, SES = "001", "01"
PRE = f"sub-{SUB}_ses-{SES}"
SHAPE, VOX, TR, NV = (26, 30, 18), (2.0, 2.0, 2.5), 1.5, 5
SERIES = {1: 6, 2: 7}
P = np.array([[0.0, 1, 0, 1], [1, 0, 0, 1], [0, 0, 1, 1], [0, 0, 0, 1]])


def _loadmat():
    src = os.environ.get("MRPYTOOLS_SRC") or str(REPO.parent / "mrPyTools" / "src")
    if not (Path(src) / "mrpytools" / "io" / "matfile.py").exists():
        pytest.skip("needs mrPyTools' MAT reader (set MRPYTOOLS_SRC to mrPyTools/src)")
    if src not in sys.path:
        sys.path.insert(0, src)
    from mrpytools.io.matfile import loadmat  # noqa: PLC0415

    return loadmat


# ----------------------------------------------------------------------------- the tree
def _oblique(radiological, deg=12.0, shift=(0.0, 0.0, 0.0)):
    a = make_affine(SHAPE, VOX, radiological)
    t = np.radians(deg)
    r = np.eye(4)
    r[1:3, 1:3] = [[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]
    a = r @ a
    a[:3, 3] += shift
    return a


def _image(ph, affine, pose, kind="phantom"):
    """The object at head pose ``pose`` on the grid ``affine``.

    'phantom': the analytic head plus a fine texture (periods 8-10 mm); 'ramp': an intensity
    linear in head coordinates, which trilinear interpolation (warpAffine3 'linear')
    reproduces EXACTLY, so resampling with the right transform gives the reference to float
    precision and any convention error shows in full.
    """
    i, j, k = np.meshgrid(*[np.arange(n) for n in SHAPE], indexing="ij")
    p = np.stack([i, j, k], axis=-1) @ affine[:3, :3].T + affine[:3, 3]
    inv = np.linalg.inv(pose)
    q = p @ inv[:3, :3].T + inv[:3, 3]
    if kind == "ramp":
        return 200.0 + q @ np.array([3.0, -2.0, 1.5])
    tex = np.sin(2 * np.pi * q[..., 0] / 8) * np.sin(2 * np.pi * q[..., 1] / 9) \
        * np.sin(2 * np.pi * q[..., 2] / 10)
    return truth_image(ph, SHAPE, affine, pose) + 25.0 * tex


def _poses(run):
    return [rigid(0.4 * run + 0.3 * t, 0.2 - 0.5 * t, 0.25 * t,
                  0.8 * t - 0.5 * run, -0.4 * t, 0.3 * t + 0.2 * run) for t in range(NV)]


def _conversion_tsv(path, rows):
    head = ["source", "series_number", "series_description", "file", "shape", "role",
            "bids_name", "noise_volumes", "reason"]
    lines = ["\t".join(head)]
    for sn, desc, role, bids_rel in rows:
        lines.append("\t".join([str(sn), str(sn), desc, f"{sn}_{desc}.nii.gz", "1x1x1", role,
                                bids_rel, "0", "synthetic"]))
    Path(path).write_text("\n".join(lines) + "\n")


def make_tree(root, radiological=True, other_grid=True, conversion=True, sdc=True,
              interpolation="bspline5", image="phantom", reference=1, series=None):
    """BIDS session + dofmricnap derivatives with the true FLIRT matrices; returns the truth.

    ``reference``: the run whose middle volume is the motion reference; ``series``: run ->
    series number (default 6 and 7).
    """
    root = Path(root)
    series = dict(series or SERIES)
    ph = Phantom(seed=2)
    a_ref = _oblique(radiological)
    a_run = {1: a_ref, 2: _oblique(radiological, 14.0, (1.3, -0.7, 0.9)) if other_grid else a_ref}
    a_ref = a_run[reference]
    pose_ref = _poses(reference)[NV // 2]
    ref = _image(ph, a_ref, pose_ref, image)
    bids = root / "bids"
    ses = bids / f"sub-{SUB}" / f"ses-{SES}"
    dses = bids / "derivatives" / "dofmricnap" / f"sub-{SUB}" / f"ses-{SES}"
    s_ref = scaled_voxel_matrix(SHAPE, VOX, a_ref)
    rows, plan_runs, truth = [], [], {}
    for run in (1, 2):
        name = f"{PRE}_task-oriTask_run-{run:02d}_bold.nii.gz"
        desc = f"Run{run:02d}_1p8mm_MB2_iPAT3_TR1p5_198"
        poses = _poses(run)
        raw = np.stack([_image(ph, a_run[run], p, image) for p in poses], axis=3)
        save_nifti(raw, a_run[run], ses / "func" / name, tr=TR)
        write_json(ses / "func" / name.replace(".nii.gz", ".json"),
                   {"SeriesNumber": series[run], "SeriesDescription": desc, "RepetitionTime": TR,
                    "PhaseEncodingDirection": "j"})
        rows.append((series[run], desc, "bold", f"func/{name}"))
        stem = name.replace("_bold.nii.gz", "")
        s_run = scaled_voxel_matrix(SHAPE, VOX, a_run[run])
        xdir = dses / "func" / f"{stem}_desc-flirt_xfm"
        xdir.mkdir(parents=True)
        for t, p in enumerate(poses):
            m = s_ref @ np.linalg.inv(a_ref) @ pose_ref @ np.linalg.inv(p) @ a_run[run] \
                @ np.linalg.inv(s_run)
            write_mat(xdir / f"MAT_{t:04d}", m)
        save_nifti(np.repeat(ref[..., None], NV, axis=3), a_ref,
                   dses / "func" / f"{stem}_desc-preproc_bold.nii.gz", tr=TR)
        write_json(dses / "func" / f"{stem}_desc-preproc_bold.json", {
            "RepetitionTime": TR, "Description": "synthetic", "DistortionCorrection":
            "reverse" if sdc else "none", "JacobianModulation": sdc, "MotionReference":
            f"{PRE}_task-oriTask_run-{reference:02d}_bold.nii.gz", "ReferenceMethod": "mean",
            "ReferenceVolumes": 50, "FlirtCost": "corratio", "Interpolation": interpolation})
        plan_runs.append({"name": name, "path": str(ses / "func" / name),
                          "series_number": series[run], "tr": TR, "n_vols": NV})
        truth[run] = {"raw": raw, "poses": poses, "affine": a_run[run]}
    rng = np.random.default_rng(5)
    a_anat = make_affine((20, 22, 12), (1.0, 1.0, 1.2), radiological)
    for sn, desc, bname in ((22, "t1_mp2r_ax_p3_0p5mm_v2_INV1_ND", f"{PRE}_rec-nd_inv-1_MP2RAGE"),
                            (27, "t1_mp2r_ax_p3_0p5mm_v2_UNI_Images", f"{PRE}_UNIT1")):
        save_nifti(rng.normal(100, 10, (20, 22, 12)), a_anat, ses / "anat" / f"{bname}.nii.gz",
                   dtype=np.int16)
        write_json(ses / "anat" / f"{bname}.json", {"SeriesNumber": sn, "SeriesDescription": desc})
        rows.append((sn, desc, "anat", f"anat/{bname}.nii.gz"))
    fmap = f"{PRE}_dir-AP_run-01_epi"
    save_nifti(rng.normal(100, 10, SHAPE + (3,)), a_ref, ses / "fmap" / f"{fmap}.nii.gz", tr=TR)
    write_json(ses / "fmap" / f"{fmap}.json",
               {"SeriesNumber": 3, "SeriesDescription": "BlipReverse_1p8mm_MB2_iPAT3_TR1p5"})
    rows.append((3, "BlipReverse_1p8mm_MB2_iPAT3_TR1p5", "fmap", f"fmap/{fmap}.nii.gz"))
    save_nifti(rng.normal(0, 1, SHAPE + (2,)), a_ref, ses / "fmap" / f"{PRE}_dir-AP_run-01_noRF.nii.gz")
    if conversion:
        _conversion_tsv(ses / f"{PRE}_conversion.tsv", rows)
    save_nifti(ref, a_ref, dses / f"{PRE}_desc-distorted_boldref.nii.gz")
    if sdc:
        save_nifti(ref, a_ref, dses / f"{PRE}_desc-undistorted_boldref.nii.gz")
    write_json(dses / f"{PRE}_desc-plan.json", {
        "subject": SUB, "session": SES, "scheme": "reverse" if sdc else "none",
        "runs": sorted(plan_runs, key=lambda r: r["series_number"]),
        "reference": plan_runs[reference - 1]})
    return {"bids": bids, "ses": ses, "dses": dses, "ref": ref, "a_ref": a_ref,
            "pose_ref": pose_ref, "truth": truth}


def true_transform(a_ref, a_vol, pose_ref, pose_vol):
    """motionComp's transform from the world geometry alone (no FSL convention involved):
    reference voxel -> world -> head -> world at volume time -> volume voxel."""
    v = np.linalg.inv(a_vol) @ pose_vol @ np.linalg.inv(pose_ref) @ a_ref
    return P @ v @ np.linalg.inv(P)


def _tree_state(*roots):
    """size, mtime and content hash of every file under the given folders (or of the files)."""
    state = {}
    for root in map(Path, roots):
        for p in ([root] if root.is_file() else sorted(root.rglob("*"))):
            if p.is_file():
                st = p.stat()
                state[str(p)] = (st.st_size, st.st_mtime_ns, hashlib.sha256(p.read_bytes()).hexdigest())
    return state


def _export(tree, out, **kw):
    return mt.export_session(tree["bids"], SUB, SES, out, log=lambda s: None, **kw)


# ----------------------------------------------------------------------------- transforms
@pytest.mark.parametrize("radiological", [True, False])
def test_transforms_are_the_true_motion(tmp_path, radiological):
    tree = make_tree(tmp_path, radiological=radiological)
    s_ref = mt.fsl_scale(nib.load(str(tree["dses"] / f"{PRE}_desc-distorted_boldref.nii.gz")))
    for run, t in tree["truth"].items():
        s_vol = mt.fsl_scale(nib.load(str(tree["ses"] / "func" /
                                          f"{PRE}_task-oriTask_run-{run:02d}_bold.nii.gz")))
        stem = f"{PRE}_task-oriTask_run-{run:02d}"
        for k, pose in enumerate(t["poses"]):
            m = np.loadtxt(tree["dses"] / "func" / f"{stem}_desc-flirt_xfm" / f"MAT_{k:04d}")
            got = mt.mrtools_transform(m, s_ref, s_vol)
            want = true_transform(tree["a_ref"], t["affine"], tree["pose_ref"], pose)
            assert np.allclose(got, want, atol=1e-9), (run, k)
            assert np.array_equal(got[3], [0, 0, 0, 1])


@pytest.mark.parametrize("radiological", [True, False])
def test_warpaffine3_with_the_transforms_undoes_the_motion(tmp_path, radiological):
    """Resampled the way mrTools does (warpAffine3, trilinear), each acquired volume of an
    intensity ramp lands exactly on the reference: trilinear interpolation reproduces a
    linear function, so the only error left is a wrong convention (a row/column swap, the
    inverse transform or a transposed rotation gives 3-9 % of the image's range here, the
    right one 1e-15)."""
    tree = make_tree(tmp_path, radiological=radiological, image="ramp")
    out = tmp_path / "s001"
    _export(tree, out)
    loadmat = _loadmat()                      # the transforms must come from the sidecars
    ref = tree["ref"]
    scale = np.ptp(ref)
    for run, t in tree["truth"].items():
        name = f"{SERIES[run]:03d}_Run{run:02d}_1p8mm_MB2_iPAT3_TR1p5_198"
        transforms = [np.asarray(x) for x in loadmat(out / "Raw" / "TSeries" / f"{name}.mat")
                      ["transforms"].ravel()]
        for k in range(NV):
            moved = t["raw"][..., k]
            fixed = warp_affine3(moved, transforms[k])
            ok = np.isfinite(fixed)
            assert ok.sum() > 0.6 * ok.size
            # FLIRT's .mat text holds 12 decimals: ~1e-11 mm, far below this bound
            assert np.abs(fixed - ref)[ok].max() < 1e-6 * scale, (run, k)
            if k != NV // 2 or run != 1:          # every volume but the reference had moved
                assert np.abs(transforms[k] - np.eye(4)).max() > 0.1
                assert np.abs(moved - ref).max() > 1e4 * np.abs(fixed - ref)[ok].max()


# ----------------------------------------------------------------------------- the folder
def test_session_folder_layout_names_and_data(tmp_path):
    tree = make_tree(tmp_path)
    out = tmp_path / "s001_dofmricnap"
    r = _export(tree, out)
    ts = sorted(p.name for p in (out / "Raw" / "TSeries").iterdir())
    assert ts == ["006_Run01_1p8mm_MB2_iPAT3_TR1p5_198.mat", "006_Run01_1p8mm_MB2_iPAT3_TR1p5_198.nii",
                  "007_Run02_1p8mm_MB2_iPAT3_TR1p5_198.mat", "007_Run02_1p8mm_MB2_iPAT3_TR1p5_198.nii"]
    assert sorted(p.name for p in (out / "Anatomy").iterdir()) == [
        "022_t1_mp2r_ax_p3_0p5mm_v2_INV1_ND.nii", "027_t1_mp2r_ax_p3_0p5mm_v2_UNI_Images.nii",
        "boldref_undistorted.nii"]
    # the blip-reverse scan, not the RF-off noise volumes; the record
    assert sorted(p.name for p in (out / "Etc").iterdir()) == [
        "003_BlipReverse_1p8mm_MB2_iPAT3_TR1p5.nii", "dofmricnap_export.json"]
    assert r["base_scan"] == 1 and r["scans"] == [ts[1], ts[3]]
    # uncompressed copies with the same data and header geometry
    pairs = [(out / "Raw" / "TSeries" / ts[1], tree["dses"] / "func" /
              f"{PRE}_task-oriTask_run-01_desc-preproc_bold.nii.gz"),
             (out / "Anatomy" / "027_t1_mp2r_ax_p3_0p5mm_v2_UNI_Images.nii",
              tree["ses"] / "anat" / f"{PRE}_UNIT1.nii.gz"),
             (out / "Etc" / "003_BlipReverse_1p8mm_MB2_iPAT3_TR1p5.nii",
              tree["ses"] / "fmap" / f"{PRE}_dir-AP_run-01_epi.nii.gz")]
    for dst, src in pairs:
        assert dst.read_bytes()[:2] != b"\x1f\x8b"
        with gzip.open(src, "rb") as f:
            assert dst.read_bytes() == f.read()        # nothing needed fixing here
    rec = json.loads((out / "Etc" / "dofmricnap_export.json").read_text())
    assert rec["BaseScan"] == 1 and [s["bids"] for s in rec["Scans"]] == [
        f"{PRE}_task-oriTask_run-01_bold.nii.gz", f"{PRE}_task-oriTask_run-02_bold.nii.gz"]
    assert all(f["header_fixes"] == [] for f in rec["Files"])
    assert not list(tmp_path.glob("s001_dofmricnap.partial-*"))


def test_sidecar_replicates_motioncomp(tmp_path):
    loadmat = _loadmat()
    tree = make_tree(tmp_path)
    out = tmp_path / "s"
    _export(tree, out)
    names = ["006_Run01_1p8mm_MB2_iPAT3_TR1p5_198.nii", "007_Run02_1p8mm_MB2_iPAT3_TR1p5_198.nii"]
    for k, name in enumerate(names):
        d = loadmat(out / "Raw" / "TSeries" / name.replace(".nii", ".mat"))
        assert {"evalstr", "params", "transforms", "tseriesFileName"} <= set(d)
        assert d["tseriesFileName"] == name
        assert d["evalstr"].startswith("% made by dofmricnap")      # eval() does nothing
        p = d["params"]
        # every field of motionComp's params (as in motionComp's own sidecars) ...
        for f in ("baseFrame", "baseScan", "crop", "descriptions", "driftCorrection",
                  "gradIntensityCorrection", "groupName", "interpMethod", "motionCompGroupName",
                  "niters", "robust", "sliceTimeCorrection", "sliceTimeString", "targetScans",
                  "tseriesfiles", "tSmooth"):
            assert f in p.keys(), f
        # ... with what GLM_v2's applyMotionCompTransform reads
        assert p["baseScan"] == 1.0 and p["sliceTimeCorrection"] == 0.0
        assert p["interpMethod"] == "spline" and p["sliceTimeString"] == "middle of TR"
        assert p["baseFrame"] == "mean"
        assert list(p["tseriesfiles"].ravel()) == names
        assert np.array_equal(p["targetScans"], [[1.0, 2.0]])
        assert p["crop"] is None and p["niters"] is None
        assert "TOPUP (reverse scheme)" == p["distortionCorrection"]
        assert p["interpolation"].startswith("5th-order B-spline")
        assert "mean of 50 volumes around the middle of" in p["motionReference"]
        t = d["transforms"]
        assert t.shape == (1, NV)
        run = k + 1
        for i in range(NV):
            want = true_transform(tree["a_ref"], tree["truth"][run]["affine"], tree["pose_ref"],
                                  tree["truth"][run]["poses"][i])
            assert np.asarray(t[0, i]).shape == (4, 4)
            assert np.allclose(t[0, i], want, atol=1e-6)    # FLIRT's .mat text has 12 decimals


@pytest.mark.parametrize("interp,method", [("bspline5", "spline"), ("trilinear", "linear"),
                                            ("nn", "nearest"), ("sinc", "spline")])
def test_interp_method_is_one_warpaffine3_accepts(tmp_path, interp, method):
    loadmat = _loadmat()
    tree = make_tree(tmp_path, interpolation=interp, other_grid=False)
    _export(tree, tmp_path / "s")
    p = loadmat(tmp_path / "s" / "Raw" / "TSeries" / "006_Run01_1p8mm_MB2_iPAT3_TR1p5_198.mat")["params"]
    assert p["interpMethod"] == method


def test_interpolation_read_from_older_derivative_sidecars():
    assert mt._interpolation({"Interpolation": "trilinear"}) == "trilinear"
    old = "...applied together: one combined warp and one {} interpolation per volume, on..."
    assert mt._interpolation({"Description": old.format("5th-order B-spline")}) == "bspline5"
    assert mt._interpolation({"Description": old.format("cubic B-spline (FSL applywarp)")}) == "spline"
    assert mt._interpolation({"Description": old.format("spline")}) == "spline"   # before 1d114d9
    assert mt._interpolation({"Description": old.format("sinc")}) == "sinc"
    assert mt._interpolation({"Description": "one interpolation per volume; no distortion"}) is None


def test_names_bids_and_fallbacks(tmp_path):
    tree = make_tree(tmp_path, conversion=False)
    out = tmp_path / "a"
    _export(tree, out)                       # no conversion.tsv: the sidecars' series info
    assert (out / "Raw" / "TSeries" / "006_Run01_1p8mm_MB2_iPAT3_TR1p5_198.nii").exists()
    assert (out / "Etc" / "003_BlipReverse_1p8mm_MB2_iPAT3_TR1p5.nii").exists()
    out = tmp_path / "b"
    _export(tree, out, names="bids")
    assert sorted(p.name for p in (out / "Raw" / "TSeries").glob("*.nii")) == [
        f"{PRE}_task-oriTask_run-01_desc-preproc_bold.nii",
        f"{PRE}_task-oriTask_run-02_desc-preproc_bold.nii"]
    assert (out / "Anatomy" / f"{PRE}_desc-undistorted_boldref.nii").exists()
    assert (out / "Anatomy" / f"{PRE}_UNIT1.nii").exists()
    # without any series information: the BIDS names; clashes fall back to them too
    for js in tree["ses"].rglob("*.json"):
        js.write_text("{}")
    out = tmp_path / "c"
    _export(tree, out)
    assert (out / "Raw" / "TSeries" / f"{PRE}_task-oriTask_run-01_desc-preproc_bold.nii").exists()
    assert (out / "Anatomy" / f"{PRE}_UNIT1.nii").exists()
    assert mt.series_style_name("6_Run01_1p8mm.nii.gz") == "006_Run01_1p8mm"
    assert mt.series_style_name("1_localizer_i00005.nii") == "001_localizer_i00005"
    assert mt.series_style_name("12_a.b c.nii.gz") == "012_a_b_c"      # no dots for mrInit


def test_name_clash_falls_back_to_bids_names(tmp_path):
    """Two runs with one series number and description (e.g. a scanner restarting its
    numbering) would get one name: both get their BIDS names instead."""
    tree = make_tree(tmp_path, series={1: 6, 2: 6})
    js = tree["ses"] / "func" / f"{PRE}_task-oriTask_run-02_bold.json"
    meta = json.loads(js.read_text())
    meta.update(SeriesDescription="Run01_1p8mm_MB2_iPAT3_TR1p5_198")
    js.write_text(json.dumps(meta))
    (tree["ses"] / f"{PRE}_conversion.tsv").unlink()
    _export(tree, tmp_path / "s")
    assert sorted(p.name for p in (tmp_path / "s" / "Raw" / "TSeries").glob("*.nii")) == [
        f"{PRE}_task-oriTask_run-01_desc-preproc_bold.nii",
        f"{PRE}_task-oriTask_run-02_desc-preproc_bold.nii"]


def test_no_distortion_correction(tmp_path):
    loadmat = _loadmat()
    tree = make_tree(tmp_path, sdc=False)
    _export(tree, tmp_path / "s")
    assert (tmp_path / "s" / "Anatomy" / "boldref.nii").exists()
    p = loadmat(tmp_path / "s" / "Raw" / "TSeries" / "006_Run01_1p8mm_MB2_iPAT3_TR1p5_198.mat")["params"]
    assert p["distortionCorrection"] == "none" and p["jacobianModulation"] == 0.0


def _set_header(path, end="<", **fields):
    offsets = {"scl_slope": (112, "f"), "scl_inter": (116, "f"), "xyzt_units": (123, "B"),
               "pixdim4": (92, "f")}
    with gzip.open(path, "rb") as f:
        data = bytearray(f.read())
    for k, v in fields.items():
        off, fmt = offsets[k]
        data[off:off + struct.calcsize(fmt)] = struct.pack(end + fmt, v)
    with gzip.open(path, "wb") as f:
        f.write(bytes(data))


def test_header_fixes_for_mrtools(tmp_path):
    tree = make_tree(tmp_path, other_grid=False)
    pre = tree["dses"] / "func" / f"{PRE}_task-oriTask_run-01_desc-preproc_bold.nii.gz"
    _set_header(pre, scl_slope=float("nan"), scl_inter=float("nan"), xyzt_units=2, pixdim4=0.0)
    anat = tree["ses"] / "anat" / f"{PRE}_UNIT1.nii.gz"
    _set_header(anat, scl_slope=float("nan"))
    out = tmp_path / "s"
    _export(tree, out)
    h = nib.load(str(out / "Raw" / "TSeries" / "006_Run01_1p8mm_MB2_iPAT3_TR1p5_198.nii")).header
    raw = (out / "Raw" / "TSeries" / "006_Run01_1p8mm_MB2_iPAT3_TR1p5_198.nii").read_bytes()
    assert struct.unpack("<ff", raw[112:120]) == (0.0, 0.0)
    assert raw[123] == 2 | 8 and h.get_zooms()[3] == pytest.approx(TR)
    assert h.get_xyzt_units() == ("mm", "sec")
    a = (out / "Anatomy" / "027_t1_mp2r_ax_p3_0p5mm_v2_UNI_Images.nii").read_bytes()
    assert struct.unpack("<f", a[112:116])[0] == 0.0
    rec = json.loads((out / "Etc" / "dofmricnap_export.json").read_text())
    fixes = {f["file"]: f["header_fixes"] for f in rec["Files"]}
    assert len(fixes["Raw/TSeries/006_Run01_1p8mm_MB2_iPAT3_TR1p5_198.nii"]) == 3
    assert fixes["Raw/TSeries/007_Run02_1p8mm_MB2_iPAT3_TR1p5_198.nii"] == []
    # the data themselves are untouched
    want = np.asarray(nib.load(str(tree["dses"] / "func" /
                                   f"{PRE}_task-oriTask_run-02_desc-preproc_bold.nii.gz")).dataobj)
    got = np.asarray(nib.load(str(out / "Raw" / "TSeries" / "007_Run02_1p8mm_MB2_iPAT3_TR1p5_198.nii")).dataobj)
    assert np.array_equal(got, want)


def test_inputs_are_only_read(tmp_path):
    tree = make_tree(tmp_path)
    stim = tmp_path / "261203_stim01.mat"
    savemat(stim, {"stimulus": {"x": 1.0}})
    before = _tree_state(tree["bids"], stim)
    assert str(stim) in before
    _export(tree, tmp_path / "s", etc_files=[stim])
    assert _tree_state(tree["bids"], stim) == before
    assert (tmp_path / "s" / "Etc" / "261203_stim01.mat").read_bytes() == stim.read_bytes()


@pytest.mark.parametrize("reference,series,style,base_scan", [
    (2, None, "series", 2), (1, {1: 7, 2: 6}, "series", 2), (2, {1: 7, 2: 6}, "series", 1),
    # the plan lists runs by series number (run-02 first) but the BIDS names sort run-01 first
    (1, {1: 7, 2: 6}, "bids", 1)])
def test_base_scan_and_order_follow_mrinit(tmp_path, reference, series, style, base_scan):
    """baseScan counts scans in mrInit's order (by name), whatever run is the reference and
    whatever order the plan lists the runs in; each sidecar holds its own run's motion."""
    loadmat = _loadmat()
    tree = make_tree(tmp_path, reference=reference, series=series)
    r = _export(tree, tmp_path / "s", names=style)
    sn = dict(series or SERIES)
    if style == "bids":
        names = [f"{PRE}_task-oriTask_run-{run:02d}_desc-preproc_bold.nii" for run in (1, 2)]
    else:
        names = sorted(f"{sn[run]:03d}_Run{run:02d}_1p8mm_MB2_iPAT3_TR1p5_198.nii" for run in (1, 2))
    assert r["scans"] == names and r["base_scan"] == base_scan
    for name in names:
        d = loadmat(tmp_path / "s" / "Raw" / "TSeries" / name.replace(".nii", ".mat"))
        assert d["params"]["baseScan"] == float(base_scan)
        assert list(d["params"]["tseriesfiles"].ravel()) == names
        run = int(name.split("_Run")[1][:2]) if style == "series" else int(name.split("_run-")[1][:2])
        t = tree["truth"][run]
        for i in range(NV):
            want = true_transform(tree["a_ref"], t["affine"], tree["pose_ref"], t["poses"][i])
            assert np.allclose(d["transforms"][0, i], want, atol=1e-6)
    # the base scan holds the reference volume itself
    d = loadmat(tmp_path / "s" / "Raw" / "TSeries" / names[base_scan - 1].replace(".nii", ".mat"))
    assert np.allclose(d["transforms"][0, NV // 2], np.eye(4), atol=1e-9)


def test_symlinked_folders_cannot_hide_the_inputs(tmp_path):
    """--out inside the derivatives (or the BIDS session, or sourcedata) is refused even
    when reached through a symbolic link: 'preprocess --overwrite' deletes those folders."""
    tree = make_tree(tmp_path)
    real = tmp_path / "otherdisk"
    shutil.move(str(tree["bids"] / "derivatives"), str(real))
    (tree["bids"] / "derivatives").symlink_to(real, target_is_directory=True)
    inside = real / "dofmricnap" / f"sub-{SUB}" / f"ses-{SES}" / "mrtools"
    with pytest.raises(mt.ExportError, match="is inside"):
        _export(tree, inside)
    assert not inside.exists()
    src = tree["bids"] / "sourcedata" / "dcm2niix" / f"sub-{SUB}" / f"ses-{SES}"
    src.mkdir(parents=True)
    with pytest.raises(mt.ExportError, match="is inside"):
        _export(tree, src / "mrtools")
    _export(tree, tmp_path / "fine")              # the symlinked derivatives are still read
    assert (tmp_path / "fine" / "Raw" / "TSeries").is_dir()


def test_reingested_session_is_refused(tmp_path):
    tree = make_tree(tmp_path)
    js = tree["ses"] / "func" / f"{PRE}_task-oriTask_run-02_bold.json"
    meta = json.loads(js.read_text())
    meta["SeriesNumber"] = 9
    js.write_text(json.dumps(meta))
    with pytest.raises(mt.ExportError, match="not the run that was preprocessed"):
        _export(tree, tmp_path / "s")


def test_missing_undistorted_reference_is_refused(tmp_path):
    tree = make_tree(tmp_path)
    (tree["dses"] / f"{PRE}_desc-undistorted_boldref.nii.gz").unlink()
    with pytest.raises(mt.ExportError, match="undistorted_boldref"):
        _export(tree, tmp_path / "s")


@pytest.mark.parametrize("units,pix", [(2 | 24, TR * 1e6), (2 | 16, TR * 1e3), (10, float("nan")),
                                       (2 | 16, TR)])     # "1.5 ms": mrInit would read 0.0015 s
def test_time_unit_always_seconds(tmp_path, units, pix):
    """mrInit divides microseconds by 1e7 (mrInit.m: 10e6): every TR is written in seconds."""
    tree = make_tree(tmp_path, other_grid=False)
    pre = tree["dses"] / "func" / f"{PRE}_task-oriTask_run-01_desc-preproc_bold.nii.gz"
    _set_header(pre, xyzt_units=units, pixdim4=pix)
    _export(tree, tmp_path / "s")
    raw = (tmp_path / "s" / "Raw" / "TSeries" / "006_Run01_1p8mm_MB2_iPAT3_TR1p5_198.nii").read_bytes()
    assert raw[123] & 0x38 == 8 and struct.unpack("<f", raw[92:96])[0] == pytest.approx(TR)


def test_series_numbers_of_1000_and_up_keep_their_order(tmp_path):
    tree = make_tree(tmp_path, series={1: 901, 2: 1001}, conversion=False)
    r = _export(tree, tmp_path / "s")
    assert r["scans"] == ["0901_Run01_1p8mm_MB2_iPAT3_TR1p5_198.nii",
                          "1001_Run02_1p8mm_MB2_iPAT3_TR1p5_198.nii"]
    assert (tmp_path / "s" / "Etc" / "0003_BlipReverse_1p8mm_MB2_iPAT3_TR1p5.nii").exists()
    assert mt.series_style_name("6_a.nii.gz", 4) == "0006_a"


def test_names_differing_only_in_case_count_as_a_clash():
    a = mt._Item("Anatomy", Path("a"), "001_T1", "sub-1_T1w", "anat")
    b = mt._Item("Anatomy", Path("b"), "001_t1", "sub-1_rec-x_T1w", "anat")
    c = mt._Item("Anatomy", Path("c"), "002_T2", "sub-1_T2w", "anat")
    mt._resolve({"Anatomy": [a, b, c]}, "series")
    assert [a.name, b.name, c.name] == ["sub-1_T1w", "sub-1_rec-x_T1w", "002_T2"]


def test_killed_run_cleans_up(tmp_path, monkeypatch):
    """SIGTERM (a kill) or SIGHUP (the terminal closed) mid-export removes the partial folder."""
    import signal

    tree = make_tree(tmp_path)
    calls = []

    def killed(path, variables):
        calls.append(path)
        if len(calls) == 2:
            os.kill(os.getpid(), signal.SIGTERM)
        return savemat(path, variables)

    monkeypatch.setattr(mt, "savemat", killed)
    before = signal.getsignal(signal.SIGTERM)
    with pytest.raises(SystemExit):
        _export(tree, tmp_path / "s")
    assert signal.getsignal(signal.SIGTERM) is before      # the handler is put back
    assert not (tmp_path / "s").exists() and not list(tmp_path.glob("s.partial-*"))


def test_stale_partial_folder_is_reported(tmp_path):
    tree = make_tree(tmp_path)
    (tmp_path / "s.partial-abc123").mkdir()
    lines = []
    mt.export_session(tree["bids"], SUB, SES, tmp_path / "s", log=lines.append)
    assert any("s.partial-abc123 is left from an interrupted export" in ln for ln in lines)
    assert (tmp_path / "s.partial-abc123").is_dir()          # reported, never deleted


def test_refusals(tmp_path):
    tree = make_tree(tmp_path)
    used = tmp_path / "used"
    (used / "Raw").mkdir(parents=True)
    with pytest.raises(mt.ExportError, match="not an empty folder"):
        _export(tree, used)
    assert sorted(p.name for p in used.iterdir()) == ["Raw"]
    with pytest.raises(mt.ExportError, match="is inside"):
        _export(tree, tree["ses"] / "mrtools")
    with pytest.raises(mt.ExportError, match="not a file"):
        _export(tree, tmp_path / "x", etc_files=[tmp_path])
    clash = tmp_path / "dofmricnap_export.json"
    clash.write_text("{}")
    with pytest.raises(mt.ExportError, match="already gets"):
        _export(tree, tmp_path / "x", etc_files=[clash])
    (tree["dses"] / "func" / f"{PRE}_task-oriTask_run-02_desc-flirt_xfm" / "MAT_0004").unlink()
    with pytest.raises(mt.ExportError, match="4 motion matrices for 5 volumes"):
        _export(tree, tmp_path / "x")
    assert not (tmp_path / "x").exists()
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(mt.ExportError, match="does not exist"):
        mt.export_session(empty, SUB, SES, tmp_path / "y", log=lambda s: None)


def test_not_on_the_reference_grid_is_refused(tmp_path):
    tree = make_tree(tmp_path)
    f = tree["dses"] / "func" / f"{PRE}_task-oriTask_run-02_desc-preproc_bold.nii.gz"
    save_nifti(np.zeros(SHAPE + (NV,)), tree["truth"][2]["affine"], f, tr=TR)
    with pytest.raises(mt.ExportError, match="not on the motion reference's grid"):
        _export(tree, tmp_path / "s")


def test_failure_leaves_nothing_behind(tmp_path, monkeypatch):
    tree = make_tree(tmp_path)
    calls = []

    def broken(path, variables):
        calls.append(path)
        if len(calls) == 2:
            raise OSError("disk went away")
        return savemat(path, variables)

    monkeypatch.setattr(mt, "savemat", broken)
    with pytest.raises(OSError, match="disk went away"):
        _export(tree, tmp_path / "s")
    assert not (tmp_path / "s").exists()
    assert not list(tmp_path.glob("s.partial-*")) and not list(tmp_path.glob(".*"))


def test_disk_space_is_checked_first(tmp_path, monkeypatch):
    tree = make_tree(tmp_path)
    monkeypatch.setattr(mt.shutil, "disk_usage", lambda p: shutil._ntuple_diskusage(10**12, 10**12, 1000))
    with pytest.raises(mt.ExportError, match="GB free"):
        _export(tree, tmp_path / "s")
    assert not (tmp_path / "s").exists()


def test_cli_mrtools(tmp_path, capsys):
    tree = make_tree(tmp_path)
    stim = tmp_path / "261203_stim03.mat"
    savemat(stim, {"x": 1.0})
    out = tmp_path / "s001"
    assert cli.main(["mrtools", "--bids-dir", str(tree["bids"]), "--subject", SUB, "--session",
                     SES, "--out", str(out), "--etc", str(stim)]) == 0
    text = capsys.readouterr().out
    assert "the motion reference is scan 1" in text and "mrInit" in text
    assert (out / "Etc" / "261203_stim03.mat").exists()
    with pytest.raises(SystemExit, match="error: .* is not an empty folder"):
        cli.main(["mrtools", "--bids-dir", str(tree["bids"]), "--subject", SUB, "--session",
                  SES, "--out", str(out)])


def test_export_modules_stay_out_of_the_cache_key():
    """A change to the export must not make the next 'preprocess' recompute everything."""
    assert {"mrtools.py", "matfile.py", "cli.py", "derivatives.py"} <= set(cli.OUTSIDE_PYDRA)
    src = REPO / "src" / "dofmricnap"
    for p in src.glob("*.py"):
        if p.name not in cli.OUTSIDE_PYDRA:
            text = p.read_text()
            assert "mrtools" not in text and "matfile" not in text, p.name


# ----------------------------------------------------------------------------- MAT writer
def test_matfile_round_trip(tmp_path):
    loadmat = _loadmat()
    long_name = "a" * 63
    v = {"s": "hello", "empty": "", "uni": "µm ñ", "one": 1, "pi": 3.25, "flag": True,
         "none": None, "row": np.arange(4), "mat": np.arange(6.0).reshape(2, 3),
         "cube": np.arange(24.0).reshape(2, 3, 4), "ints": np.array([[1, 2], [3, 4]], np.int16),
         "cell": ["a", 2.0, [np.eye(2), "b"], {"k": "v"}], "emptycell": [],
         "st": {"x": 1.0, long_name: "long", "nested": {"y": [1.0, 2.0]}}}
    savemat(tmp_path / "v.mat", v)
    d = loadmat(tmp_path / "v.mat")
    assert d["s"] == "hello" and d["empty"] == "" and d["uni"] == "µm ñ"
    assert d["one"] == 1.0 and d["pi"] == 3.25 and d["flag"] == 1.0 and d["none"] is None
    assert np.array_equal(d["row"], [[0, 1, 2, 3]])
    assert np.array_equal(d["mat"], v["mat"]) and np.array_equal(d["cube"], v["cube"])
    assert d["ints"].dtype == np.float64 and np.array_equal(d["ints"], v["ints"])
    c = d["cell"]
    assert c.shape == (1, 4) and c[0, 0] == "a" and c[0, 1] == 2.0
    assert np.array_equal(c[0, 2][0, 0], np.eye(2)) and c[0, 2][0, 1] == "b"
    assert c[0, 3]["k"] == "v"
    assert d["emptycell"].shape == (1, 0)
    st = d["st"]
    assert list(st.keys()) == ["x", long_name, "nested"] and st[long_name] == "long"
    y = st["nested"]["y"]                      # a list is a cell array
    assert y.shape == (1, 2) and [float(x) for x in y.ravel()] == [1.0, 2.0]


def test_matfile_layout_and_refusals(tmp_path):
    savemat(tmp_path / "a.mat", {"x": np.eye(4), "s": "abc"})
    b = (tmp_path / "a.mat").read_bytes()
    assert b[:19] == b"MATLAB 5.0 MAT-file" and b[124:128] == b"\x00\x01IM"
    pos = 128
    while pos < len(b):                       # top-level elements, each padded to 8 bytes
        mi, n = struct.unpack("<II", b[pos:pos + 8])
        assert mi == 14 and n % 8 == 0
        pos += 8 + n
    assert pos == len(b)
    for bad in ({"1x": 1.0}, {"x": {"bad name": 1.0}}, {"x": 1j}, {"x": object()},
                {"a" * 64: 1.0}):
        with pytest.raises((ValueError, TypeError)):
            savemat(tmp_path / "b.mat", bad)
    assert not list(tmp_path.glob(".*.tmp"))


# ----------------------------------------------------------------------------- for MATLAB
CHECK_README = "Synthetic data for validation/mrtools_export_check.m"


def test_matlab_check_data(tmp_path):
    """A small session for validation/mrtools_export_check.m (run in MATLAB with mrTools).

    Written to $DOFMRICNAP_MRTOOLS_CHECK_DIR, else validation/out/mrtools_check (git-ignored),
    replacing only a folder this test wrote before: session/ (made by export_session, from the
    intensity-ramp tree: run 2 is on another grid), base.nii (the reference), moved_runNN.nii
    (the runs as acquired) and python_warped_runNN.nii (each volume resampled with its
    transform as warpAffine3 does, computed here from the same float32 values MATLAB reads),
    all uncompressed for cbiReadNifti.
    """
    check = Path(os.environ.get("DOFMRICNAP_MRTOOLS_CHECK_DIR",
                                REPO / "validation" / "out" / "mrtools_check"))
    readme = check / "README.txt"
    if check.exists() and any(check.iterdir()):
        if not (readme.exists() and readme.read_text().startswith(CHECK_README)):
            pytest.fail(f"{check} exists and was not written by this test: not replacing it")
        shutil.rmtree(check)
    check.mkdir(parents=True, exist_ok=True)
    readme.write_text(                 # first, so that even a half-written folder is known as ours
        f"{CHECK_README}, written by\n"
        "tests/test_mrtools.py::test_matlab_check_data (regenerated on every test run).\n")
    tree = make_tree(tmp_path, radiological=True, image="ramp")
    _export(tree, check / "session")
    a = tree["a_ref"]
    images = {"base": (tree["ref"], a)}
    for run, t in tree["truth"].items():
        moved = np.asarray(t["raw"], np.float32).astype(float)
        tf = [true_transform(a, t["affine"], tree["pose_ref"], p) for p in t["poses"]]
        images[f"moved_run{run:02d}"] = (moved, t["affine"])
        images[f"python_warped_run{run:02d}"] = (np.stack(
            [warp_affine3(moved[..., k], tf[k]) for k in range(NV)], axis=3), a)
    for name, (data, affine) in images.items():
        img = nib.Nifti1Image(np.asarray(data, np.float32), affine)
        img.header.set_xyzt_units("mm", "sec")
        nib.save(img, str(check / f"{name}.nii"))
    assert (check / "session" / "Raw" / "TSeries" / "006_Run01_1p8mm_MB2_iPAT3_TR1p5_198.mat").exists()


def test_export_with_pe_correction_and_spm_matrices(tmp_path):
    """pe_correction's D^-1 joined every volume's premat, so it joins the transforms too;
    motion_correction spm_unwarp publishes its matrices as desc-spm_xfm."""
    loadmat = _loadmat()
    tree = make_tree(tmp_path)
    func = tree["dses"] / "func"
    stem1, stem2 = f"{PRE}_task-oriTask_run-01", f"{PRE}_task-oriTask_run-02"
    d_inv = np.eye(4)
    d_inv[1, :3] += [0.004, -0.006, 0.002]
    d_inv[1, 3] = 0.3
    from dofmricnap.fslxfm import read_mat
    write_mat(func / f"{stem1}_desc-pecorr_xfm.mat", d_inv)
    (func / f"{stem2}_desc-flirt_xfm").rename(func / f"{stem2}_desc-spm_xfm")
    _export(tree, tmp_path / "s")
    s_ref = mt.fsl_scale(nib.load(str(tree["dses"] / f"{PRE}_desc-distorted_boldref.nii.gz")))
    for run, stem, pe in ((1, stem1, d_inv), (2, stem2, np.eye(4))):
        name = f"{SERIES[run]:03d}_Run{run:02d}_1p8mm_MB2_iPAT3_TR1p5_198.mat"
        t = loadmat(tmp_path / "s" / "Raw" / "TSeries" / name)["transforms"]
        s_vol = mt.fsl_scale(nib.load(str(tree["ses"] / "func" / f"{stem}_bold.nii.gz")))
        xdir = func / f"{stem}_desc-{'spm' if run == 2 else 'flirt'}_xfm"
        for i in range(NV):
            want = mt.mrtools_transform(pe @ read_mat(xdir / f"MAT_{i:04d}"), s_ref, s_vol)
            assert np.allclose(t[0, i], want, atol=1e-6)


def test_export_composes_the_field_group_link(tmp_path):
    """sdc_fields nearest: a run's FLIRT matrices go to its field group's reference, and the
    group's rigid link (published per group) takes them to the session reference."""
    loadmat = _loadmat()
    tree = make_tree(tmp_path)
    func, xfm = tree["dses"] / "func", tree["dses"] / "xfm"
    stem2 = f"{PRE}_task-oriTask_run-02"
    meta_file = func / f"{stem2}_desc-preproc_bold.json"
    meta = json.loads(meta_file.read_text())
    meta_file.write_text(json.dumps(dict(meta, FieldGroup="ses01pepolar02")))
    link = rigid(0.4, -0.3, 0.2, 0.8, -0.5, 0.3)
    xfm.mkdir(parents=True, exist_ok=True)
    write_mat(xfm / f"{PRE}_fmapid-ses01pepolar02_desc-link_xfm.mat", link)
    _export(tree, tmp_path / "s")
    from dofmricnap.fslxfm import read_mat
    s_ref = mt.fsl_scale(nib.load(str(tree["dses"] / f"{PRE}_desc-distorted_boldref.nii.gz")))
    for run, lk in ((1, np.eye(4)), (2, link)):
        stem = f"{PRE}_task-oriTask_run-{run:02d}"
        name = f"{SERIES[run]:03d}_Run{run:02d}_1p8mm_MB2_iPAT3_TR1p5_198.mat"
        t = loadmat(tmp_path / "s" / "Raw" / "TSeries" / name)["transforms"]
        s_vol = mt.fsl_scale(nib.load(str(tree["ses"] / "func" / f"{stem}_bold.nii.gz")))
        for i in range(NV):
            m = read_mat(func / f"{stem}_desc-flirt_xfm" / f"MAT_{i:04d}")
            assert np.allclose(t[0, i], mt.mrtools_transform(lk @ m, s_ref, s_vol), atol=1e-6)
    (xfm / f"{PRE}_fmapid-ses01pepolar02_desc-link_xfm.mat").unlink()
    with pytest.raises(mt.ExportError, match="link"):
        _export(tree, tmp_path / "s2")
