"""The field comparison's analysis (fieldcheck.py) on synthetic fields with known differences:
a constant shift and a linear gradient (what motion correction and pe_correction absorb) must
be separated from a local bump (what only a field of its own corrects), and the split-half
noise floor must match the noise put in."""

import json

import numpy as np
import pytest

from dofmricnap import fieldcheck as fc
from synth import make_affine, save_nifti

SHAPE, VOX = (40, 48, 24), (2.0, 2.0, 2.0)
MM_PER_HZ = 0.07


def _world(affine):
    i, j, k = np.meshgrid(*[np.arange(n) for n in SHAPE], indexing="ij")
    v = np.stack([i, j, k, np.ones(SHAPE)], axis=-1)
    return (v @ affine.T)[..., :3]


def _setup(tmp_path, noise_hz=0.5, seed=0):
    rng = np.random.default_rng(seed)
    a = make_affine(SHAPE, VOX)
    x = _world(a)
    head = np.sum((x / np.array([32.0, 40.0, 18.0])) ** 2, axis=-1) < 1.0
    ref = np.where(head, 100.0, 0.0) + rng.normal(0, 1, SHAPE)
    f_a = 20.0 * np.exp(-np.sum((x - [10.0, -5.0, 0.0]) ** 2, axis=-1) / (2 * 15.0 ** 2)) + 5.0
    bump = 8.0 * np.exp(-np.sum((x - [0.0, 30.0, -4.0]) ** 2, axis=-1) / (2 * 5.0 ** 2))   # anterior
    f_b = f_a + 3.0 + 0.05 * x[..., 1] + bump
    f_c = f_a - 2.0 + 0.03 * x[..., 0]                     # shift + gradient only
    files = {}
    for name, f in (("a", f_a), ("b", f_b), ("c", f_c)):
        files[name] = str(save_nifti(f, a, tmp_path / f"field_{name}.nii.gz"))
        files[name + "1"] = str(save_nifti(f + rng.normal(0, noise_hz, SHAPE), a, tmp_path / f"h1_{name}.nii.gz"))
        files[name + "2"] = str(save_nifti(f + rng.normal(0, noise_hz, SHAPE), a, tmp_path / f"h2_{name}.nii.gz"))
    files["ref"] = str(save_nifti(ref, a, tmp_path / "ref.nii.gz"))
    plan = {"subject": "01", "session": "01", "warnings": [],
            # TOPUP's conversion: readout x voxel size along PE (j: 2 mm) = 0.07 mm per Hz
            "reference": {"name": "run-01_bold.nii.gz", "pe_dir": "j-", "readout": 0.035},
            "field_groups": [{"label": lab, "session": lab == "a", "reference": {"name": f"run-{lab}"},
                              "runs": [f"run-{lab}"], "topup": {"opposite": {"name": f"blip-{lab}"}}}
                             for lab in "abc"]}
    summary = [{"field_map_scans": [f"blip-{lab}"],
                "pose_vs_session": {"pitch_deg": p, "roll_deg": 0.0, "yaw_deg": 0.0,
                                    "rotation_deg": abs(p), "centre_shift_mm": 0.0}}
               for lab, p in (("a", 0.0), ("b", 1.5), ("c", -0.5))]
    return {"affine": a, "x": x, "head": head, "bump": bump, "files": files, "plan": plan,
            "summary": summary}


def _analyse(s, out, **kw):
    f = s["files"]
    return fc.analyse(s["plan"], [f["a"], f["b"], f["c"]], [f["a1"], f["b1"], f["c1"]],
                      [f["a2"], f["b2"], f["c2"]], f["ref"], s["summary"], out, **kw)


def test_shift_gradient_and_local_part_are_separated(tmp_path):
    s = _setup(tmp_path)
    rep = _analyse(s, tmp_path / "out")
    pairs = {(p["a"], p["b"]): p for p in rep["pairs"]}
    mask = fc.analysis_mask(np.where(s["head"], 100.0, 0.0), [np.ones(SHAPE)])
    y_mean = s["x"][..., 1][mask].mean()

    ab = pairs[("a", "b")]
    # the constant is the displacement at the brain's centre; the gradient 0.05 Hz/mm along
    # scanner y = 0.35 % along -PE ("j-" points posterior here)
    assert ab["shift_mm"] == pytest.approx(MM_PER_HZ * (3.0 + 0.05 * y_mean), abs=0.01)
    assert ab["gradient_percent_scanner_xyz"] == pytest.approx([0.0, 100 * 0.05 * MM_PER_HZ, 0.0], abs=0.02)
    assert ab["stretch_pe_percent"] == pytest.approx(-100 * 0.05 * MM_PER_HZ, abs=0.02)
    assert ab["shear_percent"] < 0.03
    # the local part is the bump: in the anterior third, not the posterior one
    bump_mm = s["bump"][mask] * MM_PER_HZ
    assert ab["local"]["brain"]["rms_mm"] == pytest.approx(np.sqrt(np.mean(bump_mm ** 2)), rel=0.15)
    assert ab["local"]["anterior"]["rms_mm"] > 10 * ab["local"]["posterior"]["rms_mm"]
    assert ab["local"]["anterior"]["p95_mm"] > ab["local"]["anterior"]["rms_mm"]

    ac = pairs[("a", "c")]
    assert ac["local"]["brain"]["rms_mm"] < 1e-6         # an affine difference only
    assert ac["gradient_percent_scanner_xyz"][0] == pytest.approx(100 * 0.03 * MM_PER_HZ, abs=1e-6)


def test_noise_floor_from_the_halves(tmp_path):
    s = _setup(tmp_path, noise_hz=0.5)
    rep = _analyse(s, tmp_path / "out")
    expected = np.sqrt(2) * 0.5 * MM_PER_HZ               # difference of two noisy halves
    for g in rep["groups"]:
        assert g["split_half"]["available"]
        assert g["split_half"]["local"]["brain"]["rms_mm"] == pytest.approx(expected, rel=0.05)
    for p in rep["pairs"]:
        assert p["topup_noise_at_most"]["brain"] == pytest.approx(expected, rel=0.05)


def test_report_files_maps_and_text(tmp_path):
    import nibabel as nib

    s = _setup(tmp_path)
    out = tmp_path / "out"
    rep = _analyse(s, out)
    fc.write_report(rep, out)
    assert json.loads((out / "fields_report.json").read_text())["pairs"][0]["a"] == "a"
    text = (out / "fields_report.txt").read_text()
    assert "a vs b" in text and "TOPUP noise" in text and "link error" in text and "posterior" in text
    for name in ("mask", "regions", "displacement_b_mm", "difference_a_b_mm", "local_a_b_mm",
                 "splithalf_c_local_mm"):
        assert nib.load(out / "maps" / f"{name}.nii.gz").shape == SHAPE, name
    regions = np.asarray(nib.load(out / "maps" / "regions.nii.gz").dataobj)
    assert set(np.unique(regions)) == {0, 1, 2, 3}


def test_missing_halves_and_fields_outside_their_view(tmp_path):
    s = _setup(tmp_path)
    f = s["files"]
    import nibabel as nib

    img = nib.load(f["c"])
    data = np.asarray(img.dataobj).copy()
    data[:, :, -6:] = 0.0                                 # a rotated slab: no field up there
    nib.save(nib.Nifti1Image(data, img.affine, img.header), f["c"])
    rep = fc.analyse(s["plan"], [f["a"], f["b"], f["c"]], [f["a1"], None, f["c1"]],
                     [f["a2"], None, f["c2"]], f["ref"], s["summary"], tmp_path / "out",
                     why_no_halves=[None, "its field-map scan has a single volume", None])
    assert rep["groups"][1]["split_half"] == {"available": False,
                                              "reason": "its field-map scan has a single volume"}
    pairs = {(p["a"], p["b"]): p for p in rep["pairs"]}
    assert pairs[("a", "b")]["topup_noise_at_most"]["brain"] is None
    assert pairs[("a", "c")]["topup_noise_at_most"]["brain"] is not None
    head = fc.analysis_mask(np.where(s["head"], 100.0, 0.0), [np.ones(SHAPE)])
    assert rep["head_voxels_compared"] < head.sum()
    assert pairs[("a", "c")]["local"]["brain"]["rms_mm"] < 1e-6     # zeros were not compared


def test_roi_and_grid_checks(tmp_path):
    s = _setup(tmp_path)
    f = s["files"]
    roi = np.zeros(SHAPE)
    roi[:, 30:, :] = 1
    roi_file = str(save_nifti(roi, s["affine"], tmp_path / "roi.nii.gz"))
    rep = _analyse(s, tmp_path / "out", roi=roi_file)
    assert rep["regions"]["roi"] > 0 and "roi" in rep["pairs"][0]["local"]
    other = str(save_nifti(roi, make_affine(SHAPE, (2.5, 2.0, 2.0)), tmp_path / "bad.nii.gz"))
    with pytest.raises(ValueError, match="grid"):
        _analyse(s, tmp_path / "out2", roi=other)


def test_link_error_estimate_and_unit_note(tmp_path):
    """The link error: what a LINK_PRECISION_MM error of a group's rigid link adds, from the
    displacement's gradient; the session's own group has no link."""
    s = _setup(tmp_path)
    s["plan"]["warnings"] = ["readout times unknown: 0.05 s assumed for every scan (...)"]
    rep = _analyse(s, tmp_path / "out")
    pairs = {(p["a"], p["b"]): p for p in rep["pairs"]}
    import nibabel as nib

    mask = np.asarray(nib.load(tmp_path / "out" / "maps" / "mask.nii.gz").dataobj).astype(bool)

    def grad2(name):
        d = np.asarray(nib.load(s["files"][name]).dataobj, dtype=float) * MM_PER_HZ
        return sum(g ** 2 for g in np.gradient(d, *VOX))

    p = fc.LINK_PRECISION_MM
    # a (the session's group) vs c: only c's link counts
    want_ac = np.sqrt(np.mean((grad2("c") * p ** 2 / 3.0)[mask]))
    assert pairs[("a", "c")]["link_error_mm"]["brain"] == pytest.approx(want_ac, rel=1e-6)
    # b vs c: both links
    want_bc = np.sqrt(np.mean(((grad2("b") + grad2("c")) * p ** 2 / 3.0)[mask]))
    assert pairs[("b", "c")]["link_error_mm"]["brain"] == pytest.approx(want_bc, rel=1e-6)
    assert rep["mm_per_hz"] == pytest.approx(MM_PER_HZ)
    assert "assumed readout" in rep["mm_per_hz_note"] and "assumed readout" in fc.format_report(rep)


def test_robust_affine_ignores_a_local_outlier():
    rng = np.random.default_rng(1)
    x = rng.uniform(-50, 50, (3, 5000))
    v = 0.2 + 0.01 * x[0] - 0.02 * x[2]
    v_out = v.copy()
    v_out[:200] += 3.0                                    # a sharp local difference
    c, g, r = fc.robust_affine(v_out, x)
    xm = x.mean(axis=1)
    assert c == pytest.approx(0.2 + 0.01 * xm[0] - 0.02 * xm[2], abs=1e-6)
    assert g == pytest.approx([0.01, 0.0, -0.02], abs=1e-7)
    assert np.allclose(r[200:], 0.0, atol=1e-6) and np.allclose(r[:200], 3.0, atol=1e-6)
