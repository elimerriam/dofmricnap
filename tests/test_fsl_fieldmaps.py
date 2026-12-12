"""Real FSL on a synthetic session whose B0 field CHANGES with head orientation, beyond moving
rigidly with the head: two blip-reverse scans, at the start and at the end, the head pitched
by 4 degrees between them; a local bump near the frontal sinus grows with pitch (6 Hz per
degree: 24 Hz = 3 mm of displacement at its centre for the runs near the second scan).

- `dofmricnap fields` (FieldMaps + fieldcheck) must find the bump: a local difference between
  the two fields in the anterior third well above TOPUP's split-half noise, none to speak of
  in the posterior third.
- `preprocess --sdc-fields nearest` must correct the runs after the second scan better near
  the bump than the single field does (which pe_correction cannot fix: the change is local),
  and leave the runs of the session's own group as they were.

Needs FSL (FSLDIR with bin/topup) and Pydra; a few minutes. The numbers go to
validation/out/fsl_fieldmaps.json.
"""

import json
import os
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

pytest.importorskip("pydra")
FSLDIR = os.environ.get("FSLDIR")
if not FSLDIR or not (Path(FSLDIR) / "bin" / "topup").exists():
    pytest.skip("needs FSL (FSLDIR with bin/topup)", allow_module_level=True)
pytestmark = pytest.mark.fsl

from dofmricnap import fieldcheck  # noqa: E402
from dofmricnap.plan import PreprocConfig  # noqa: E402
from dofmricnap.workflows import (  # noqa: E402
    FieldMaps, Preprocess, PreprocessFieldGroups, session_fingerprint,
)
from synth import Phantom, make_layout_session, rigid, truth_image  # noqa: E402

REPORTS = Path(__file__).resolve().parents[1] / "validation" / "out"
N_VOLS = 12
BUMP = (6.0, 0.0, (0.0, 50.0, -10.0), 10.0)       # Hz per degree of pitch / roll, centre, sigma
POSE_A = rigid()
POSE_B = rigid(0.6, -0.8, 0.4, 4.0, 0.0, 0.0)       # 4 degrees of pitch, after a break


def _wiggle(base, n, amp):
    k = np.arange(n) / (n - 1)
    return [base @ rigid(amp * np.sin(2 * np.pi * t), 0.6 * amp * np.cos(2 * np.pi * t), 0.0,
                         amp * np.sin(np.pi * t), -0.5 * amp * np.sin(2 * np.pi * t), 0.0) for t in k]


def _session(root):
    """Blip-reverse scans at the start and the end of the session; the head pitched by 4
    degrees between run-02 and run-03 (runs 1-2 are nearest to the first scan, 3-4 to the
    last, whose group reference is run-04)."""
    ph = Phantom(seed=0, pose_bumps=[BUMP])
    layout = [("blip", POSE_A), ("bold", POSE_A), ("bold", POSE_A),
              ("bold", POSE_B), ("bold", POSE_B), ("blip", POSE_B)]
    motion = {r: _wiggle(POSE_A if r <= 2 else POSE_B, N_VOLS, 0.3) for r in (1, 2, 3, 4)}
    # no MagneticFieldStrength: TOPUP's fastest stock config (b02b0_4 here) keeps this test short
    info = make_layout_session(root, ph, layout, shape=(64, 72, 36), vox=(2.5, 2.5, 2.5),
                               n_vols=N_VOLS, noise=1.0, motion=motion)
    return ph, info


def _settings(**kw):
    # one TOPUP thread: the single-field and the grouped run must agree for the session's group
    return PreprocConfig.from_dict({"topup_threads": 1, **kw}).as_dict()


def _run(cls, ses, cache, **kw):
    wf = cls(session_dir=str(ses), subject="01", session="01", settings=_settings(**kw),
             fingerprint=session_fingerprint(ses))
    return wf(cache_root=cache, worker="cf", n_procs=min(8, os.cpu_count() or 2))


def _load(f):
    return np.asarray(nib.load(os.fspath(f)).dataobj, dtype=float)


def _nrmse(x, truth, mask):
    return float(np.sqrt(np.mean((x[mask] - truth[mask]) ** 2)) / np.mean(truth[mask]))


def test_field_groups_follow_a_field_that_changes_with_pitch(tmp_path):
    ph, info = _session(tmp_path / "bids")
    ses, cache = info["session_dir"], tmp_path / "cache"

    # step 2: the field comparison
    fm = FieldMaps(session_dir=str(ses), subject="01", session="01",
                   settings=_settings(sdc_fields="nearest"), fingerprint=session_fingerprint(ses))
    maps = fm(cache_root=cache, worker="cf", n_procs=min(8, os.cpu_count() or 2))
    summary = json.loads(Path(os.fspath(maps.summary)).read_text())
    rep = fieldcheck.analyse(maps.plan, list(maps.fields), list(maps.half_a), list(maps.half_b),
                             maps.session_undistorted, summary, tmp_path / "fields")
    pair = rep["pairs"][0]
    pose_b = rep["groups"][1]["pose_vs_session"]
    assert [g["runs"] for g in maps.plan["field_groups"]] == [
        [r["name"] for r in info["runs"][:2]], [r["name"] for r in info["runs"][2:]]]

    # step 3: one field vs one field per scan
    one = _run(Preprocess, ses, cache)
    near = _run(PreprocessFieldGroups, ses, cache, sdc_fields="nearest")

    shape, aff = info["shape"], info["affine"]
    ref_pose = info["runs"][0]["poses"][(N_VOLS - 1) // 2]       # the motion reference's pose
    truth = truth_image(ph, shape, aff, ref_pose)
    head = truth > 30
    centre = (ref_pose @ np.append(BUMP[2], 1.0))[:3]
    i, j, k = np.meshgrid(*[np.arange(n) for n in shape], indexing="ij")
    xyz = np.stack([i, j, k, np.ones(shape)], axis=-1) @ aff.T
    near_bump = head & (np.linalg.norm(xyz[..., :3] - centre, axis=-1) < 2 * BUMP[3])
    rows = {}
    for r in range(4):
        a, b = _load(one.preproc_bold[r]), _load(near.preproc_bold[r])
        rows[f"run-{r + 1:02d}"] = {
            "head_nrmse_one": float(np.median([_nrmse(a[..., t], truth, head) for t in range(N_VOLS)])),
            "head_nrmse_nearest": float(np.median([_nrmse(b[..., t], truth, head) for t in range(N_VOLS)])),
            "bump_nrmse_one": float(np.median([_nrmse(a[..., t], truth, near_bump) for t in range(N_VOLS)])),
            "bump_nrmse_nearest": float(np.median([_nrmse(b[..., t], truth, near_bump) for t in range(N_VOLS)])),
            "max_rel_difference": float(np.max(np.abs(a - b)) / np.max(np.abs(a))),
        }
    report = {
        "pose_b_vs_session": pose_b,
        "field_comparison": {"shift_mm": pair["shift_mm"], "stretch_pe_percent": pair["stretch_pe_percent"],
                             "shear_percent": pair["shear_percent"], "local": pair["local"],
                             "topup_noise_at_most": pair["topup_noise_at_most"],
                             "link_error_mm": pair["link_error_mm"]},
        "runs": rows, "near_bump_voxels": int(near_bump.sum()),
        "groups": [g["label"] for g in near.plan["field_groups"]],
    }
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "fsl_fieldmaps.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))

    # the link recovers the head's pitch between the groups
    assert pose_b["pitch_deg"] == pytest.approx(4.0, abs=0.3)
    # the field comparison sees the bump in front, above TOPUP's noise, and little at the back
    loc, floor, link = pair["local"], pair["topup_noise_at_most"], pair["link_error_mm"]
    expected = np.hypot(floor["anterior"], link["anterior"])      # without a real change
    assert loc["anterior"]["rms_mm"] > 0.1 and loc["anterior"]["rms_mm"] > 3 * expected
    assert loc["posterior"]["rms_mm"] < 0.5 * loc["anterior"]["rms_mm"]
    # per-group fields correct the runs near the second scan better near the bump
    for r in ("run-03", "run-04"):
        assert rows[r]["bump_nrmse_nearest"] < 0.8 * rows[r]["bump_nrmse_one"], r
        assert rows[r]["head_nrmse_nearest"] < 1.02 * rows[r]["head_nrmse_one"], r
    # and leave the session group's runs as they were
    for r in ("run-01", "run-02"):
        assert rows[r]["max_rel_difference"] < 1e-3, r
