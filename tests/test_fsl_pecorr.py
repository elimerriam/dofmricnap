"""pe_correction with real FSL: a second run acquired with a different field.

Run 2 is "scanned" with an extra field linear in position (a shim change), so TOPUP's field,
estimated from the reverse scan and the reference run (run 1), fits run 1 but not run 2: run 2's
distortion differs by a stretch/shear along the phase-encode axis -- what pe_correction fits per
run. Without it, run 2 keeps that error; with it, run 2 must come closer to the truth (the
undistorted phantom at the reference's head position) and run 1 must not change.

Needs FSL (FSLDIR) and Pydra; ~3 min. Writes validation/out/fsl_pecorr.json.
"""

import json
import os
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

pytest.importorskip("pydra")
FSLDIR = os.environ.get("FSLDIR")
if not FSLDIR or not (Path(FSLDIR) / "bin" / "topup").exists():
    pytest.skip("needs FSL (FSLDIR with bin/topup)", allow_module_level=True)
pytestmark = pytest.mark.fsl

from dofmricnap.plan import PreprocConfig  # noqa: E402
from dofmricnap.workflows import Preprocess, session_fingerprint  # noqa: E402
from synth import (  # noqa: E402
    Phantom, make_bids_session, rigid, save_nifti, simulate_epi, truth_image, write_json,
)

REPORTS = Path(__file__).resolve().parents[1] / "validation" / "out"
N_VOLS = 12
GRAD = np.array([0.10, 0.20, -0.08])        # Hz per mm (head coordinates): the shim change


class _Shimmed:
    """The phantom with an extra field linear in position (duck-types Phantom for simulate_epi)."""

    def __init__(self, ph, grad):
        self.ph, self.grad = ph, np.asarray(grad, dtype=float)

    def g(self, q):
        return self.ph.g(q)

    def field(self, q):
        return self.ph.field(q) + q @ self.grad


def _motion(n, phase):
    k = np.arange(n) / (n - 1)
    return [rigid(0.8 * np.sin(2 * np.pi * t + phase), 0.6 * np.sin(3 * np.pi * t + 0.4),
                  -0.5 * np.cos(2 * np.pi * t), 0.8 * np.sin(2 * np.pi * t + 1.0),
                  -0.5 * np.sin(np.pi * t + phase), 0.6 * np.sin(4 * np.pi * t)) for t in k]


def _run(session_dir, cache, **settings):
    wf = Preprocess(session_dir=str(session_dir), subject="01", session="01",
                    settings=PreprocConfig.from_dict(settings).as_dict(),
                    fingerprint=session_fingerprint(session_dir))
    t0 = time.time()
    out = wf(cache_root=cache, worker="cf", n_procs=min(8, os.cpu_count() or 2))
    return out, time.time() - t0


def _median_nrmse(f, truth, mask):
    d = np.asarray(nib.load(str(f)).dataobj, dtype=float)
    return float(np.median([np.sqrt(np.mean((d[..., t][mask] - truth[mask]) ** 2)) / truth[mask].mean()
                            for t in range(d.shape[3])]))


def test_pe_correction_removes_a_field_change(tmp_path):
    ph = Phantom(seed=0)
    info = make_bids_session(tmp_path / "bids", ph, scheme="reverse", n_vols=N_VOLS,
                             motion=_motion(N_VOLS, 0.0), noise=1.0, field_strength=6.98)
    ses, shape, aff = info["session_dir"], info["shape"], info["affine"]
    rng = np.random.default_rng(11)
    vols = [simulate_epi(_Shimmed(ph, GRAD), shape, aff, p, -1, 0.05, 1.0, rng)
            for p in _motion(N_VOLS, 1.3)]
    name = "sub-01_ses-01_task-synth_run-02_bold"
    save_nifti(np.stack(vols, axis=3), aff, ses / "func" / f"{name}.nii.gz", tr=2.0)
    write_json(ses / "func" / f"{name}.json", {
        "PhaseEncodingDirection": "j-", "TotalReadoutTime": 0.05, "RepetitionTime": 2.0,
        "TaskName": "synth", "SeriesNumber": 6, "MagneticFieldStrength": 6.98})
    cache = tmp_path / "cache"
    off, t_off = _run(ses, cache, pe_correction=False)       # (on by default since 2026-12-10)
    on, t_on = _run(ses, cache, pe_correction=True, pe_correction_volumes=8)
    truth = truth_image(ph, shape, aff, info["poses"][info["reference_index"]])
    mask = truth > 30
    reports = [json.loads(Path(str(f)).read_text()) for f in on.pecorr_reports]
    report = {
        "runs": [r["name"] for r in on.plan["runs"]],
        "field_change_hz_per_mm": GRAD.tolist(),
        "median_nrmse_without": [_median_nrmse(f, truth, mask) for f in off.preproc_bold],
        "median_nrmse_with": [_median_nrmse(f, truth, mask) for f in on.preproc_bold],
        "applied": [r.get("applied") for r in reports],
        "reason_not_applied": [r.get("reason") for r in reports],
        "pe_terms_percent": [r.get("g_percent") for r in reports],
        "rigid_part_mm_deg": [[r.get("rigid_translation_mm"), r.get("rigid_rotation_deg")] for r in reports],
        "pe_displacement_rms_mm": [r.get("pe_displacement_rms_mm") for r in reports],
        "seconds": {"without": round(t_off, 1), "with": round(t_on, 1)},
    }
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "fsl_pecorr.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    w, wo = report["median_nrmse_with"], report["median_nrmse_without"]
    assert report["runs"][1].startswith("sub-01_ses-01_task-synth_run-02")
    assert report["applied"][1], report["reason_not_applied"][1]
    # run 2 had the field change: the per-run fit removes much of what it left
    assert w[1] < 0.85 * wo[1]
    # run 1 (the reference run, TOPUP's own field): no real terms, no change
    assert max(abs(x) for x in report["pe_terms_percent"][0]) < 0.15
    assert abs(w[0] - wo[0]) < 0.05 * wo[0]
    assert report["pe_displacement_rms_mm"][1] > 3 * report["pe_displacement_rms_mm"][0]
