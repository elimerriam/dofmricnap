"""motion_correction: spm_unwarp with real MATLAB + SPM on synthetic data.

The synthetic session of test_fsl_synthetic (reverse scheme, known head motion and B0
distortion) is preprocessed with SPM Realign & Unwarp (TOPUP's field as SPM's voxel
displacement map) and with dofmricnap's FLIRT path. SPM must recover the truth (the undistorted
phantom at the reference's head position) about as well as FLIRT + TOPUP -- a wrong sign or unit
of the VDM would double the distortion instead of removing it -- and SPM's rigid transforms,
converted to FLIRT matrices, must be the true motion.

A second test gives the field a change with head pitch (motion-by-susceptibility, what Unwarp
models): SPM must follow it where FLIRT + TOPUP cannot, and leave the reference's position
with TOPUP's field as it is.

Needs FSLDIR, Pydra, MATLAB and SPM (found as dofmricnap doctor finds them); a few minutes.
Run with: python -m pytest -m spm -s (other selections leave these tests out: conftest.py). Writes validation/out/spm_synthetic.json and
spm_turning_field.json.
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
from dofmricnap import spm as _spm  # noqa: E402

try:
    MATLAB, SPM_DIR = _spm.find_matlab(), _spm.find_spm()
except _spm.SpmError as e:
    pytest.skip(f"needs MATLAB and SPM: {e}", allow_module_level=True)
pytestmark = [pytest.mark.spm, pytest.mark.fsl]     # run with -m spm only (conftest)

from dofmricnap import fslxfm  # noqa: E402
from dofmricnap.plan import PreprocConfig  # noqa: E402
from dofmricnap.workflows import Preprocess, session_fingerprint  # noqa: E402
from synth import (  # noqa: E402
    Phantom, fsl_true_matrix, make_bids_session, rigid, save_nifti, simulate_epi, truth_image,
)

REPORTS = Path(__file__).resolve().parents[1] / "validation" / "out"
N_VOLS = 16


def _motion(n):
    k = np.arange(n) / (n - 1)
    return [rigid(1.2 * np.sin(2 * np.pi * t), 0.9 * np.sin(3 * np.pi * t + 0.4),
                  -0.7 * np.cos(2 * np.pi * t), 1.2 * np.sin(2 * np.pi * t + 1.0),
                  -0.8 * np.sin(np.pi * t), 1.0 * np.sin(4 * np.pi * t)) for t in k]


def _run(session_dir, cache, **settings):
    wf = Preprocess(session_dir=str(session_dir), subject="01", session="01",
                    settings=PreprocConfig.from_dict(settings).as_dict(),
                    fingerprint=session_fingerprint(session_dir))
    t0 = time.time()
    out = wf(cache_root=cache, worker="cf", n_procs=min(8, os.cpu_count() or 2))
    return out, time.time() - t0


def _nrmse(x, truth, mask):
    return float(np.sqrt(np.mean((x[mask] - truth[mask]) ** 2)) / np.mean(truth[mask]))


def test_spm_unwarp_recovers_the_truth(tmp_path):
    ph = Phantom(seed=0)
    info = make_bids_session(tmp_path / "bids", ph, scheme="reverse", n_vols=N_VOLS,
                             motion=_motion(N_VOLS), noise=1.0, field_strength=6.98)
    ses, cache = info["session_dir"], tmp_path / "cache"
    # the FLIRT path as these checks were written for (pe_correction is on by default since
    # 2026-12-10; with this single run it would change little)
    flirt, t_flirt = _run(ses, cache, pe_correction=False)
    moco, _ = _run(ses, cache, sdc=False, pe_correction=False)
    spm, t_spm = _run(ses, cache, motion_correction="spm_unwarp")
    spm_nojac, _ = _run(ses, cache, motion_correction="spm_unwarp", jacobian_modulation=False)

    shape, aff, zooms, poses = info["shape"], info["affine"], info["zooms"], info["poses"]
    ref_i = info["reference_index"]
    truth = truth_image(ph, shape, aff, poses[ref_i])
    mask = truth > 30

    def med(f):
        d = np.asarray(nib.load(str(f)).dataobj, dtype=float)
        ok = mask & np.all(d != 0, axis=3)            # SPM's mask zeroes voxels some volume lacks
        return float(np.median([_nrmse(d[..., t], truth, ok) for t in range(d.shape[3])])), \
            float(ok.sum() / mask.sum())

    centre = fslxfm.image_centre_mm(shape, zooms, aff)
    errs = [fslxfm.rms_deviation(fsl_true_matrix(aff, shape, zooms, poses[t], poses[ref_i]),
                                 fslxfm.read_mat(m), centre) for t, m in enumerate(spm.mats[0])]
    raw = info["raw"]
    report = {
        "matlab": MATLAB, "spm_dir": SPM_DIR,
        "median_nrmse": {"raw": float(np.median([_nrmse(raw[..., t], truth, mask) for t in range(N_VOLS)])),
                         "motion_only": med(moco.preproc_bold[0])[0],
                         "flirt_topup": med(flirt.preproc_bold[0])[0],
                         "spm_unwarp": med(spm.preproc_bold[0])[0],
                         "spm_unwarp_no_jacobian": med(spm_nojac.preproc_bold[0])[0]},
        "spm_valid_fraction_of_head": med(spm.preproc_bold[0])[1],
        "spm_motion_error_rms_mm": {"median": float(np.median(errs)), "max": float(np.max(errs))},
        "seconds": {"flirt": round(t_flirt, 1), "spm": round(t_spm, 1)},
        "spm_files": sorted(Path(str(f)).name for f in spm.spm_files),
    }
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "spm_synthetic.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    n = report["median_nrmse"]
    # SPM's rigid transforms (after Unwarp's re-estimation), as FLIRT matrices: the true motion
    assert report["spm_motion_error_rms_mm"]["median"] < 0.5
    # the static field is applied with the right sign and unit: distortion removed, not doubled
    assert n["spm_unwarp"] < 0.7 * n["motion_only"]
    # about as good as FLIRT + TOPUP on this phantom (no orientation-dependent field here)
    assert n["spm_unwarp"] < 1.5 * n["flirt_topup"]
    assert report["spm_valid_fraction_of_head"] > 0.8


N_TURN = 24
G_TURN = np.array([0.0, 0.12, 0.06])       # Hz per mm (head coordinates) per degree of pitch


class _Turned:
    """The phantom whose field changed by ``df`` (Hz/mm, linear in head position) -- the field
    of a head pitched away from where it was when the field map was taken."""

    def __init__(self, ph, df):
        self.ph, self.df = ph, np.asarray(df, dtype=float)

    def g(self, q):
        return self.ph.g(q)

    def field(self, q):
        return self.ph.field(q) + q @ self.df


def test_spm_unwarp_models_a_field_that_turns_with_the_head(tmp_path):
    """Motion-by-susceptibility, what Unwarp is for: the field changes with pitch. The head is
    still for the first half of the run (the reference, the middle volume, is there, and so is
    the field map) and then pitches up to 2.5 deg; the field changes by G_TURN per degree. FLIRT
    + TOPUP cannot follow the change; SPM's Unwarp must, and must leave the volumes at the
    reference's position as they are -- with the static field applied there unchanged (with
    SPM's 'Average' expansion point the reference would be unwarped by the VDM minus the
    derivative fields times the run's mean pitch, 0.7 deg). Writes
    validation/out/spm_turning_field.json."""
    ph = Phantom(seed=0)
    k = np.arange(N_TURN)
    pitch = 2.5 * np.clip((k - 11) / 12.0, 0.0, None)
    poses = [rigid(0.3 * np.sin(0.5 * t), -0.2 * np.cos(0.4 * t), 0.1, pitch[t], 0.0, 0.3 * np.sin(0.3 * t))
             for t in k]
    ref_i = (N_TURN - 1) // 2
    info = make_bids_session(tmp_path / "bids", ph, scheme="reverse", n_vols=N_TURN, motion=poses,
                             noise=1.0, field_strength=6.98, fmap_pose=poses[ref_i])
    ses, shape, aff = info["session_dir"], info["shape"], info["affine"]
    rng = np.random.default_rng(5)
    vols = [simulate_epi(_Turned(ph, (pitch[t] - pitch[ref_i]) * G_TURN), shape, aff, poses[t], -1,
                         0.05, 1.0, rng) for t in k]
    save_nifti(np.stack(vols, axis=3), aff, ses / "func" / "sub-01_ses-01_task-synth_run-01_bold.nii.gz",
               tr=2.0)
    cache = tmp_path / "cache"
    flirt, _ = _run(ses, cache, reference_method="middle", pe_correction=False)
    spm, _ = _run(ses, cache, reference_method="middle", motion_correction="spm_unwarp")
    truth = truth_image(ph, shape, aff, poses[ref_i])
    mask = truth > 30

    def nrmse(f):
        d = np.asarray(nib.load(str(f)).dataobj, dtype=float)
        ok = mask & np.all(d != 0, axis=3)
        return np.array([_nrmse(d[..., t], truth, ok) for t in range(d.shape[3])])

    e_flirt, e_spm = nrmse(flirt.preproc_bold[0]), nrmse(spm.preproc_bold[0])
    still, turned = pitch == 0, pitch > 1.0
    report = {
        "pitch_deg": pitch.tolist(), "field_change_hz_per_mm_per_deg": G_TURN.tolist(),
        "nrmse_flirt_topup": e_flirt.tolist(), "nrmse_spm_unwarp": e_spm.tolist(),
        "median_still": {"flirt_topup": float(np.median(e_flirt[still])),
                         "spm_unwarp": float(np.median(e_spm[still]))},
        "median_turned_over_1deg": {"flirt_topup": float(np.median(e_flirt[turned])),
                                    "spm_unwarp": float(np.median(e_spm[turned]))},
    }
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "spm_turning_field.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k_: v for k_, v in report.items() if k_.startswith("median")}, indent=2))
    # Unwarp follows the field's change with pitch, FLIRT + TOPUP cannot
    assert report["median_turned_over_1deg"]["spm_unwarp"] < 0.9 * report["median_turned_over_1deg"]["flirt_topup"]
    # at the reference's position SPM applies TOPUP's field as it is (no expansion-point offset)
    assert report["median_still"]["spm_unwarp"] < 1.25 * report["median_still"]["flirt_topup"]
