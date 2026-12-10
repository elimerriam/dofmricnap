"""Real FSL on synthetic data with KNOWN head motion and distortion.

A smooth head phantom is "scanned" with a B0 field that displaces the image along the
phase-encoding axis by up to 3.5 voxels (8.75 mm) and with rigid head motion of about
+-1.5 mm / +-1.5 degrees over the run. The pipeline's output is compared with the truth:
the undistorted phantom at the motion reference's head position.

It needs FSL (FSLDIR) and Pydra (minutes). A JSON report per scheme is written
to validation/out/ so the numbers can be read later.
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

from dofmricnap import fslxfm  # noqa: E402
from dofmricnap.plan import PreprocConfig  # noqa: E402
from dofmricnap.workflows import Preprocess, session_fingerprint  # noqa: E402
from synth import (  # noqa: E402
    Phantom, fsl_true_matrix, make_bids_session, rigid, truth_field, truth_image,
)

REPORTS = Path(__file__).resolve().parents[1] / "validation" / "out"
N_VOLS = 24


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


def _corr(x, truth, mask):
    return float(np.corrcoef(x[mask], truth[mask])[0, 1])


def _load(f):
    return np.asarray(nib.load(f).dataobj, dtype=float)


def _field_accuracy(est, true, mask):
    """TOPUP's field vs the true one (Hz) inside the head. TOPUP's sign convention is not
    the simulator's, so the sign is taken from the correlation and reported."""
    r = float(np.corrcoef(est[mask], true[mask])[0, 1])
    s = 1.0 if r >= 0 else -1.0
    strong = mask & (np.abs(true) > 40.0)
    err = s * est - true
    return {"field_corr": abs(r), "field_sign": s,
            "field_rmse_hz": float(np.sqrt(np.mean(err[mask] ** 2))),
            "field_rmse_hz_where_above_40hz": float(np.sqrt(np.mean(err[strong] ** 2)))
            if strong.any() else None}


@pytest.mark.parametrize("scheme", ["reverse", "pair"])
def test_synthetic_recovery(tmp_path, scheme):
    ph = Phantom(seed=0)
    # sidecars say 7T, as for 7T data, so 'auto' picks b02b0_7T.cnf where FSL has it
    info = make_bids_session(tmp_path / "bids", ph, scheme=scheme, n_vols=N_VOLS,
                             motion=_motion(N_VOLS), noise=1.0, field_strength=6.98)
    ses, cache = info["session_dir"], tmp_path / "cache"
    out, t_sdc = _run(ses, cache)          # defaults: Jacobian applied, pe_correction on (2026-12-10)
    unmod, _ = _run(ses, cache, jacobian_modulation=False)        # only the resampling reruns
    moco, t_moco = _run(ses, cache, sdc=False)
    fslspline, _ = _run(ses, cache, interpolation="spline")      # FSL's cubic, the old default

    shape, aff, zooms, poses = info["shape"], info["affine"], info["zooms"], info["poses"]
    ref_i = info["reference_index"]
    truth = truth_image(ph, shape, aff, poses[ref_i])
    mask = truth > 30
    jac = np.asarray(nib.load(out.jacobian).dataobj, dtype=float)
    sdc = np.asarray(nib.load(out.preproc_bold[0]).dataobj, dtype=float)
    sdc_u = np.asarray(nib.load(unmod.preproc_bold[0]).dataobj, dtype=float)
    mc = np.asarray(nib.load(moco.preproc_bold[0]).dataobj, dtype=float)
    spl = np.asarray(nib.load(fslspline.preproc_bold[0]).dataobj, dtype=float)
    raw = info["raw"]

    per_vol = []
    for t in range(N_VOLS):
        per_vol.append({
            "raw": _nrmse(raw[..., t], truth, mask),
            "motion_only": _nrmse(mc[..., t], truth, mask),
            "sdc_unmodulated": _nrmse(sdc_u[..., t], truth, mask),
            "sdc": _nrmse(sdc[..., t], truth, mask),
            "sdc_fsl_spline": _nrmse(spl[..., t], truth, mask),
            "corr_raw": _corr(raw[..., t], truth, mask),
            "corr_sdc": _corr(sdc[..., t], truth, mask),
        })
    med = {k: float(np.median([v[k] for v in per_vol])) for k in per_vol[0]}
    # the modulation is the voxel-wise product with the published Jacobian, times pe_correction's
    # constant det F (1 / det of the run's published F^-1; 1 when the fit is not applied)
    pe_mat = fslxfm.read_mat(out.pecorr_mats[0])
    det_f = 1.0 / float(np.linalg.det(pe_mat[:3, :3]))
    pecorr_report = json.loads(Path(str(out.pecorr_reports[0])).read_text())
    modulation_max_rel_diff = float(np.max(np.abs(sdc_u * jac[..., None] * det_f - sdc))
                                    / np.max(np.abs(sdc)))

    centre = fslxfm.image_centre_mm(shape, zooms, aff)
    errs = []
    for t, m in enumerate(out.mats[0]):
        true_m = fsl_true_matrix(aff, shape, zooms, poses[t], poses[ref_i])
        errs.append(fslxfm.rms_deviation(true_m, fslxfm.read_mat(m), centre))
    true_motion = [fslxfm.rms_deviation(np.eye(4), fsl_true_matrix(aff, shape, zooms, poses[t],
                                                                   poses[ref_i]), centre)
                   for t in range(N_VOLS)]

    topup_info = json.loads(Path(str(next(f for f in out.topup_files
                                          if str(f).endswith("topup_info.json")))).read_text())
    report = {
        "scheme": scheme, "plan_scheme": out.plan["scheme"], "n_vols": N_VOLS,
        "interpolation": PreprocConfig().interpolation,
        "topup_config": topup_info["config"], "topup_padding": topup_info["padding"],
        "seconds_sdc": round(t_sdc, 1), "seconds_motion_only": round(t_moco, 1),
        "median_nrmse": med,
        "modulation_max_rel_diff": modulation_max_rel_diff,
        "topup_field": _field_accuracy(_load(out.field_hz), truth_field(ph, shape, aff, poses[ref_i]),
                                       mask),
        "motion_error_rms_mm": {"median": float(np.median(errs)), "max": float(np.max(errs))},
        "true_motion_rms_mm": {"median": float(np.median(true_motion)), "max": float(np.max(true_motion))},
        "per_volume": per_vol,
        "plan_warnings": out.plan["warnings"],
        "pe_correction": {k: pecorr_report.get(k) for k in ("applied", "reason", "g_percent",
                                                          "rigid_translation_mm", "rigid_rotation_deg")},
    }
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / f"fsl_synthetic_{scheme}.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "per_volume"}, indent=2))

    assert out.plan["scheme"] == scheme
    if (Path(FSLDIR) / "etc" / "flirtsch" / "b02b0_7T.cnf").exists():
        assert report["topup_config"] == "b02b0_7T.cnf"       # the default path for 7T data
    # motion is recovered to a fraction of a millimetre
    assert report["motion_error_rms_mm"]["median"] < 0.5
    # distortion correction (with the Jacobian, the default) removes most of what motion
    # correction alone leaves behind; without the Jacobian the intensity pile-up remains
    assert med["sdc"] < 0.6 * med["motion_only"]
    assert med["sdc"] < 0.5 * med["raw"]
    assert med["sdc"] < med["sdc_unmodulated"]
    assert med["corr_sdc"] > 0.97
    assert modulation_max_rel_diff < 1e-4
    # the default 5th-order B-spline (bspline.py) and FSL's cubic spline recover the truth alike
    # on this smooth phantom; the quintic keeps more fine detail, noise included (recorded)
    assert med["sdc"] < 1.25 * med["sdc_fsl_spline"]
    assert report["topup_field"]["field_corr"] > 0.9


def test_topup_configs_on_strong_7t_like_field(tmp_path):
    """The stock config for this grid (b02b0_4) vs b02b0_7T.cnf on a large and sharp field.

    Field: the default one x 1.5 plus a 35 Hz bump (sigma 7 mm) near the frontal sinus: up to
    130 Hz = 6.5 voxels = 16 mm of displacement and 6-fold signal compression on one
    polarity (still invertible). Reverse scheme, 12 volumes. Both configs must correct well;
    which is better is recorded, not asserted (validation/out/fsl_topup_configs.json).
    First run 2026-12-06: b02b0_4 0.0161 / 2.96 Hz / 28 s, b02b0_7T 0.0168 / 3.12 Hz / 32 s
    (no meaningful difference; the 7T config became the 7T default).
    """
    if not (Path(FSLDIR) / "etc" / "flirtsch" / "b02b0_7T.cnf").exists():
        pytest.skip("this FSL has no b02b0_7T.cnf")
    n = 12
    ph = Phantom(seed=0, field_scale=1.5, sharp_amp=35.0)
    info = make_bids_session(tmp_path / "bids", ph, scheme="reverse", n_vols=n,
                             motion=_motion(n), noise=1.0)
    ses, cache = info["session_dir"], tmp_path / "cache"
    shape, aff, poses, ref_i = info["shape"], info["affine"], info["poses"], info["reference_index"]
    truth = truth_image(ph, shape, aff, poses[ref_i])
    f_true = truth_field(ph, shape, aff, poses[ref_i])
    mask = truth > 30
    moco, _ = _run(ses, cache, sdc=False)
    mc = _load(moco.preproc_bold[0])
    raw = info["raw"]
    results = {}
    for cfg in ("b02b0_4.cnf", "b02b0_7T.cnf"):
        out, secs = _run(ses, cache, topup_config=cfg)
        sdc = _load(out.preproc_bold[0])
        info_json = next(f for f in out.topup_files if str(f).endswith("topup_info.json"))
        results[cfg] = {
            "config_used": json.loads(Path(str(info_json)).read_text())["config"],
            "seconds": round(secs, 1),
            "median_nrmse": float(np.median([_nrmse(sdc[..., t], truth, mask) for t in range(n)])),
            "median_corr": float(np.median([_corr(sdc[..., t], truth, mask) for t in range(n)])),
            **_field_accuracy(_load(out.field_hz), f_true, mask),
        }
    report = {
        "field": "default x 1.5 + 35 Hz bump (sigma 7 mm) at (0, 64, -14) mm",
        "max_true_field_hz_in_head": float(np.abs(f_true[mask]).max()),
        "raw_median_nrmse": float(np.median([_nrmse(raw[..., t], truth, mask) for t in range(n)])),
        "motion_only_median_nrmse": float(np.median([_nrmse(mc[..., t], truth, mask) for t in range(n)])),
        "configs": results,
    }
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "fsl_topup_configs.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    for r in results.values():
        assert r["median_nrmse"] < 0.6 * report["motion_only_median_nrmse"]
        assert r["field_corr"] > 0.9
