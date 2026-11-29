#!/usr/bin/env python3
"""Fit every clean-data artefact the monitor needs.  Never touches attacks.

Outputs
  models/reference_profile.npz  class-conditional Gaussian, kNN bank (reference split = CIFAR-10 train subset)
  models/calibration.npz        per-indicator clean scores: calib_a (CDF) and calib_b (thresholds)
  models/drift_reference.npz    drift reference (calib_a) + clean PSI null per window size (calib_b)
  results/final/calibration.json  summary: thresholds, realised FPR on calib_b and on the clean eval split
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import numpy as np  # noqa: E402

from common import (  # noqa: E402
    CAL_PATH, DRIFT_REF_PATH, REF_PATH, WINDOW_SIZES, drift_features, forward_np, indicators, meta,
    primary, seed_all, split_pixels, write_json,
)
from aamf.config import INDICATORS_ALL, load_config  # noqa: E402
from aamf.detectors import Calibrator, ReferenceProfile  # noqa: E402
from aamf.drift import DriftReference  # noqa: E402


def main():
    seed_all()
    cfg = load_config()
    m = primary()
    pix_ref, y_ref = split_pixels("reference")
    _, emb_ref = forward_np(m, pix_ref)
    ref = ReferenceProfile.fit(emb_ref, y_ref)
    ref.save(REF_PATH)
    print("reference profile:", REF_PATH)

    pa, _ = split_pixels("calib_a")
    pb, _ = split_pixels("calib_b")
    sa = indicators(m, pa, ref)
    sb = indicators(m, pb, ref)
    cal = Calibrator(sa, sb)
    cal.save(CAL_PATH)
    print("calibrator:", CAL_PATH)

    fa, preda = drift_features(m, pa)
    fb, predb = drift_features(m, pb)
    dref = DriftReference.fit(fa, preda)
    dref.calibrate_psi(fb, predb, WINDOW_SIZES)
    dref.save(DRIFT_REF_PATH)
    print("drift reference:", DRIFT_REF_PATH)

    # realised FPR on held-out clean eval data for the deployed configuration
    pe, _ = split_pixels("eval")
    se = indicators(m, pe, ref)
    out = {"meta": meta(), "config_id": cfg.config_id, "deployed": {}, "per_indicator": {}}
    for name in INDICATORS_ALL:
        out["per_indicator"][name] = {
            "calib_a_mean": float(sa[name].mean()), "calib_a_std": float(sa[name].std()),
            "eval_fpr_at_5pct": float((cal.cdf(name, se[name]) >= cal.threshold([name], "max", 0.05)).mean()),
        }
    for label, fpr in [("medium", cfg.target_fpr), ("high", cfg.high_fpr), ("low", cfg.low_fpr)]:
        thr = cal.threshold(cfg.indicators, cfg.fusion_rule, fpr)
        out["deployed"][label] = {
            "target_fpr": fpr, "threshold": thr,
            "realised_fpr_calib_b": float((cal.fuse(sb, cfg.indicators, cfg.fusion_rule) >= thr).mean()),
            "realised_fpr_eval": float((cal.fuse(se, cfg.indicators, cfg.fusion_rule) >= thr).mean()),
        }
    out["deployed"]["indicators"] = cfg.indicators
    out["deployed"]["fusion_rule"] = cfg.fusion_rule
    out["psi_null_q99"] = {w: dref.psi_threshold(w, 0.99) for w in WINDOW_SIZES}
    out["psi_null_mean"] = {w: float(dref.psi_null[w].mean()) for w in WINDOW_SIZES}
    write_json("calibration.json", out)
    print({k: v for k, v in out["deployed"].items()})
    print("PSI clean-null mean by window:", out["psi_null_mean"])


if __name__ == "__main__":
    main()
