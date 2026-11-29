#!/usr/bin/env python3
"""E7: adaptive (detector-aware) attack against the deployed monitor (EVAL split).

Threat model: white-box.  The attacker knows the model, the indicator set
(squeeze + class-conditional Mahalanobis), the clean statistics used to
normalise them and the fusion form.  It runs PGD-20 (L-inf) maximising

        CE(f(x), y)  -  lambda * D(x)

where D is a smooth surrogate of the deployed detector (standardised
indicators, soft-max, straight-through gradient for bit-depth squeezing:
BPDA, Athalye et al. 2018).  lambda = 0 is plain PGD-20.

Evaluation uses the REAL deployed detector and thresholds (not the surrogate).
"Evasion" = misclassified AND fused score below the MEDIUM threshold.
Limitations: one surrogate, one optimiser, fixed step schedule; a stronger
adaptive attacker (EOT, more steps, tuned lambda per sample) can only do better.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from common import FINAL_RESULTS_DIR, Timer, indicators, load_artifacts, meta, primary, seed_all, split_pixels, write_json  # noqa: E402
from aamf import attacks  # noqa: E402
from aamf.config import load_config  # noqa: E402
from aamf.detectors import DifferentiableDetector  # noqa: E402

LAMBDAS = [0.0, 0.1, 0.3, 1.0, 3.0, 10.0]
EPS = [4, 8]
VARIANTS = [("ce", LAMBDAS), ("margin", [0.0, 0.3, 1.0, 3.0, 10.0])]  # CE objective; C&W hinge (kappa=5)
STEPS = {"ce": 20, "margin": 50}
N = 500


def main():
    seed_all()
    cfg = load_config()
    m = primary()
    ref, cal, _ = load_artifacts()
    pix, y = split_pixels("eval")
    sub = np.sort(np.random.default_rng(5).choice(len(y), N, replace=False))
    pix, y = pix[sub], y[sub]
    with torch.no_grad():
        clean_ok = m(attacks.normalize(pix)).argmax(1).numpy() == y
    det = DifferentiableDetector(m, ref, cal, cfg.indicators)
    t_med = cal.threshold(cfg.indicators, cfg.fusion_rule, cfg.target_fpr)
    t_high = cal.threshold(cfg.indicators, cfg.fusion_rule, cfg.high_fpr)
    rows = []
    for variant, lams in VARIANTS:
      for eps in EPS:
        for lam in lams:
            with Timer() as t:
                advs = []
                for i in range(0, N, 100):
                    advs.append(attacks.pgd(m, pix[i:i + 100], torch.from_numpy(y[i:i + 100]), eps / 255,
                                            steps=STEPS[variant], detector_loss=det, lam=lam, loss=variant,
                                            generator=torch.Generator().manual_seed(i)))
                adv = torch.cat(advs)
            with torch.no_grad():
                pred = m(attacks.normalize(adv)).argmax(1).numpy()
            succ = clean_ok & (pred != y)
            s = indicators(m, adv, ref, cfg.indicators)
            fused = cal.fuse(s, cfg.indicators, cfg.fusion_rule)
            flagged = fused >= t_med
            row = {"objective": variant, "steps": STEPS[variant], "eps_255": eps, "lambda": lam, "n_clean_correct": int(clean_ok.sum()),
                   "attack_success_rate": float(succ.sum() / clean_ok.sum()),
                   "tpr_medium_on_successful": float(flagged[succ].mean()) if succ.any() else None,
                   "tpr_high_on_successful": float((fused >= t_high)[succ].mean()) if succ.any() else None,
                   "evasion_rate": float((succ & ~flagged).sum() / clean_ok.sum()),
                   "mean_norm_maha": float(cal.cdf("maha", s["maha"][succ]).mean()) if succ.any() else None,
                   "mean_norm_squeeze": float(cal.cdf("squeeze", s["squeeze"][succ]).mean()) if succ.any() else None,
                   "seconds": round(t.s, 1)}
            rows.append(row)
            print(row, flush=True)
    pd.DataFrame(rows).to_csv(FINAL_RESULTS_DIR / "adaptive.csv", index=False)
    write_json("adaptive.json", {"meta": meta({"split": "eval", "n": N, "variants": VARIANTS, "steps": STEPS,
                                               "threat_model": "white-box incl. detector; BPDA for squeezing"}),
                                 "results": rows})


if __name__ == "__main__":
    main()
