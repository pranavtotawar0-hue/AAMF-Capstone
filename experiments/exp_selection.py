#!/usr/bin/env python3
"""Design selection on the DEV split using FGSM and PGD only.

Chooses the deployed indicator set and fusion rule.  DeepFool, corruptions,
drift and the eval split are deliberately *not* used here, so the later
evaluation of the chosen configuration on an unseen attack family is honest.

Criterion: mean TPR at the 5% clean-FPR operating point over successful
FGSM and PGD-10 adversarial examples at eps in {2,4,8,16}/255, subject to the
calibrated threshold (fixed on calib_b, clean only).
"""
import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import torch  # noqa: E402

from common import forward_np, indicators, load_artifacts, meta, primary, seed_all, split_pixels, write_json  # noqa: E402
from aamf.attacks import fgsm, pgd  # noqa: E402
from aamf.config import FUSION_RULES, INDICATORS_ALL  # noqa: E402
from aamf.detectors import auroc  # noqa: E402

EPS = [1, 2, 4, 8, 16]
SEL_EPS = [2, 4, 8, 16]
FPR = 0.05


def attack_all(model, pix, y, name, eps, bs=250):
    g = torch.Generator().manual_seed(0)
    outs = []
    for i in range(0, len(pix), bs):
        p, t = pix[i:i + bs], torch.from_numpy(y[i:i + bs])
        if name == "FGSM":
            outs.append(fgsm(model, p, t, eps / 255))
        else:
            outs.append(pgd(model, p, t, eps / 255, steps=10, generator=g))
    return torch.cat(outs)


def main():
    seed_all()
    m = primary()
    ref, cal, _ = load_artifacts()
    pix, y = split_pixels("dev")
    clean_logits, _ = forward_np(m, pix)
    clean_ok = clean_logits.argmax(1) == y
    s_clean = indicators(m, pix, ref)
    scores = {}
    stats = {}
    for atk in ["FGSM", "PGD-10"]:
        for e in EPS:
            adv = attack_all(m, pix, y, atk, e)
            lg, _ = forward_np(m, adv)
            succ = clean_ok & (lg.argmax(1) != y)
            s = indicators(m, adv, ref)
            scores[(atk, e)] = (s, succ)
            stats[f"{atk}@{e}"] = {"n": int(len(y)), "asr": float(succ.sum() / clean_ok.sum()),
                                   "accuracy": float((lg.argmax(1) == y).mean())}
            print(atk, e, stats[f"{atk}@{e}"], flush=True)

    # single indicators
    single = {}
    for k in INDICATORS_ALL:
        thr = cal.threshold([k], "max", FPR)
        row = {"clean_fpr_dev": float((cal.cdf(k, s_clean[k]) >= thr).mean())}
        for (atk, e), (s, succ) in scores.items():
            row[f"{atk}@{e}"] = {
                "auroc": auroc(s_clean[k][clean_ok], s[k][succ]) if succ.any() else None,
                "tpr": float((cal.cdf(k, s[k][succ]) >= thr).mean()) if succ.any() else None,
            }
        single[k] = row

    # combinations x fusion rules (sets of size 1..4 from the 8 non-legacy indicators)
    pool = [k for k in INDICATORS_ALL if k != "maha_global"]
    combos = []
    for r in range(1, 5):
        for c in itertools.combinations(pool, r):
            for rule in FUSION_RULES:
                if r == 1 and rule != "max":
                    continue
                thr = cal.threshold(c, rule, FPR)
                tprs = {}
                for (atk, e), (s, succ) in scores.items():
                    if succ.any():
                        tprs[f"{atk}@{e}"] = float((cal.fuse(s, c, rule)[succ] >= thr).mean())
                sel = np.mean([tprs[f"{a}@{e}"] for a in ["FGSM", "PGD-10"] for e in SEL_EPS])
                cost = int("squeeze" in c) * 2 + int("instability" in c) * 0.1
                combos.append({"indicators": list(c), "rule": rule, "selection_score": float(sel),
                               "clean_fpr_dev": float((cal.fuse(s_clean, c, rule) >= thr).mean()),
                               "extra_forward_passes": cost, "tpr": tprs})
    combos.sort(key=lambda r: (-round(r["selection_score"], 3), r["extra_forward_passes"], len(r["indicators"])))
    best = combos[0]
    # best within each rule for the fusion comparison
    per_rule = {rule: max((c for c in combos if c["rule"] == rule), key=lambda r: r["selection_score"])
                for rule in FUSION_RULES}
    # the original equal-weight mean rule over the mid-sem indicator set (msp, entropy, squeeze, maha_global)
    out = {
        "meta": meta({"split": "dev", "attacks": ["FGSM", "PGD-10"], "eps_255": EPS,
                      "criterion": "mean TPR@5%FPR over successful FGSM/PGD at eps 2-16/255"}),
        "attack_stats": stats,
        "single_indicators": single,
        "selected": best,
        "best_per_rule": per_rule,
        "top20": combos[:20],
        "n_configs_evaluated": len(combos),
    }
    write_json("selection.json", out)
    print("SELECTED:", best["indicators"], best["rule"], round(best["selection_score"], 3))
    for rule, r in per_rule.items():
        print(" best", rule, r["indicators"], round(r["selection_score"], 3))
    for k, v in single.items():
        print(f" {k:12s}", {a: (round(v[a]['tpr'], 2) if v[a]['tpr'] is not None else None) for a in ['FGSM@8', 'PGD-10@8', 'FGSM@2', 'PGD-10@2']})


if __name__ == "__main__":
    main()
