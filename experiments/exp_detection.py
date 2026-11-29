#!/usr/bin/env python3
"""E1-E4: attack families, controls, detector-by-detector, fusion rules, ablation (EVAL split).

The deployed configuration (indicators + fusion rule) was fixed beforehand on
the dev split with FGSM/PGD only (exp_selection.py).  DeepFool is the unseen
family.  Thresholds come from clean calib_b; nothing here is re-tuned.

Usage: python experiments/exp_detection.py [--n 1000]
"""
import argparse
import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from common import (  # noqa: E402
    FINAL_RESULTS_DIR, Timer, forward_np, indicators, load_artifacts, meta, primary, seed_all, split_pixels, write_json,
)
from aamf import attacks  # noqa: E402
from aamf.config import BASELINE_PATH, FALLBACK_CKPT_PATH, FUSION_RULES, load_config  # noqa: E402
from aamf.detectors import auroc  # noqa: E402
from aamf.legacy import Baseline  # noqa: E402
from aamf.model import load_checkpoint  # noqa: E402

IND = ["msp", "entropy", "margin", "energy", "squeeze", "maha", "maha_global", "knn", "instability"]


def run_attack(m, pix, y, name, eps, bs=200):
    g = torch.Generator().manual_seed(0)
    out = []
    for i in range(0, len(pix), bs):
        p, t = pix[i:i + bs], torch.from_numpy(y[i:i + bs])
        if name == "FGSM":
            out.append(attacks.fgsm(m, p, t, eps / 255))
        elif name == "PGD-10":
            out.append(attacks.pgd(m, p, t, eps / 255, steps=10, generator=g))
        elif name == "DeepFool":
            out.append(attacks.deepfool(m, p))
    return torch.cat(out)


def _softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


@torch.no_grad()
def predict(model, pix, bs=500):
    return np.concatenate([model(attacks.normalize(pix[i:i + bs])).argmax(1).numpy() for i in range(0, len(pix), bs)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000)
    args = ap.parse_args()
    seed_all()
    cfg = load_config()
    m = primary()
    fb, _ = load_checkpoint(FALLBACK_CKPT_PATH)
    ref, cal, _ = load_artifacts()
    legacy = Baseline(BASELINE_PATH)
    dep, rule = cfg.indicators, cfg.fusion_rule
    t_med, t_high = cal.threshold(dep, rule, cfg.target_fpr), cal.threshold(dep, rule, cfg.high_fpr)

    pix_all, y_all = split_pixels("eval")
    rng = np.random.default_rng(0)
    sub = np.sort(rng.choice(len(y_all), args.n, replace=False))
    pix, y = pix_all[sub], y_all[sub]

    # clean: FPR on the full eval split (4000)
    s_clean_all = indicators(m, pix_all, ref, IND)
    lg_all, emb_all = forward_np(m, pix_all)
    legacy_clean = np.array([legacy.maha_score(e) for e in emb_all])
    clean_ok = lg_all.argmax(1)[sub] == y
    s_clean = {k: v[sub] for k, v in s_clean_all.items()}

    conditions = []
    for atk, eps_list in [("FGSM", [1, 2, 4, 8, 16]), ("PGD-10", [1, 2, 4, 8, 16]), ("DeepFool", [None])]:
        for e in eps_list:
            with Timer() as t:
                adv = run_attack(m, pix, y, atk, e)
            conditions.append((atk, e, adv, t.s))
            print(atk, e, f"{t.s:.1f}s", flush=True)
    controls = []
    g = torch.Generator().manual_seed(1)
    for sig in [1, 4, 8, 16]:
        controls.append(("Gaussian noise", sig, attacks.gaussian_noise(pix, sig / 255, g)))
    for c in attacks.CORRUPTIONS:
        for sev in [1, 3, 5]:
            controls.append((c, sev, attacks.corrupt(pix, c, sev)))

    rows, per_ind, fusion_rows, ablation = [], [], [], []
    combos_pool = ["squeeze", "maha", "knn", "margin", "energy", "instability"]
    for kind, (name, mag, x, *rest) in [("attack", c) for c in conditions] + [("control", c) for c in controls]:
        lg, emb = forward_np(m, x)
        pred = lg.argmax(1)
        s = indicators(m, x, ref, IND)
        fused = cal.fuse(s, dep, rule)
        legacy_s = np.array([legacy.maha_score(e_) for e_ in emb])
        if kind == "attack":
            target = clean_ok & (pred != y)  # successful adversarial examples
        else:
            target = np.ones(len(y), bool)   # every corrupted image (a "flag" here is a non-adversarial alarm)
        fb_pred = predict(fb, x)
        flag_med = fused >= t_med
        flag_high = fused >= t_high
        linf = attacks.linf(x, pix).numpy() * 255
        l2 = attacks.l2(x, pix).numpy()
        row = {
            "kind": kind, "condition": name, "magnitude": mag, "n": int(len(y)),
            "n_target": int(target.sum()),
            "primary_accuracy": float((pred == y).mean()),
            "attack_success_rate": float(target.sum() / max(clean_ok.sum(), 1)) if kind == "attack" else None,
            "mean_linf_255": float(linf.mean()), "median_l2": float(np.median(l2)),
            "flag_rate_medium": float(flag_med[target].mean()) if target.any() else None,
            "flag_rate_high": float(flag_high[target].mean()) if target.any() else None,
            "auroc_deployed": auroc(cal.fuse(s_clean, dep, rule)[clean_ok], fused[target]) if target.any() else None,
            "midsem_detector_flag_rate": float((legacy_s[target] >= 0.80).mean()) if target.any() else None,
            "midsem_detector_auroc": auroc(legacy_clean[sub][clean_ok], legacy_s[target]) if target.any() else None,
            "mean_confidence_target": float(_softmax(lg[target]).max(1).mean()) if target.any() else None,
            "fallback_accuracy_on_flagged": float((fb_pred[target & flag_high] == y[target & flag_high]).mean())
            if (target & flag_high).any() else None,
            "fallback_accuracy_all": float((fb_pred == y).mean()),
            "served_accuracy": float(np.where(flag_high, fb_pred == y, pred == y).mean()),
            "generation_s": float(rest[0]) if rest else None,
        }
        rows.append(row)
        if target.any():
            for k in IND:
                thr = cal.threshold([k], "max", 0.05)
                per_ind.append({"condition": name, "magnitude": mag, "kind": kind, "indicator": k,
                                "auroc": auroc(s_clean[k][clean_ok], s[k][target]),
                                "tpr_at_5fpr": float((cal.cdf(k, s[k][target]) >= thr).mean())})
            if kind == "attack":
                for r in FUSION_RULES:
                    for ind_set in [dep, ["squeeze", "maha", "knn"], ["msp", "entropy", "squeeze", "maha_global"]]:
                        th = cal.threshold(ind_set, r, 0.05)
                        fusion_rows.append({"condition": name, "magnitude": mag, "rule": r,
                                            "indicators": "+".join(ind_set),
                                            "tpr_at_5fpr": float((cal.fuse(s, ind_set, r)[target] >= th).mean())})
                for rr in range(1, 4):
                    for c in itertools.combinations(combos_pool, rr):
                        th = cal.threshold(c, "fisher", 0.05)
                        ablation.append({"condition": name, "magnitude": mag, "indicators": "+".join(c),
                                         "tpr_at_5fpr": float((cal.fuse(s, c, "fisher")[target] >= th).mean())})
        print(name, mag, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()
                          if k in ("primary_accuracy", "flag_rate_medium", "auroc_deployed", "midsem_detector_flag_rate")},
              flush=True)

    clean_fused = cal.fuse(s_clean_all, dep, rule)
    clean_summary = {
        "n": int(len(y_all)),
        "primary_accuracy": float((lg_all.argmax(1) == y_all).mean()),
        "fpr_medium": float((clean_fused >= t_med).mean()),
        "fpr_high": float((clean_fused >= t_high).mean()),
        "midsem_detector_fpr_at_0.80": float((legacy_clean >= 0.80).mean()),
        "fallback_accuracy": float((predict(fb, pix_all) == y_all).mean()),
        "served_accuracy": float(np.where(clean_fused >= t_high, predict(fb, pix_all) == y_all,
                                          lg_all.argmax(1) == y_all).mean()),
    }
    FINAL_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(FINAL_RESULTS_DIR / "detection.csv", index=False)
    pd.DataFrame(per_ind).to_csv(FINAL_RESULTS_DIR / "per_indicator.csv", index=False)
    pd.DataFrame(fusion_rows).to_csv(FINAL_RESULTS_DIR / "fusion_comparison.csv", index=False)
    pd.DataFrame(ablation).to_csv(FINAL_RESULTS_DIR / "ablation.csv", index=False)
    write_json("detection.json", {
        "meta": meta({"split": "eval", "n_attack_subset": args.n,
                      "deployed": {"indicators": dep, "rule": rule, "t_medium": t_med, "t_high": t_high},
                      "notes": ["TPR counts successful adversarial examples only (clean-correct and flipped).",
                                "For controls, 'flag rate' is a non-adversarial alarm rate (lower is better).",
                                "DeepFool was never used for any design choice (unseen family).",
                                "Corruptions re-implemented with CIFAR-10-C parameters; not the official files."]}),
        "clean": clean_summary, "conditions": rows,
    })
    print("clean", clean_summary)


if __name__ == "__main__":
    main()
