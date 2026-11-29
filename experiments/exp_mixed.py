#!/usr/bin/env python3
"""E6: mixed drift + adversarial scenarios through the LIVE pipeline (EVAL split).

Questions
 Q1  Does drift decalibrate the per-sample detector?  -> clean-but-drifted flag rate
     and PGD/FGSM TPR measured *on drifted images* (thresholds unchanged).
 Q2  Do attacks interfere with drift detection?  -> detection delay with 0/10/20%
     attacks mixed into a drifting stream, with suspicious inputs excluded from
     the drift window (deployed) vs included (ablation).
 Q3  Does the system tell the causes apart?  -> per scenario: drift state, which
     system events fire (RETRAIN_REQUESTED vs RETRAIN_BLOCKED), share of
     attacked inputs withheld.

Scenarios (each 1536 samples, onset at 512, window 128, consecutive 2):
 clean | attack-only (10% PGD) | drift-only | drift + 10% PGD | drift + 20% PGD
 | drift + 10% FGSM.  Drift = colour shift 0.7 (mid-sem apply_drift) and
 brightness severity 3.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from common import FINAL_RESULTS_DIR, indicators, load_artifacts, meta, primary, seed_all, split_pixels, write_json  # noqa: E402
from aamf import attacks  # noqa: E402
from aamf.config import load_config  # noqa: E402
from aamf.control import ModelControl  # noqa: E402
from aamf.pipeline import Artifacts, MonitoringPipeline  # noqa: E402
from aamf.preprocess import colour_shift  # noqa: E402

N, ONSET, W = 1536, 512, 128


def drift_fn(name):
    if name == "colour@0.7":
        return lambda p: colour_shift(p, 0.7)
    if name == "brightness@3":
        return lambda p: attacks.corrupt(p, "brightness", 3)
    raise ValueError(name)


def q1(m, ref, cal, cfg, pix, y):
    """Detector calibration under drift (no pipeline state involved)."""
    rows = []
    med = cal.threshold(cfg.indicators, cfg.fusion_rule, cfg.target_fpr)
    for dname in ["none", "colour@0.3", "colour@0.7", "brightness@1", "brightness@3", "brightness@5",
                  "contrast@3", "gaussian_blur@3", "gaussian_noise@3"]:
        if dname == "none":
            base = pix
        elif dname.startswith("colour"):
            base = colour_shift(pix, float(dname.split("@")[1]))
        else:
            c, s = dname.split("@")
            base = attacks.corrupt(pix, c, int(s))
        s_clean = indicators(m, base, ref, cfg.indicators)
        fpr = float((cal.fuse(s_clean, cfg.indicators, cfg.fusion_rule) >= med).mean())
        rec = {"drift": dname, "clean_flag_rate": fpr}
        for atk, eps in [("PGD-10", 8), ("FGSM", 8)]:
            yt = torch.from_numpy(y)
            adv = (attacks.pgd(m, base, yt, eps / 255, steps=10, generator=torch.Generator().manual_seed(0))
                   if atk == "PGD-10" else attacks.fgsm(m, base, yt, eps / 255))
            with torch.no_grad():
                pred = m(attacks.normalize(adv)).argmax(1).numpy()
            succ = pred != y
            s = indicators(m, adv, ref, cfg.indicators)
            rec[f"{atk}_tpr"] = float((cal.fuse(s, cfg.indicators, cfg.fusion_rule)[succ] >= med).mean())
        rows.append(rec)
        print("Q1", rec, flush=True)
    return rows


def stream_run(control, art, cfg, pix, y, rng, drift, atk, frac, exclude=True):
    p = MonitoringPipeline(load_config(exclude_flagged_from_drift=exclude, window_size=W), control=control,
                           artifacts=art)
    idx = rng.choice(len(y), N, replace=False)
    x, yy = pix[idx].clone(), y[idx]
    if drift:
        x[ONSET:] = drift_fn(drift)(x[ONSET:])
    is_adv = np.zeros(N, bool)
    if atk:
        is_adv[ONSET:] = rng.random(N - ONSET) < frac
        sel = np.nonzero(is_adv)[0]
        name, eps = atk
        t = torch.from_numpy(yy[sel])
        x[sel] = (attacks.pgd(control.primary, x[sel], t, eps / 255, steps=10, generator=torch.Generator().manual_seed(1))
                  if name == "PGD" else attacks.fgsm(control.primary, x[sel], t, eps / 255))
    sev, events, first_sustained = [], [], None
    for i in range(N):
        r = p.process(x[i:i + 1], f"s{i}", persist=False)
        sev.append(r["severity"])
        for e in r["system_events"]:
            events.append((i, e["kind"]))
        if first_sustained is None and r["drift_state"] == "SUSTAINED":
            first_sustained = i
    sev = np.array(sev)
    flag = np.isin(sev, ["MEDIUM", "HIGH"])
    withheld = sev == "HIGH"
    post = np.arange(N) >= ONSET
    return {
        "drift": drift or "-", "attack": f"{atk[0]}@{atk[1]}" if atk else "-", "attack_fraction": frac if atk else 0.0,
        "exclude_flagged_from_drift": exclude,
        "drift_detected": first_sustained is not None,
        "detection_delay": (first_sustained - ONSET) if first_sustained is not None and first_sustained >= ONSET else None,
        "false_sustained_before_onset": first_sustained is not None and first_sustained < ONSET,
        "events": sorted({k for _, k in events}),
        "retrain_requested": any(k == "RETRAIN_REQUESTED" for _, k in events),
        "retrain_blocked": any(k == "RETRAIN_BLOCKED" for _, k in events),
        "adv_withheld_rate": float(withheld[is_adv].mean()) if is_adv.any() else None,
        "adv_flagged_rate": float(flag[is_adv].mean()) if is_adv.any() else None,
        "nonadv_flag_rate_pre": float(flag[~is_adv & ~post].mean()),
        "nonadv_flag_rate_post": float(flag[~is_adv & post].mean()) if (~is_adv & post).any() else None,
        "nonadv_withheld_rate_post": float(withheld[~is_adv & post].mean()) if (~is_adv & post).any() else None,
    }


def main():
    seed_all()
    cfg = load_config()
    m = primary()
    ref, cal, _ = load_artifacts()
    pix, y = split_pixels("eval")
    rng = np.random.default_rng(7)
    sub = np.sort(rng.choice(len(y), 1000, replace=False))
    q1_rows = q1(m, ref, cal, cfg, pix[sub], y[sub])

    control, art = ModelControl(), Artifacts.load()
    scen = [(None, None, 0), (None, ("PGD", 8), 0.1)]
    for d in ["colour@0.7", "brightness@3"]:
        scen += [(d, None, 0), (d, ("PGD", 8), 0.1), (d, ("PGD", 8), 0.2), (d, ("FGSM", 8), 0.1)]
    rows = []
    for d, a, f in scen:
        for excl in ([True, False] if d and a else [True]):
            r = stream_run(control, art, cfg, pix, y, np.random.default_rng(11), d, a, f, excl)
            rows.append(r)
            print("Q2/3", r, flush=True)
    pd.DataFrame(q1_rows).to_csv(FINAL_RESULTS_DIR / "mixed_calibration.csv", index=False)
    pd.DataFrame(rows).to_csv(FINAL_RESULTS_DIR / "mixed_streams.csv", index=False)
    write_json("mixed.json", {"meta": meta({"split": "eval", "stream_len": N, "onset": ONSET, "window": W}),
                              "q1_detector_under_drift": q1_rows, "q2_q3_streams": rows})


if __name__ == "__main__":
    main()
