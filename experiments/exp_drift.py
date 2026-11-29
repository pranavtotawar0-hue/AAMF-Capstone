#!/usr/bin/env python3
"""E5: drift detection vs window size, regime and strength (EVAL split).

Regimes
  sudden      clean stream, then from onset every sample is shifted
  gradual     shifted-sample probability ramps 0 -> 1 over ``ramp`` samples
  class_prior no pixel change; from onset 60% of samples come from 2 classes
Shifts (sudden/gradual): colour (mid-sem apply_drift) at 0.3/0.55/0.9, and
brightness / contrast / gaussian_blur / gaussian_noise at severity 1/3/5.

Metrics per (regime, shift, window): window-level false-alarm rate before onset,
detection rate after onset, detection delay in samples (onset -> first window
that completes the ``consecutive`` rule), and the same for the mid-sem
``mean_psi`` statistic at its 0.10 warn band for comparison.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import FINAL_RESULTS_DIR, WINDOW_SIZES, drift_features, load_artifacts, meta, primary, seed_all, split_pixels, write_json  # noqa: E402
from aamf.attacks import corrupt  # noqa: E402
from aamf.drift import evaluate_window  # noqa: E402
from aamf.legacy import mean_psi  # noqa: E402
from aamf.preprocess import colour_shift  # noqa: E402

N_PRE, N_POST, RAMP, CONSEC, ALPHA, REPS = 2048, 2048, 1024, 2, 0.01, 3


def make_shifted(pix):
    out = {}
    for s in [0.3, 0.55, 0.9]:
        out[f"colour@{s}"] = colour_shift(pix, s)
    for c in ["brightness", "contrast", "gaussian_blur", "gaussian_noise"]:
        for sev in [1, 3, 5]:
            out[f"{c}@{sev}"] = corrupt(pix, c, sev)
    return out


def run_stream(dref, feats, preds, is_shift_after, w, ref_emb, onset):
    """Tumbling windows over a pre-built stream; returns per-window flags + legacy psi."""
    flags, legacy, starts = [], [], []
    for start in range(0, len(feats) - w + 1, w):
        sl = slice(start, start + w)
        r = evaluate_window(dref, feats[sl], preds[sl], ALPHA)
        flags.append(r.flagged)
        legacy.append(mean_psi(ref_emb, feats[sl, :64]) >= 0.10)
        starts.append(start)
    flags, legacy, starts = np.array(flags), np.array(legacy), np.array(starts)
    pre = starts + w <= onset
    post = starts >= onset

    def delay(f):
        run = 0
        for i, fl in enumerate(f):
            run = run + 1 if fl else 0
            if run >= CONSEC and starts[i] + w > onset:
                return int(starts[i] + w - onset)
        return None

    return {
        "false_alarm_rate": float(flags[pre].mean()) if pre.any() else None,
        "detection_rate": float(flags[post].mean()) if post.any() else None,
        "delay": delay(flags),
        "false_sustained": bool(any(flags[pre][i] and flags[pre][i + 1] for i in range(pre.sum() - 1))),
        "legacy_false_alarm_rate": float(legacy[pre].mean()) if pre.any() else None,
        "legacy_detection_rate": float(legacy[post].mean()) if post.any() else None,
    }


def aggregate(df: pd.DataFrame) -> pd.DataFrame:
    """Per (regime, shift, window): means over reps; delay averaged over reps that detected."""
    agg = (df.groupby(["regime", "shift", "window"])
             .agg(false_alarm_rate=("false_alarm_rate", "mean"), detection_rate=("detection_rate", "mean"),
                  delay_mean=("delay", "mean"),              # pandas skips NaN (= not detected)
                  detected_reps=("delay", lambda d: int(d.notna().sum())),
                  reps=("delay", "size"),
                  legacy_false_alarm_rate=("legacy_false_alarm_rate", "mean"),
                  legacy_detection_rate=("legacy_detection_rate", "mean"))
             .reset_index())
    agg.to_csv(FINAL_RESULTS_DIR / "drift.csv", index=False)
    return agg


def main():
    seed_all()
    m = primary()
    _, _, dref = load_artifacts()
    pix, y = split_pixels("eval")
    f_clean, p_clean = drift_features(m, pix)
    shifted = {k: drift_features(m, v) for k, v in make_shifted(pix).items()}
    ref_emb = dref.features[:, :64]
    rows = []
    for rep in range(REPS):
        rng = np.random.default_rng(100 + rep)
        pre_idx = rng.choice(len(y), N_PRE, replace=True)
        post_idx = rng.choice(len(y), N_POST, replace=True)
        onset = N_PRE
        for w in WINDOW_SIZES:
            # clean-only control stream
            f = np.r_[f_clean[pre_idx], f_clean[post_idx]]
            p = np.r_[p_clean[pre_idx], p_clean[post_idx]]
            rows.append({"rep": rep, "regime": "none (clean)", "shift": "-", "window": w,
                         **run_stream(dref, f, p, None, w, ref_emb, onset)})
            for name, (fs, ps) in shifted.items():
                for regime in ["sudden", "gradual"]:
                    if regime == "sudden":
                        mask = np.ones(N_POST, bool)
                    else:
                        prob = np.clip(np.arange(N_POST) / RAMP, 0, 1)
                        mask = rng.random(N_POST) < prob
                    fpost = np.where(mask[:, None], fs[post_idx], f_clean[post_idx])
                    ppost = np.where(mask, ps[post_idx], p_clean[post_idx])
                    rows.append({"rep": rep, "regime": regime, "shift": name, "window": w,
                                 **run_stream(dref, np.r_[f_clean[pre_idx], fpost], np.r_[p_clean[pre_idx], ppost],
                                              mask, w, ref_emb, onset)})
            for frac in [0.4, 0.6, 0.8]:
                pool = np.nonzero(np.isin(y, [3, 5]))[0]  # cat, dog
                k = int(frac * N_POST)
                pidx = np.r_[rng.choice(pool, k), rng.choice(len(y), N_POST - k)]
                rng.shuffle(pidx)
                rows.append({"rep": rep, "regime": "class_prior", "shift": f"cat+dog {int(frac*100)}%", "window": w,
                             **run_stream(dref, np.r_[f_clean[pre_idx], f_clean[pidx]],
                                          np.r_[p_clean[pre_idx], p_clean[pidx]], None, w, ref_emb, onset)})
        print("rep", rep, "done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(FINAL_RESULTS_DIR / "drift_raw.csv", index=False)
    agg = aggregate(df)
    clean = agg[agg.regime == "none (clean)"]
    write_json("drift.json", {
        "meta": meta({"split": "eval", "n_pre": N_PRE, "n_post": N_POST, "ramp": RAMP, "consecutive": CONSEC,
                      "alpha": ALPHA, "reps": REPS,
                      "notes": ["delay = samples from onset to the window completing the consecutive rule",
                                "legacy = mid-sem mean_psi >= 0.10 on the same windows"]}),
        "clean_false_alarm_by_window": dict(zip(clean.window, clean.false_alarm_rate)),
        "summary": agg.to_dict(orient="records"),
    })
    print(agg[agg.window.isin([32, 128, 512])].to_string(max_rows=200))


if __name__ == "__main__":
    if "--reaggregate" in sys.argv:  # rebuild drift.csv/json from drift_raw.csv without re-running
        _df = pd.read_csv(FINAL_RESULTS_DIR / "drift_raw.csv")
        _agg = aggregate(_df)
        _c = _agg[_agg.regime == "none (clean)"]
        write_json("drift.json", {"meta": meta({"split": "eval", "n_pre": N_PRE, "n_post": N_POST, "ramp": RAMP,
                                                "consecutive": CONSEC, "alpha": ALPHA, "reps": REPS,
                                                "reaggregated_from": "drift_raw.csv"}),
                                  "clean_false_alarm_by_window": dict(zip(_c.window, _c.false_alarm_rate)),
                                  "summary": _agg.to_dict(orient="records")})
        print(_agg.to_string(max_rows=30))
    else:
        main()
