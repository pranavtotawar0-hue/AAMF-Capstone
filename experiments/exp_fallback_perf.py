#!/usr/bin/env python3
"""E8 latency profile + E9 primary vs fallback (EVAL split).

E8: per-image latency at batch size 1 on CPU for
    bare primary inference | pipeline (deployed) | pipeline without squeeze |
    each indicator alone | + instability always | + instability selective (max rule)
    Medians over ``--reps`` images after warm-up.  Run with nothing else on the CPU.
E9: fallback vs primary accuracy on clean eval data, on attacks crafted against
    the PRIMARY (transfer), on corruptions; parameter count and latency.
"""
import argparse
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from common import FINAL_RESULTS_DIR, load_artifacts, meta, primary, seed_all, split_pixels, write_json  # noqa: E402
from aamf import attacks  # noqa: E402
from aamf.config import FALLBACK_CKPT_PATH, load_config  # noqa: E402
from aamf.control import ModelControl  # noqa: E402
from aamf.detectors import compute_indicators  # noqa: E402
from aamf.model import load_checkpoint  # noqa: E402
from aamf.pipeline import Artifacts, MonitoringPipeline  # noqa: E402


def med_ms(fn, xs, warm=20):
    for x in xs[:warm]:
        fn(x)
    t = []
    for x in xs:
        t0 = time.perf_counter()
        fn(x)
        t.append((time.perf_counter() - t0) * 1000)
    return {"median_ms": round(statistics.median(t), 3), "p95_ms": round(float(np.percentile(t, 95)), 3)}


def profile(reps):
    m = primary()
    ref, _, _ = load_artifacts()
    pix, _ = split_pixels("eval")
    xs = [pix[i:i + 1] for i in range(reps)]
    out = {}
    with torch.no_grad():
        out["bare_inference"] = med_ms(lambda x: m(attacks.normalize(x)), xs)
        out["bare_inference_plus_embedding"] = med_ms(lambda x: m.forward_features(attacks.normalize(x)), xs)
    for ind in ["msp", "entropy", "margin", "energy", "maha", "maha_global", "knn", "squeeze", "instability"]:
        def f(x, ind=ind):
            lg, e = m.forward_features(attacks.normalize(x))
            compute_indicators(m, x, ref, [ind], logits=lg, emb=e)
        out[f"forward+{ind}"] = med_ms(f, xs)
    ctl, art = ModelControl(), Artifacts.load()
    variants = {
        "pipeline_deployed(squeeze+maha,fisher)": {},
        "pipeline_without_squeeze(maha)": {"indicators": ["maha"]},
        "pipeline_+instability_always(fisher)": {"indicators": ["squeeze", "maha", "instability"]},
        "pipeline_max(maha,knn,squeeze)_selective": {"indicators": ["maha", "knn", "squeeze"], "fusion_rule": "max",
                                                     "selective_instability": True},
        "pipeline_max(maha,knn,squeeze)_always": {"indicators": ["maha", "knn", "squeeze"], "fusion_rule": "max",
                                                  "selective_instability": False},
    }
    for name, kw in variants.items():
        p = MonitoringPipeline(load_config(**kw), control=ctl, artifacts=art)
        out[name] = med_ms(lambda x: p.process(x, "p", persist=False), xs)
    base = out["bare_inference"]["median_ms"]
    for k, v in out.items():
        v["x_bare"] = round(v["median_ms"] / base, 2)
    return out


@torch.no_grad()
def acc(model, x, y, bs=500):
    return float(np.mean(np.concatenate([model(attacks.normalize(x[i:i + bs])).argmax(1).numpy()
                                         for i in range(0, len(x), bs)]) == y))


def fallback_eval():
    m = primary()
    fb, ck = load_checkpoint(FALLBACK_CKPT_PATH)
    pix, y = split_pixels("eval")
    rows = [{"condition": "clean (4000)", "primary": acc(m, pix, y), "fallback": acc(fb, pix, y)}]
    sub = np.sort(np.random.default_rng(9).choice(len(y), 1000, replace=False))
    xp, yp = pix[sub], y[sub]
    yt = torch.from_numpy(yp)
    for name, fn in [("FGSM@8", lambda: attacks.fgsm(m, xp, yt, 8 / 255)),
                     ("PGD-10@4", lambda: attacks.pgd(m, xp, yt, 4 / 255, generator=torch.Generator().manual_seed(0))),
                     ("PGD-10@8", lambda: attacks.pgd(m, xp, yt, 8 / 255, generator=torch.Generator().manual_seed(0))),
                     ("PGD-10@16", lambda: attacks.pgd(m, xp, yt, 16 / 255, generator=torch.Generator().manual_seed(0))),
                     ("DeepFool", lambda: torch.cat([attacks.deepfool(m, xp[i:i + 200]) for i in range(0, 1000, 200)]))]:
        x = fn()
        rows.append({"condition": f"{name} vs primary (transfer)", "primary": acc(m, x, yp), "fallback": acc(fb, x, yp)})
    for c in ["gaussian_noise", "brightness", "contrast", "gaussian_blur", "jpeg"]:
        x = attacks.corrupt(xp, c, 3)
        rows.append({"condition": f"{c}@3", "primary": acc(m, x, yp), "fallback": acc(fb, x, yp)})
    info = {"fallback_arch": ck.get("arch"), "fallback_params": sum(p.numel() for p in fb.parameters()),
            "primary_params": sum(p.numel() for p in m.parameters()), "fallback_epochs": ck.get("epoch"),
            "fallback_selected_on": ck.get("val_split"), "fallback_train_log": ck.get("train_log")}
    xs = [pix[i:i + 1] for i in range(200)]
    with torch.no_grad():
        info["fallback_latency"] = med_ms(lambda x: fb(attacks.normalize(x)), xs)
    return rows, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=300)
    ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    seed_all()
    perf = profile(a.reps)
    for k, v in perf.items():
        print(f"{k:45s} {v}")
    rows, info = fallback_eval()
    for r in rows:
        print(r)
    pd.DataFrame([{"config": k, **v} for k, v in perf.items()]).to_csv(FINAL_RESULTS_DIR / "latency.csv", index=False)
    pd.DataFrame(rows).to_csv(FINAL_RESULTS_DIR / "fallback.csv", index=False)
    write_json("latency.json", {"meta": meta({"batch_size": 1, "reps": a.reps, "threads": a.threads}), "latency": perf})
    write_json("fallback.json", {"meta": meta(), "info": info, "accuracy": rows,
                                 "note": "Attacks are crafted against the primary; fallback numbers are transfer accuracy. "
                                         "The fallback is not adversarially trained and no robustness is claimed."})


if __name__ == "__main__":
    main()
