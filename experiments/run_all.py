#!/usr/bin/env python3
"""Reproduce every result in results/final/ from scratch (CPU, ~1.5-2 h on 2 cores).

  python experiments/run_all.py                # everything
  python experiments/run_all.py --skip-train   # reuse models/fallback_smallcnn.pt
  python experiments/run_all.py --only drift   # one stage

Stages run as separate processes so one failure does not hide the others; a
non-zero exit code is reported at the end.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STAGES = [
    ("data", ["scripts/fetch_cifar10.py"]),
    ("fallback", ["scripts/train_fallback.py", "--epochs", "15"]),
    ("reference", ["scripts/build_reference.py"]),
    ("selection", ["experiments/exp_selection.py"]),
    ("detection", ["experiments/exp_detection.py", "--n", "1000"]),
    ("drift", ["experiments/exp_drift.py"]),
    ("mixed", ["experiments/exp_mixed.py"]),
    ("adaptive", ["experiments/exp_adaptive.py"]),
    ("perf", ["experiments/exp_fallback_perf.py"]),
    ("figures", ["experiments/make_figures.py"]),
    ("results_md", ["experiments/write_results_md.py"]),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--only", choices=[s for s, _ in STAGES])
    a = ap.parse_args()
    failed = []
    for name, cmd in STAGES:
        if a.only and name != a.only:
            continue
        if a.skip_train and name == "fallback":
            continue
        t = time.time()
        print(f"== {name}: {' '.join(cmd)}", flush=True)
        rc = subprocess.call([sys.executable, *cmd], cwd=ROOT)
        print(f"== {name} exit {rc} in {time.time() - t:.0f}s", flush=True)
        if rc:
            failed.append(name)
    print("FAILED:" if failed else "all stages OK", failed or "")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
