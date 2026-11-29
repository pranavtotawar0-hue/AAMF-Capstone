#!/usr/bin/env python3
"""LEGACY (mid-semester) - DO NOT RUN. See docs/AUDIT.md F10/F11.

This script is kept unchanged for the record. It would overwrite the shipped
checkpoint/baseline or relies on paths that no longer exist. Use
scripts/build_reference.py, scripts/train_fallback.py and the experiments/ suite.
"""
import sys as _sys
if __name__ == "__main__" and "--i-know" not in _sys.argv:
    raise SystemExit("legacy script disabled; see docs/AUDIT.md")
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from aamf.config import SAMPLE_DIR
from aamf.db import init_db, set_model_accuracy
from aamf.runtime import analyze_bytes, load_runtime, simulate_drift, simulate_fgsm
import torch


def main():
    init_db()
    load_runtime()
    ckpt = torch.load("/home/user/aamf/models/cifar10_cnn.pt", map_location="cpu", weights_only=False)
    set_model_accuracy(float(ckpt.get("val_acc", 0)))
    files = sorted(SAMPLE_DIR.glob("*.png"))
    if not files:
        raise SystemExit("no samples")
    print("seeding", len(files), "sample files", flush=True)
    # clean traffic
    for i, p in enumerate(files * 3):
        analyze_bytes(p.read_bytes(), image_name=p.name)
        if i % 5 == 0:
            print("clean", i, flush=True)
    # drift burst
    for p in files:
        simulate_drift(p.read_bytes(), image_name=p.name, strength=0.95)
    print("drift done", flush=True)
    # adversarial burst
    for p in files:
        simulate_fgsm(p.read_bytes(), image_name=p.name, eps=16 / 255)
    print("fgsm done", flush=True)
    print("seed complete", flush=True)


if __name__ == "__main__":
    main()
