#!/usr/bin/env python3
"""Train the fallback classifier served when the primary prediction is withheld.

Design choice (documented in docs/DECISIONS.md):
* Architecture differs from the primary (SmallCNN, 4 conv blocks, max-pooling)
  so that an input crafted against ResNet-20 transfers less than it would to a
  copy of the same network.
* Trained with Gaussian-noise augmentation (sigma ~ U[0, 0.1]) in addition to
  crop/flip, which is a cheap way to make it less sensitive to small pixel
  perturbations.  It is NOT adversarially trained and no robustness is claimed;
  results/final/fallback.json reports what it actually achieves.
* Trained only on the CIFAR-10 training set; never on monitored traffic (NFR-S4).

Usage: python scripts/train_fallback.py [--epochs 15] [--threads 1]
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from aamf.config import FALLBACK_CKPT_PATH, SEED  # noqa: E402
from aamf.data import get_split, normalize, pixels  # noqa: E402
from aamf.model import SmallCNN  # noqa: E402


def augment(pix: torch.Tensor, g: torch.Generator) -> torch.Tensor:
    n = len(pix)
    flip = torch.rand(n, generator=g) < 0.5
    pix = torch.where(flip.view(-1, 1, 1, 1), pix.flip(3), pix)
    padded = F.pad(pix, (4, 4, 4, 4), mode="reflect")
    ox, oy = torch.randint(0, 9, (2,), generator=g).tolist()
    pix = padded[:, :, oy:oy + 32, ox:ox + 32]
    sigma = torch.rand(n, 1, 1, 1, generator=g) * 0.10
    return (pix + sigma * torch.randn(pix.shape, generator=g)).clamp(0, 1)


def evaluate(model, x, y, bs=1000):
    model.eval()
    c = 0
    with torch.no_grad():
        for i in range(0, len(x), bs):
            c += (model(normalize(pixels(x[i:i + bs]))).argmax(1).numpy() == y[i:i + bs]).sum()
    return c / len(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--batch", type=int, default=128)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(SEED)
    g = torch.Generator().manual_seed(SEED)

    xtr, ytr = get_split("train")
    xcal, ycal = get_split("calib")  # model selection only on calib (never on eval)
    model = SmallCNN()
    opt = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9, weight_decay=5e-4, nesterov=True)
    steps = args.epochs * (len(xtr) // args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=0.1, total_steps=steps, pct_start=0.2)
    log = []
    best = 0.0
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(len(xtr), generator=g).numpy()
        tl, tc, tn = 0.0, 0, 0
        for i in range(0, len(perm) - args.batch + 1, args.batch):
            b = perm[i:i + args.batch]
            pix = augment(pixels(xtr[b]), g)
            y = torch.from_numpy(ytr[b])
            out = model(normalize(pix))
            loss = F.cross_entropy(out, y, label_smoothing=0.05)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tl += loss.item() * len(b)
            tc += (out.argmax(1) == y).sum().item()
            tn += len(b)
        acc = evaluate(model, xcal, ycal)
        rec = {"epoch": ep, "train_loss": round(tl / tn, 4), "train_acc": round(tc / tn, 4),
               "calib_acc": round(float(acc), 4), "elapsed_s": round(time.time() - t0, 1)}
        log.append(rec)
        print(json.dumps(rec), flush=True)
        if acc >= best:
            best = acc
            torch.save({"arch": "smallcnn", "state_dict": model.state_dict(), "val_acc": float(acc),
                        "val_split": "calib", "epoch": ep, "source": "scripts/train_fallback.py",
                        "train_log": log}, FALLBACK_CKPT_PATH)
    print("best calib acc", best, "saved", FALLBACK_CKPT_PATH)


if __name__ == "__main__":
    main()
