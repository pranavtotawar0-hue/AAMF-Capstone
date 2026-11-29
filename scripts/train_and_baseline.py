#!/usr/bin/env python3
"""LEGACY (mid-semester) - DO NOT RUN. See docs/AUDIT.md F10/F11.

This script is kept unchanged for the record. It would overwrite the shipped
checkpoint/baseline or relies on paths that no longer exist. Use
scripts/build_reference.py, scripts/train_fallback.py and the experiments/ suite.
"""
import sys as _sys
if __name__ == "__main__" and "--i-know" not in _sys.argv:
    raise SystemExit("legacy script disabled; see docs/AUDIT.md")
"""Train a compact CIFAR-10 CNN and write the detector baseline."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from aamf.config import BASELINE_PATH, CIFAR_MEAN, CIFAR_STD, CKPT_PATH, DATA_DIR, MODEL_DIR
from aamf.model import SmallCNN

DEVICE = torch.device("cpu")
EPOCHS = 4
BATCH = 128
LR = 1e-3


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    tf_train = transforms.Compose(
        [
            transforms.RandomHorizontalFlip(),
            transforms.RandomCrop(32, padding=4),
            transforms.ToTensor(),
            transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
        ]
    )
    tf_test = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
        ]
    )
    train_set = datasets.CIFAR10(root=str(DATA_DIR / "cifar10"), train=True, download=True, transform=tf_train)
    test_set = datasets.CIFAR10(root=str(DATA_DIR / "cifar10"), train=False, download=True, transform=tf_test)
    # slightly smaller loaders keep CPU RAM predictable
    train_loader = DataLoader(train_set, batch_size=BATCH, shuffle=True, num_workers=2)
    test_loader = DataLoader(test_set, batch_size=256, shuffle=False, num_workers=2)

    model = SmallCNN().to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    best = 0.0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total, correct, loss_sum, n = 0.0, 0, 0.0, 0
        for i, (x, y) in enumerate(train_loader, 1):
            x, y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad()
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            opt.step()
            loss_sum += loss.item() * x.size(0)
            pred = logits.argmax(1)
            correct += (pred == y).sum().item()
            n += x.size(0)
            if i % 50 == 0:
                print(f"epoch {epoch} step {i}/{len(train_loader)} loss={loss.item():.3f}", flush=True)
        model.eval()
        t_correct, t_n = 0, 0
        with torch.no_grad():
            for x, y in test_loader:
                x, y = x.to(DEVICE), y.to(DEVICE)
                pred = model(x).argmax(1)
                t_correct += (pred == y).sum().item()
                t_n += x.size(0)
        acc = t_correct / t_n
        print(f"EPOCH {epoch} train_acc={correct/n:.3f} val_acc={acc:.3f}", flush=True)
        if acc >= best:
            best = acc
            torch.save({"state_dict": model.state_dict(), "val_acc": acc, "epoch": epoch}, CKPT_PATH)
            print("saved", CKPT_PATH, "acc", acc, flush=True)

    # baseline from a clean training subset (no augmentation)
    clean = datasets.CIFAR10(
        root=str(DATA_DIR / "cifar10"), train=True, download=False, transform=tf_test
    )
    loader = DataLoader(clean, batch_size=256, shuffle=False, num_workers=2)
    ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    embs = []
    taken = 0
    target_n = 2000
    with torch.no_grad():
        for x, _ in loader:
            z = model.embed(x.to(DEVICE)).cpu().numpy()
            embs.append(z)
            taken += z.shape[0]
            if taken >= target_n:
                break
    E = np.concatenate(embs, axis=0)[:target_n].astype(np.float64)
    mean = E.mean(axis=0)
    X = E - mean
    cov = (X.T @ X) / max(len(E) - 1, 1)
    cov = cov + 1e-3 * np.eye(cov.shape[0])
    cov_inv = np.linalg.pinv(cov)
    maha = np.sqrt(np.clip(np.sum((X @ cov_inv) * X, axis=1), 0, None))
    maha_p95 = float(np.percentile(maha, 95))
    np.savez(
        BASELINE_PATH,
        embeddings=E,
        mean=mean,
        cov_inv=cov_inv,
        maha_p95=maha_p95,
        n=len(E),
    )
    print("baseline", BASELINE_PATH, "n", len(E), "maha_p95", maha_p95, "best_acc", best, flush=True)


if __name__ == "__main__":
    main()
