#!/usr/bin/env python3
"""LEGACY (mid-semester) - DO NOT RUN. See docs/AUDIT.md F10/F11.

This script is kept unchanged for the record. It would overwrite the shipped
checkpoint/baseline or relies on paths that no longer exist. Use
scripts/build_reference.py, scripts/train_fallback.py and the experiments/ suite.
"""
import sys as _sys
if __name__ == "__main__" and "--i-know" not in _sys.argv:
    raise SystemExit("legacy script disabled; see docs/AUDIT.md")
"""Train AAMF CNN on official CIFAR-10 (HuggingFace parquet)."""
import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from aamf.config import (
    BASELINE_PATH,
    CIFAR_CLASSES,
    CIFAR_MEAN,
    CIFAR_STD,
    CKPT_PATH,
    DATA_DIR,
    MODEL_DIR,
    SAMPLE_DIR,
)
from aamf.model import SmallCNN

HF_SNAP = Path.home() / (
    ".cache/huggingface/hub/datasets--uoft-cs--cifar10/"
    "snapshots/0b2714987fa478483af9968de7c934580d0bb9a2/plain_text"
)
DEVICE = torch.device("cpu")
EPOCHS = 6
BATCH = 128


class ParquetCIFAR(Dataset):
    def __init__(self, parquet_path, transform, limit=None):
        df = pd.read_parquet(parquet_path)
        if limit:
            df = df.iloc[:limit]
        self.raw = df["img"].tolist()
        self.y = df["label"].astype(int).tolist()
        self.transform = transform

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        img = Image.open(io.BytesIO(self.raw[i]["bytes"])).convert("RGB")
        return self.transform(img), int(self.y[i])


def save_real_samples(test_parquet):
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    for old in SAMPLE_DIR.glob("*.png"):
        old.unlink()
    df = pd.read_parquet(test_parquet)
    seen = {i: 0 for i in range(10)}
    for _, row in df.iterrows():
        y = int(row["label"])
        if seen[y] >= 2:
            if all(v >= 2 for v in seen.values()):
                break
            continue
        seen[y] += 1
        img = Image.open(io.BytesIO(row["img"]["bytes"])).convert("RGB")
        img.save(SAMPLE_DIR / f"{CIFAR_CLASSES[y]}_{seen[y]}.png")
    print("samples", sorted(p.name for p in SAMPLE_DIR.glob("*.png")), flush=True)


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    train_pq = HF_SNAP / "train-00000-of-00001.parquet"
    test_pq = HF_SNAP / "test-00000-of-00001.parquet"
    tf_train = transforms.Compose(
        [
            transforms.RandomHorizontalFlip(),
            transforms.RandomCrop(32, padding=4),
            transforms.ToTensor(),
            transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
        ]
    )
    tf_test = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize(CIFAR_MEAN, CIFAR_STD)]
    )
    train_set = ParquetCIFAR(train_pq, tf_train)
    test_set = ParquetCIFAR(test_pq, tf_test)
    train_loader = DataLoader(train_set, batch_size=BATCH, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_set, batch_size=256, shuffle=False, num_workers=0)
    print(f"official CIFAR-10 train={len(train_set)} test={len(test_set)}", flush=True)
    save_real_samples(test_pq)

    model = SmallCNN().to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    best = 0.0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        n, correct, loss_sum = 0, 0, 0.0
        for i, (x, y) in enumerate(train_loader, 1):
            x, y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad()
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            opt.step()
            loss_sum += loss.item() * x.size(0)
            correct += (logits.argmax(1) == y).sum().item()
            n += x.size(0)
            if i % 80 == 0:
                print(f"epoch {epoch} step {i}/{len(train_loader)} loss={loss.item():.3f}", flush=True)
        sched.step()
        model.eval()
        t_n, t_c = 0, 0
        with torch.no_grad():
            for x, y in test_loader:
                x, y = x.to(DEVICE), y.to(DEVICE)
                t_c += (model(x).argmax(1) == y).sum().item()
                t_n += x.size(0)
        acc = t_c / max(t_n, 1)
        print(f"EPOCH {epoch}/{EPOCHS} train_acc={correct/max(n,1):.3f} val_acc={acc:.3f}", flush=True)
        if acc >= best:
            best = acc
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "val_acc": acc,
                    "epoch": epoch,
                    "is_cifar": True,
                    "source": "official-cifar10-hf",
                },
                CKPT_PATH,
            )
            print("saved", CKPT_PATH, "acc", acc, flush=True)

    ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    # baseline from a clean (non-aug) train slice
    clean = ParquetCIFAR(train_pq, tf_test, limit=4000)
    loader = DataLoader(clean, batch_size=256, shuffle=False, num_workers=0)
    embs = []
    with torch.no_grad():
        for x, _ in loader:
            z = model.embed(x.to(DEVICE)).cpu().numpy()
            embs.append(z)
            if sum(e.shape[0] for e in embs) >= 2500:
                break
    E = np.concatenate(embs, 0)[:2500].astype(np.float64)
    mean = E.mean(0)
    X = E - mean
    cov = (X.T @ X) / max(len(E) - 1, 1) + 1e-3 * np.eye(E.shape[1])
    cov_inv = np.linalg.pinv(cov)
    maha = np.sqrt(np.clip(np.sum((X @ cov_inv) * X, 1), 0, None))
    np.savez(
        BASELINE_PATH,
        embeddings=E,
        mean=mean,
        cov_inv=cov_inv,
        maha_p95=float(np.percentile(maha, 95)),
        n=len(E),
    )
    print("baseline n", len(E), "maha_p95", float(np.percentile(maha, 95)), "best_acc", best, flush=True)


if __name__ == "__main__":
    main()
