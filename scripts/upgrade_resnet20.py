#!/usr/bin/env python3
"""LEGACY (mid-semester) - DO NOT RUN. See docs/AUDIT.md F10/F11.

This script is kept unchanged for the record. It would overwrite the shipped
checkpoint/baseline or relies on paths that no longer exist. Use
scripts/build_reference.py, scripts/train_fallback.py and the experiments/ suite.
"""
import sys as _sys
if __name__ == "__main__" and "--i-know" not in _sys.argv:
    raise SystemExit("legacy script disabled; see docs/AUDIT.md")
"""Install pretrained ResNet-20, measure official test acc, rebuild baseline."""
import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from aamf.config import BASELINE_PATH, CIFAR_MEAN, CIFAR_STD, CKPT_PATH, MODEL_DIR
from aamf.model import build_model

HF_TEST = Path.home() / (
    ".cache/huggingface/hub/datasets--uoft-cs--cifar10/"
    "snapshots/0b2714987fa478483af9968de7c934580d0bb9a2/plain_text/"
    "test-00000-of-00001.parquet"
)
HF_TRAIN = Path.home() / (
    ".cache/huggingface/hub/datasets--uoft-cs--cifar10/"
    "snapshots/0b2714987fa478483af9968de7c934580d0bb9a2/plain_text/"
    "train-00000-of-00001.parquet"
)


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


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    tf = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize(CIFAR_MEAN, CIFAR_STD)]
    )
    model = build_model("resnet20")
    model.eval()
    test = ParquetCIFAR(HF_TEST, tf)
    loader = DataLoader(test, batch_size=256, shuffle=False, num_workers=0)
    correct = n = 0
    with torch.no_grad():
        for x, y in loader:
            pred = model(x).argmax(1)
            correct += (pred == y).sum().item()
            n += y.size(0)
            if n % 2000 == 0:
                print(f"eval {n}/10000 acc={correct/n:.4f}", flush=True)
    acc = correct / n
    print(f"OFFICIAL TEST ACC {acc:.4f} ({correct}/{n})", flush=True)

    torch.save(
        {
            "arch": "resnet20",
            "state_dict": model.state_dict(),
            "val_acc": acc,
            "is_cifar": True,
            "source": "chenyaofo/pytorch-cifar-models cifar10_resnet20",
        },
        CKPT_PATH,
    )
    print("saved", CKPT_PATH, flush=True)

    train = ParquetCIFAR(HF_TRAIN, tf, limit=4000)
    loader = DataLoader(train, batch_size=256, shuffle=False, num_workers=0)
    embs = []
    with torch.no_grad():
        for x, _ in loader:
            embs.append(model.embed(x).cpu().numpy())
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
    print("baseline n", len(E), "dim", E.shape[1], "maha_p95", float(np.percentile(maha, 95)), flush=True)


if __name__ == "__main__":
    main()
