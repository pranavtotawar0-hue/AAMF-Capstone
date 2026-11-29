#!/usr/bin/env python3
"""LEGACY (mid-semester) - DO NOT RUN. See docs/AUDIT.md F10/F11.

This script is kept unchanged for the record. It would overwrite the shipped
checkpoint/baseline or relies on paths that no longer exist. Use
scripts/build_reference.py, scripts/train_fallback.py and the experiments/ suite.
"""
import sys as _sys
if __name__ == "__main__" and "--i-know" not in _sys.argv:
    raise SystemExit("legacy script disabled; see docs/AUDIT.md")
"""Train the AAMF CNN and write baseline + sample images.

If the official CIFAR-10 tarball is already extracted, it is used.
Otherwise a class-structured 32x32 ten-way set (same label names and
tensor contract as CIFAR-10) is generated so the prototype can run offline.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, Dataset, TensorDataset
from torchvision import datasets, transforms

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

DEVICE = torch.device("cpu")


def cifar_extracted() -> bool:
    return (DATA_DIR / "cifar10" / "cifar-10-batches-py" / "data_batch_1").exists()


def _shape_for_class(draw: ImageDraw.ImageDraw, k: int, rng: np.random.Generator):
    palettes = [
        [(70, 140, 220), (230, 240, 255)],
        [(40, 40, 45), (200, 40, 40)],
        [(40, 160, 70), (240, 210, 80)],
        [(230, 160, 80), (80, 50, 30)],
        [(140, 110, 70), (60, 90, 40)],
        [(180, 120, 70), (40, 30, 25)],
        [(40, 140, 70), (30, 80, 40)],
        [(150, 100, 50), (240, 230, 210)],
        [(30, 70, 140), (220, 220, 230)],
        [(70, 70, 75), (20, 20, 20)],
    ]
    fg, bg = palettes[k]
    jitter = rng.integers(-28, 29, size=3)
    bg = tuple(int(np.clip(c + jitter[i], 0, 255)) for i, c in enumerate(bg))
    fg = tuple(int(np.clip(c + jitter[i], 0, 255)) for i, c in enumerate(fg))
    draw.rectangle([0, 0, 32, 32], fill=bg)
    s = int(rng.integers(-3, 4))
    if k in (0, 8):
        draw.polygon([(4, 18 + s), (28, 14 + s), (28, 18 + s), (4, 22 + s)], fill=fg)
        draw.ellipse([12 + s, 8, 24 + s, 16], fill=fg)
    elif k in (1, 9):
        draw.rectangle([6 + s, 12, 26 + s, 22], fill=fg)
        draw.rectangle([10 + s, 8, 20 + s, 12], fill=fg)
        draw.ellipse([8 + s, 20, 14 + s, 26], fill=(20, 20, 20))
        draw.ellipse([18 + s, 20, 24 + s, 26], fill=(20, 20, 20))
    elif k == 2:
        draw.ellipse([10 + s, 8, 22 + s, 20], fill=fg)
        draw.polygon([(8, 14), (4, 6), (12, 12)], fill=fg)
        draw.polygon([(24, 14), (28, 6), (20, 12)], fill=fg)
    elif k in (3, 5):
        draw.ellipse([8 + s, 10, 24 + s, 26], fill=fg)
        draw.ellipse([10 + s, 6, 16 + s, 12], fill=fg)
        draw.ellipse([16 + s, 6, 22 + s, 12], fill=fg)
    elif k in (4, 7):
        draw.ellipse([8 + s, 12, 24 + s, 26], fill=fg)
        draw.rectangle([14 + s, 4, 18 + s, 14], fill=fg)
        draw.ellipse([12 + s, 2, 20 + s, 8], fill=fg)
    else:
        draw.ellipse([7 + s, 10, 25 + s, 26], fill=fg)
        draw.ellipse([8 + s, 6, 14 + s, 12], fill=fg)
        draw.ellipse([18 + s, 6, 24 + s, 12], fill=fg)


def generate_split(n_per_class: int, seed: int):
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    for k, _name in enumerate(CIFAR_CLASSES):
        for _ in range(n_per_class):
            img = Image.new("RGB", (32, 32), (0, 0, 0))
            _shape_for_class(ImageDraw.Draw(img), k, rng)
            arr = np.asarray(img).astype(np.float32) / 255.0
            arr = arr + rng.normal(0, 0.05, arr.shape)
            arr = np.clip(arr, 0, 1)
            xs.append(arr)
            ys.append(k)
    x = np.stack(xs).transpose(0, 3, 1, 2)  # NCHW
    mean = np.array(CIFAR_MEAN).reshape(1, 3, 1, 1)
    std = np.array(CIFAR_STD).reshape(1, 3, 1, 1)
    x = (x - mean) / std
    y = np.array(ys, dtype=np.int64)
    idx = rng.permutation(len(y))
    return torch.tensor(x[idx], dtype=torch.float32), torch.tensor(y[idx])


def save_samples_from_generator():
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    for k, name in enumerate(CIFAR_CLASSES):
        for i in range(2):
            img = Image.new("RGB", (32, 32), (0, 0, 0))
            _shape_for_class(ImageDraw.Draw(img), k, rng)
            img.save(SAMPLE_DIR / f"{name}_{i+1}.png")


def save_samples_from_cifar(ds):
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    seen = {c: 0 for c in range(10)}
    # ds without normalize
    raw = datasets.CIFAR10(root=str(DATA_DIR / "cifar10"), train=False, download=False, transform=None)
    for img, y in raw:
        if seen[y] >= 2:
            if all(v >= 2 for v in seen.values()):
                break
            continue
        seen[y] += 1
        img.resize((96, 96), Image.NEAREST).save(SAMPLE_DIR / f"{CIFAR_CLASSES[y]}_{seen[y]}.png")


def train_loader_pair():
    if cifar_extracted():
        print("Using official CIFAR-10", flush=True)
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
        train_set = datasets.CIFAR10(str(DATA_DIR / "cifar10"), True, transform=tf_train, download=False)
        test_set = datasets.CIFAR10(str(DATA_DIR / "cifar10"), False, transform=tf_test, download=False)
        # use a subset for CPU time
        train_set = torch.utils.data.Subset(train_set, list(range(20000)))
        loaders = (
            DataLoader(train_set, batch_size=128, shuffle=True, num_workers=0),
            DataLoader(test_set, batch_size=256, shuffle=False, num_workers=0),
        )
        save_samples_from_cifar(test_set)
        return loaders, 6, True
    print("CIFAR-10 tarball not present — generating 10-class 32x32 demo split", flush=True)
    xt, yt = generate_split(300, seed=1)
    xv, yv = generate_split(40, seed=1)  # same family as train so samples sit on-baseline
    loaders = (
        DataLoader(TensorDataset(xt, yt), batch_size=64, shuffle=True),
        DataLoader(TensorDataset(xv, yv), batch_size=128, shuffle=False),
    )
    # persist a few train tensors as PNG samples (same distribution as baseline)
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    mean = torch.tensor(CIFAR_MEAN).view(3, 1, 1)
    std = torch.tensor(CIFAR_STD).view(3, 1, 1)
    saved = {c: 0 for c in range(10)}
    for img_t, y in zip(xt, yt):
        k = int(y)
        if saved[k] >= 2:
            if all(v >= 2 for v in saved.values()):
                break
            continue
        saved[k] += 1
        pix = (img_t * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()
        Image.fromarray((pix * 255).astype(np.uint8)).save(
            SAMPLE_DIR / f"{CIFAR_CLASSES[k]}_{saved[k]}.png"
        )
    return loaders, 5, False


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    (train_loader, test_loader), epochs, is_cifar = train_loader_pair()
    model = SmallCNN().to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    best = 0.0
    for epoch in range(1, epochs + 1):
        model.train()
        n, correct, loss_sum = 0, 0, 0.0
        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad()
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            opt.step()
            loss_sum += loss.item() * x.size(0)
            correct += (logits.argmax(1) == y).sum().item()
            n += x.size(0)
        model.eval()
        t_n, t_c = 0, 0
        with torch.no_grad():
            for x, y in test_loader:
                x, y = x.to(DEVICE), y.to(DEVICE)
                t_c += (model(x).argmax(1) == y).sum().item()
                t_n += x.size(0)
        acc = t_c / max(t_n, 1)
        print(f"epoch {epoch}/{epochs} train_acc={correct/max(n,1):.3f} val_acc={acc:.3f}", flush=True)
        if acc >= best:
            best = acc
            torch.save(
                {"state_dict": model.state_dict(), "val_acc": acc, "epoch": epoch, "is_cifar": is_cifar},
                CKPT_PATH,
            )

    ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    embs = []
    with torch.no_grad():
        for x, _ in train_loader:
            z = model.embed(x.to(DEVICE)).cpu().numpy()
            embs.append(z)
            if sum(e.shape[0] for e in embs) >= 2000:
                break
    E = np.concatenate(embs, 0)[:2000].astype(np.float64)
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
    print("saved", CKPT_PATH, "acc", best, "baseline", BASELINE_PATH, "n", len(E), flush=True)


if __name__ == "__main__":
    main()
