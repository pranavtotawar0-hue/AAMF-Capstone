"""CIFAR-10 loading and the fixed, documented data splits used everywhere.

Split protocol (seed = ``config.SEED``):

* ``reference`` – 10,000 images from the CIFAR-10 *training* set (no
  augmentation).  Used only to fit the class-conditional Gaussian, kNN bank and
  drift reference profile (what the model "normally" sees).
* ``calib``     – 5,000 images from the *test* set, used clean-only.  Split
  again into stratified halves ``calib_a`` (per-indicator normalisation and
  the drift reference) and ``calib_b`` (fused-score thresholds and the drift
  null distribution).  No attack code ever touches this split.
* ``dev``       – 1,000 further test images (100 per class).  The only data on
  which design choices (indicator set, fusion rule) are made, using FGSM and
  PGD only.
* ``eval``      – the remaining 4,000 test images.  Every reported number
  (clean FPR, attack TPR/AUROC, drift delay, mixed and adaptive results) is
  measured here, so nothing is evaluated on data used to choose it.
* ``train``     – all 50,000 training images, used only to train the fallback.

The test split is partitioned by a seeded permutation and is stratified by
class (500 per class in each half).  The function ``split_manifest`` returns a
hash of the indices so result files can record exactly which images were used.
"""
from __future__ import annotations

import hashlib
from functools import lru_cache
from typing import Dict, Tuple

import numpy as np
import torch

from aamf.config import CIFAR_DIR, CIFAR_MEAN, CIFAR_STD, SEED

_MEAN = torch.tensor(CIFAR_MEAN).view(1, 3, 1, 1)
_STD = torch.tensor(CIFAR_STD).view(1, 3, 1, 1)


class DatasetMissing(FileNotFoundError):
    pass


def _read_batch(path) -> Tuple[np.ndarray, np.ndarray]:
    raw = np.fromfile(path, dtype=np.uint8)
    if raw.size % 3073:
        raise ValueError(f"{path} is not a CIFAR-10 binary batch")
    raw = raw.reshape(-1, 3073)
    return raw[:, 1:].reshape(-1, 3, 32, 32).copy(), raw[:, 0].astype(np.int64)


@lru_cache(maxsize=2)
def load_cifar10(train: bool) -> Tuple[np.ndarray, np.ndarray]:
    """Return uint8 images (N,3,32,32) and int64 labels."""
    names = [f"data_batch_{i}.bin" for i in range(1, 6)] if train else ["test_batch.bin"]
    paths = [CIFAR_DIR / n for n in names]
    missing = [p for p in paths if not p.exists()]
    if missing:
        raise DatasetMissing(
            f"CIFAR-10 binaries not found ({missing[0]}). Run: python scripts/fetch_cifar10.py"
        )
    xs, ys = zip(*(_read_batch(p) for p in paths))
    return np.concatenate(xs), np.concatenate(ys)


def to_model_input(x_uint8: np.ndarray | torch.Tensor) -> torch.Tensor:
    """uint8 NCHW -> normalised float tensor (the same transform as serving)."""
    x = torch.as_tensor(x_uint8).float() / 255.0
    return (x - _MEAN) / _STD


def pixels(x_uint8: np.ndarray) -> torch.Tensor:
    """uint8 NCHW -> float pixels in [0, 1] (attack space)."""
    return torch.as_tensor(x_uint8).float() / 255.0


def normalize(pix: torch.Tensor) -> torch.Tensor:
    return (pix - _MEAN.to(pix.device)) / _STD.to(pix.device)


def _stratified_halves(y: np.ndarray, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    a, b = [], []
    for c in range(10):
        idx = np.where(y == c)[0]
        idx = rng.permutation(idx)
        half = len(idx) // 2
        a.append(idx[:half])
        b.append(idx[half:])
    return np.sort(np.concatenate(a)), np.sort(np.concatenate(b))


@lru_cache(maxsize=1)
def splits(seed: int = SEED) -> Dict[str, np.ndarray]:
    _, y_train = load_cifar10(True)
    _, y_test = load_cifar10(False)
    calib, rest = _stratified_halves(y_test, seed)
    calib_a, calib_b = (calib[h] for h in _stratified_halves(y_test[calib], seed + 2))
    dev, evals = _take_per_class(rest, y_test[rest], 100, seed + 3)
    rng = np.random.default_rng(seed + 1)
    ref = np.sort(rng.permutation(len(y_train))[:10000])
    return {"reference": ref, "calib": calib, "calib_a": calib_a, "calib_b": calib_b,
            "dev": dev, "eval": evals, "train": np.arange(len(y_train))}


def _take_per_class(idx: np.ndarray, y: np.ndarray, k: int, seed: int):
    rng = np.random.default_rng(seed)
    take = np.concatenate([rng.permutation(idx[y == c])[:k] for c in range(10)])
    return np.sort(take), np.sort(np.setdiff1d(idx, take))


def get_split(name: str, seed: int = SEED) -> Tuple[np.ndarray, np.ndarray]:
    """Return (uint8 images, labels) for a named split."""
    idx = splits(seed)[name]
    x, y = load_cifar10(name in ("reference", "train"))
    return x[idx], y[idx]


def split_manifest(seed: int = SEED) -> Dict[str, Dict]:
    out = {}
    for k, idx in splits(seed).items():
        out[k] = {
            "n": int(len(idx)),
            "source": "train" if k in ("reference", "train") else "test",
            "sha1": hashlib.sha1(np.asarray(idx, dtype=np.int64).tobytes()).hexdigest()[:12],
        }
    return out


def assert_disjoint(seed: int = SEED) -> None:
    s = splits(seed)
    for a, b in [("calib", "eval"), ("calib", "dev"), ("dev", "eval"), ("calib_a", "calib_b")]:
        if np.intersect1d(s[a], s[b]).size:
            raise AssertionError(f"{a} and {b} splits overlap")
