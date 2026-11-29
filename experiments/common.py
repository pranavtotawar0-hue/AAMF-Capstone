"""Shared helpers for the experiment suite (seeded, cached, CPU-friendly)."""
from __future__ import annotations

import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from aamf.config import (  # noqa: E402
    CKPT_PATH, FINAL_RESULTS_DIR, INDICATORS_ALL, MODEL_DIR, MODEL_VERSION, SEED,
)
from aamf.data import get_split, normalize, pixels, split_manifest  # noqa: E402
from aamf.detectors import Calibrator, ReferenceProfile, batched_indicators  # noqa: E402
from aamf.drift import DriftReference, features_from  # noqa: E402
from aamf.model import load_checkpoint, state_checksum  # noqa: E402

REF_PATH = MODEL_DIR / "reference_profile.npz"
CAL_PATH = MODEL_DIR / "calibration.npz"
DRIFT_REF_PATH = MODEL_DIR / "drift_reference.npz"
CACHE = FINAL_RESULTS_DIR / "cache"
WINDOW_SIZES = [16, 32, 64, 128, 256, 512]

torch.set_num_threads(max(1, torch.get_num_threads()))


def seed_all(seed: int = SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


_MODEL = None


def primary():
    global _MODEL
    if _MODEL is None:
        _MODEL, _ = load_checkpoint(CKPT_PATH, expected_arch="resnet20")
        for p in _MODEL.parameters():
            p.requires_grad_(False)
    return _MODEL


@torch.no_grad()
def forward_np(model, pix: torch.Tensor, bs: int = 500):
    logits, embs = [], []
    for i in range(0, len(pix), bs):
        lg, e = model.forward_features(normalize(pix[i:i + bs]))
        logits.append(lg.numpy())
        embs.append(e.numpy())
    return np.concatenate(logits), np.concatenate(embs)


def split_pixels(name: str):
    x, y = get_split(name)
    return pixels(x), y


def load_artifacts():
    return ReferenceProfile.load(REF_PATH), Calibrator.load(CAL_PATH), DriftReference.load(DRIFT_REF_PATH)


def indicators(model, pix, ref, which: Sequence[str] = tuple(INDICATORS_ALL)) -> Dict[str, np.ndarray]:
    return batched_indicators(model, pix, ref, which)


def meta(extra: Dict | None = None) -> Dict:
    m = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "seed": SEED,
        "model_version": MODEL_VERSION,
        "model_checksum": state_checksum(primary()),
        "splits": split_manifest(),
        "torch": torch.__version__,
        "python": platform.python_version(),
        "cpu_threads": torch.get_num_threads(),
        "host": platform.platform(),
    }
    if extra:
        m.update(extra)
    return m


def write_json(name: str, obj) -> Path:
    FINAL_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    p = FINAL_RESULTS_DIR / name
    p.write_text(json.dumps(obj, indent=2, default=_np_default))
    return p


def _np_default(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


class Timer:
    def __enter__(self):
        self.t = time.perf_counter()
        return self

    def __exit__(self, *a):
        self.s = time.perf_counter() - self.t


def drift_features(model, pix):
    logits, emb = forward_np(model, pix)
    return features_from(logits, emb), logits.argmax(1)
