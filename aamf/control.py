"""IModelControl: the only path by which monitoring can affect serving.

Holds the primary model and the fallback.  The response engine may ask for a
fallback prediction or a reload; it can never modify weights (NFR-S1) — the
primary's parameter checksum is taken at load and can be re-verified.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, Optional

import torch

from aamf.config import CIFAR_CLASSES, CKPT_PATH, FALLBACK_CKPT_PATH
from aamf.data import normalize
from aamf.model import ModelLoadError, load_checkpoint, state_checksum

log = logging.getLogger("aamf.control")


class ModelControl:
    def __init__(self, primary_path: Path = CKPT_PATH, fallback_path: Path = FALLBACK_CKPT_PATH,
                 fallback_enabled: bool = True):
        self.primary_path, self.fallback_path = Path(primary_path), Path(fallback_path)
        self.fallback_enabled = fallback_enabled
        self.reload()

    def reload(self) -> None:
        self.primary, self.primary_meta = load_checkpoint(self.primary_path, expected_arch="resnet20")
        for p in self.primary.parameters():
            p.requires_grad_(False)
        self.primary_checksum = state_checksum(self.primary)
        self.fallback = None
        self.fallback_meta: Dict = {}
        self.fallback_error: Optional[str] = None
        if self.fallback_enabled:
            try:
                self.fallback, self.fallback_meta = load_checkpoint(self.fallback_path)
                for p in self.fallback.parameters():
                    p.requires_grad_(False)
            except ModelLoadError as e:  # serve without fallback: HIGH -> abstain
                self.fallback_error = str(e)
                log.warning("fallback unavailable: %s", e)

    def verify_primary_unchanged(self) -> bool:
        return state_checksum(self.primary) == self.primary_checksum

    @torch.no_grad()
    def fallback_predict(self, pix: torch.Tensor) -> Optional[Dict]:
        """Substitute prediction for a withheld input, or None (abstain)."""
        if self.fallback is None:
            return None
        probs = self.fallback(normalize(pix)).softmax(1)[0]
        c = int(probs.argmax())
        return {"class_id": c, "class_name": CIFAR_CLASSES[c], "confidence": float(probs[c]),
                "model": self.fallback_meta.get("arch", "smallcnn")}

    def info(self) -> Dict:
        return {
            "primary": {"path": str(self.primary_path.name), "arch": self.primary_meta.get("arch"),
                        "source": self.primary_meta.get("source"), "val_acc": self.primary_meta.get("val_acc"),
                        "checksum": self.primary_checksum},
            "fallback": ({"path": str(self.fallback_path.name), "arch": self.fallback_meta.get("arch"),
                          "val_acc": self.fallback_meta.get("val_acc"), "val_split": self.fallback_meta.get("val_split")}
                         if self.fallback is not None else {"available": False, "error": self.fallback_error}),
        }
