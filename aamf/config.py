"""Central configuration for AAMF.

Everything that changes behaviour lives here or in ``configs/aamf.json``
(which overrides the defaults below).  The config is validated on load and a
short hash of it is stored with every prediction so a logged decision can be
traced back to the exact settings that produced it (NFR-Q3, NFR-SE1).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
SAMPLE_DIR = DATA_DIR / "samples"
QUARANTINE_DIR = DATA_DIR / "quarantine"
CIFAR_DIR = DATA_DIR / "cifar10" / "cifar-10-batches-bin"
DB_PATH = DATA_DIR / "aamf.db"
CKPT_PATH = MODEL_DIR / "cifar10_cnn.pt"
FALLBACK_CKPT_PATH = MODEL_DIR / "fallback_smallcnn.pt"
BASELINE_PATH = MODEL_DIR / "baseline.npz"          # legacy (mid-sem) global-Gaussian baseline
REFERENCE_PATH = MODEL_DIR / "reference_profile.npz"  # class-conditional + drift reference
CALIBRATION_PATH = MODEL_DIR / "calibration.json"     # per-indicator clean CDFs + fused thresholds
CONFIG_FILE = ROOT / "configs" / "aamf.json"
RESULTS_DIR = ROOT / "results"
FINAL_RESULTS_DIR = RESULTS_DIR / "final"

CIFAR_CLASSES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]
CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)

MODEL_VERSION = "resnet20-chenyaofo-v1"
SEED = 0

# Kept for backwards compatibility with the mid-semester DB schema and UI.
# ``adv_th`` is no longer a hand-set constant: the live threshold comes from
# models/calibration.json and is chosen on clean data at ``target_fpr``.
DEFAULT_THRESHOLDS = {
    "psi_warn": 0.10,
    "psi_crit": 0.25,
    "adv_th": 0.80,
    "min_conf": 0.50,
    "window_size": 128,
    "unacked_escalate_min": 15,
}

FUSION_RULES = ("max", "mean", "fisher")

INDICATORS_ALL = [
    "msp",          # 1 - max softmax probability
    "entropy",      # predictive entropy
    "margin",       # negative top-1/top-2 logit margin
    "energy",       # free energy  -logsumexp(logits)
    "squeeze",      # feature-squeezing disagreement (max L1, bit depth + median)
    "maha",         # class-conditional Mahalanobis distance (Lee et al. 2018)
    "maha_global",  # mid-sem single-Gaussian Mahalanobis (kept for comparison)
    "knn",          # distance to k-th nearest clean training embedding
    "instability",  # embedding-noise predictive instability (MC-dropout surrogate)
]


@dataclass
class MonitorConfig:
    # ---- detection ----
    target_fpr: float = 0.05            # per-sample MEDIUM threshold on clean calibration data
    high_fpr: float = 0.01              # stricter HIGH band (one fifth of target)
    fusion_rule: str = "fisher"         # max | mean | fisher  (chosen on dev split, results/final/selection.json)
    low_fpr: float = 0.20               # LOW ("borderline") band, annotation only
    indicators: List[str] = field(default_factory=lambda: ["squeeze", "maha"])
    instability_passes: int = 8
    instability_sigma: float = 0.25     # noise std relative to per-dim embedding std
    selective_instability: bool = True  # only run instability for borderline samples
    # ---- drift ----
    window_size: int = 128
    drift_alpha: float = 0.01           # family-wise level for KS + Benjamini-Hochberg
    psi_warn: float = 0.10
    psi_crit: float = 0.25
    drift_consecutive: int = 2          # windows above threshold before drift is "sustained"
    exclude_flagged_from_drift: bool = True
    # ---- policy ----
    min_conf: float = 0.50
    high_cluster_count: int = 5         # MEDIUM events within cluster_window -> HIGH
    cluster_window: int = 50
    retrain_requires_approval: bool = True  # must stay True (NFR-S4); validated
    # ---- serving ----
    fallback_enabled: bool = True
    persist_raw_inputs: bool = False    # NFR-SE2

    def validate(self) -> "MonitorConfig":
        errs = []
        if not 0 < self.target_fpr < 0.5:
            errs.append("target_fpr must be in (0, 0.5)")
        if not self.target_fpr < self.low_fpr < 1:
            errs.append("low_fpr must be in (target_fpr, 1)")
        if not 0 < self.high_fpr <= self.target_fpr:
            errs.append("high_fpr must be in (0, target_fpr]")
        if self.fusion_rule not in FUSION_RULES:
            errs.append(f"unknown fusion_rule {self.fusion_rule!r}")
        bad = [i for i in self.indicators if i not in INDICATORS_ALL]
        if bad or not self.indicators:
            errs.append(f"invalid indicators {bad or '[]'}")
        if self.window_size < 8 or self.window_size > 4096:
            errs.append("window_size must be in [8, 4096]")
        if not 0 < self.drift_alpha < 0.5:
            errs.append("drift_alpha must be in (0, 0.5)")
        if not 0 < self.psi_warn < self.psi_crit:
            errs.append("need 0 < psi_warn < psi_crit")
        if self.drift_consecutive < 1:
            errs.append("drift_consecutive must be >= 1")
        if self.instability_passes < 1:
            errs.append("instability_passes must be >= 1")
        if not self.retrain_requires_approval:
            errs.append("retrain_requires_approval cannot be disabled (NFR-S4)")
        if errs:
            raise ValueError("invalid AAMF config: " + "; ".join(errs))
        return self

    def to_dict(self) -> Dict:
        return asdict(self)

    @property
    def config_id(self) -> str:
        blob = json.dumps(self.to_dict(), sort_keys=True).encode()
        return hashlib.sha1(blob).hexdigest()[:10]


def load_config(path: Path | None = None, **overrides) -> MonitorConfig:
    path = Path(path) if path else CONFIG_FILE
    data: Dict = {}
    if path.exists():
        data = json.loads(path.read_text())
    data.update(overrides)
    known = set(MonitorConfig.__dataclass_fields__)
    unknown = set(data) - known
    if unknown:
        raise ValueError(f"unknown config keys: {sorted(unknown)}")
    return MonitorConfig(**data).validate()


API_HOST = "127.0.0.1"   # NFR-SE2: bind locally by default
API_PORT = 8000
import os as _os

API_INTERNAL = _os.environ.get("AAMF_API", "http://127.0.0.1:8000")
