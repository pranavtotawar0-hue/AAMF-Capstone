"""Mid-semester detector code, preserved unchanged for comparison and audit.

Known limitations (see docs/AUDIT.md):
* ``mean_psi`` is NOT a population stability index: it is 0.35 x the RMS
  z-score of the window mean over the first 16 embedding dims.  It is kept so
  the mid-semester numbers can be regenerated; the live system now uses
  ``aamf.drift`` (real binned PSI + KS with Benjamini-Hochberg).
* ``Baseline.maha_score`` uses one class-agnostic Gaussian fitted on training
  embeddings, mapped through 1-exp(-d/p95).  The live system uses the
  class-conditional distance in ``aamf.detectors`` (indicator ``maha``) and
  exposes this one as ``maha_global``.
* ``fuse_decision`` is a priority cascade on a single score with a fixed 0.80
  constant; it has been replaced by ``aamf.policy``.
"""
from collections import deque
from typing import Deque, Dict, Tuple

import numpy as np
from scipy.stats import ks_2samp

from aamf.config import DEFAULT_THRESHOLDS


def _safe_hist(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    h, _ = np.histogram(values, bins=edges)
    h = h.astype(np.float64) + 1e-6
    return h / h.sum()


def psi_1d(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    lo = float(min(expected.min(), actual.min()))
    hi = float(max(expected.max(), actual.max()))
    if hi - lo < 1e-8:
        return 0.0
    edges = np.linspace(lo, hi, bins + 1)
    e = _safe_hist(expected, edges)
    a = _safe_hist(actual, edges)
    return float(np.sum((a - e) * np.log(a / e)))


def mean_psi(baseline: np.ndarray, window: np.ndarray, max_dims: int = 16, target_n: int = 48) -> float:
    """Calibrated drift score on the 0.10 / 0.25 bands of Table 4.3.

    Classical PSI is unstable on a short live window, so we report a
    PSI-scaled mean-shift of the embedding (same operator-facing name).
    """
    if window is None or len(window) == 0:
        return 0.0
    if len(window) < 4:
        return 0.0
    mu_b = baseline.mean(axis=0)
    sd_b = baseline.std(axis=0) + 1e-6
    mu_w = window.mean(axis=0)
    d = min(baseline.shape[1], window.shape[1], max_dims)
    z = (mu_w[:d] - mu_b[:d]) / sd_b[:d]
    rms = float(np.sqrt(np.mean(z**2)))
    # rms ~ 0.3 (clean) -> 0.06; rms ~ 0.8 -> 0.16; rms ~ 1.4 -> 0.28
    return float(np.clip(rms * 0.35, 0.0, 2.0))


def mean_ks(baseline: np.ndarray, window: np.ndarray, max_dims: int = 16) -> float:
    d = min(baseline.shape[1], window.shape[1], max_dims)
    ps = []
    for i in range(d):
        try:
            _, p = ks_2samp(baseline[:, i], window[:, i])
            ps.append(p)
        except Exception:
            continue
    return float(np.mean(ps)) if ps else 1.0


def mahalanobis(x: np.ndarray, mean: np.ndarray, cov_inv: np.ndarray) -> float:
    d = x - mean
    return float(np.sqrt(np.clip(d @ cov_inv @ d, 0.0, None)))


class Baseline:
    def __init__(self, path):
        z = np.load(path, allow_pickle=False)
        self.embeddings = z["embeddings"].astype(np.float64)
        self.mean = z["mean"].astype(np.float64)
        self.cov_inv = z["cov_inv"].astype(np.float64)
        self.maha_p95 = float(z["maha_p95"])
        self.n = int(z["n"])

    def maha_score(self, emb: np.ndarray) -> float:
        raw = mahalanobis(emb, self.mean, self.cov_inv)
        # map so that p95 of clean data ~ 0.5, large distances approach 1
        return float(1.0 - np.exp(-raw / max(self.maha_p95, 1e-6)))


class DriftWindow:
    def __init__(self, size: int = 64):
        self.size = size
        self._buf: Deque[np.ndarray] = deque(maxlen=size)

    def push(self, emb: np.ndarray) -> None:
        self._buf.append(np.asarray(emb, dtype=np.float64).reshape(-1))

    def matrix(self) -> np.ndarray:
        if not self._buf:
            return np.zeros((0, 1))
        return np.stack(list(self._buf), axis=0)

    def __len__(self) -> int:
        return len(self._buf)


def fuse_decision(
    psi: float,
    ks_p: float,
    adv_score: float,
    confidence: float,
    thresholds: Dict,
) -> Tuple[str, str, str]:
    """Return (label, severity, reason) using the Table 4.3 priority."""
    th = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
    if adv_score >= th["adv_th"]:
        return "ADVERSARIAL", "CRITICAL", f"adversarial_score {adv_score:.2f} >= {th['adv_th']:.2f}"
    if psi >= th["psi_crit"]:
        return "DRIFT", "HIGH", f"PSI {psi:.2f} >= {th['psi_crit']:.2f}"
    if psi >= th["psi_warn"]:
        return "DRIFT", "WARN", f"PSI {psi:.2f} in warn band"
    if confidence < th["min_conf"]:
        return "LOW_CONF", "INFO", f"confidence {confidence:.2f} < {th['min_conf']:.2f}"
    return "NORMAL", "INFO", "all detectors below threshold"
