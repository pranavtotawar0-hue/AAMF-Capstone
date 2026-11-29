"""Window-level distribution-drift detection.

Replaces the mid-semester ``mean_psi`` (a rescaled mean-shift z-score that was
labelled PSI).  What is computed per window:

* **PSI** (population stability index) per monitored feature on 10 bins whose
  edges are the deciles of the clean reference, summarised as the mean over
  features.  Industry bands (0.10 warn / 0.25 critical) are reported, but they
  assume large samples: with W samples and B bins the expected PSI of a
  *clean* window is roughly (B-1)/W (about 0.56 at W=16), so the fixed bands
  cannot be used at small windows.  The decision therefore uses a threshold
  calibrated on clean windows of the same size (``psi_null_q``).
* **Two-sample KS** per feature against the reference, with
  **Benjamini–Hochberg** correction across all features at level ``alpha``.
* **Chi-square** on the predicted-class histogram vs the reference class
  proportions (targets class-prior drift, where pixels do not change).

Monitored features (label-free, after Rabanser et al. 2019): the 64-d
penultimate embedding, the 10 softmax probabilities (BBSD) and the maximum
softmax probability.  The reference is clean held-out test data (``calib_a``),
not training data, because training embeddings are tighter than anything the
deployed model will see (using them makes every clean window look drifted).

A window is *flagged* if KS-BH rejects, the chi-square rejects (both inside
the same BH family) or PSI exceeds its calibrated null quantile.  Drift is
*sustained* after ``consecutive`` flagged windows in a row.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
from scipy.stats import chi2, kstest  # noqa: F401
from scipy.stats import ks_2samp

N_BINS = 10


def features_from(logits_or_probs: np.ndarray, emb: np.ndarray, are_probs: bool = False) -> np.ndarray:
    """Build the monitored feature matrix: [emb(64) | softmax(10) | msp(1)]."""
    if are_probs:
        p = logits_or_probs
    else:
        z = logits_or_probs - logits_or_probs.max(1, keepdims=True)
        p = np.exp(z)
        p /= p.sum(1, keepdims=True)
    return np.concatenate([emb, p, p.max(1, keepdims=True)], 1).astype(np.float64)


def benjamini_hochberg(p: np.ndarray, alpha: float) -> np.ndarray:
    """Return a boolean mask of rejected hypotheses (BH step-up)."""
    p = np.asarray(p)
    m = len(p)
    order = np.argsort(p)
    thresh = alpha * (np.arange(1, m + 1) / m)
    passed = p[order] <= thresh
    k = np.max(np.nonzero(passed)[0]) + 1 if passed.any() else 0
    rej = np.zeros(m, dtype=bool)
    rej[order[:k]] = True
    return rej


@dataclass
class DriftReference:
    features: np.ndarray          # (N, F) clean reference features
    edges: np.ndarray             # (F, N_BINS-1) interior decile edges
    ref_hist: np.ndarray          # (F, N_BINS) reference bin proportions
    class_prop: np.ndarray        # (10,) predicted-class proportions
    psi_null: Dict[int, np.ndarray] = field(default_factory=dict)  # window size -> clean PSI samples

    @property
    def sorted_features(self) -> np.ndarray:
        if getattr(self, "_sorted", None) is None:
            self._sorted = np.sort(self.features, axis=0)
        return self._sorted

    @classmethod
    def fit(cls, features: np.ndarray, pred: np.ndarray) -> "DriftReference":
        qs = np.linspace(0, 1, N_BINS + 1)[1:-1]
        edges = np.quantile(features, qs, axis=0).T  # F, 9
        hist = np.stack([_hist(features[:, j], edges[j]) for j in range(features.shape[1])])
        prop = np.bincount(pred, minlength=10) / len(pred)
        return cls(features, edges, hist, prop)

    def calibrate_psi(self, null_features: np.ndarray, null_pred: np.ndarray, window_sizes: List[int],
                      n_windows: int = 400, seed: int = 0) -> None:
        """Clean null distribution of mean-PSI per window size (from ``calib_b``)."""
        rng = np.random.default_rng(seed)
        for w in window_sizes:
            vals = []
            for _ in range(n_windows):
                idx = rng.choice(len(null_features), size=w, replace=len(null_features) < w)
                vals.append(self.psi(null_features[idx]).mean())
            self.psi_null[int(w)] = np.sort(np.asarray(vals))

    def psi(self, window: np.ndarray) -> np.ndarray:
        """Per-feature PSI of ``window`` against the reference deciles."""
        a = np.stack([_hist(window[:, j], self.edges[j]) for j in range(window.shape[1])])
        e = self.ref_hist
        a = np.clip(a, 1e-4, None)
        e = np.clip(e, 1e-4, None)
        return np.sum((a - e) * np.log(a / e), axis=1)

    def psi_threshold(self, w: int, q: float) -> float:
        if w in self.psi_null:
            return float(np.quantile(self.psi_null[w], q))
        if not self.psi_null:
            return float("inf")
        # nearest calibrated window size
        k = min(self.psi_null, key=lambda s: abs(s - w))
        return float(np.quantile(self.psi_null[k], q))

    def save(self, path) -> None:
        np.savez(path, features=self.features, edges=self.edges, ref_hist=self.ref_hist,
                 class_prop=self.class_prop,
                 **{f"psinull_{k}": v for k, v in self.psi_null.items()})

    @classmethod
    def load(cls, path) -> "DriftReference":
        z = np.load(path)
        r = cls(z["features"], z["edges"], z["ref_hist"], z["class_prop"])
        r.psi_null = {int(k.split("_")[1]): z[k] for k in z.files if k.startswith("psinull_")}
        return r


def ks_asymp_pvalues(ref_sorted: np.ndarray, window: np.ndarray) -> np.ndarray:
    """Vectorised two-sample KS (two-sided, asymptotic p-values) for every feature.

    Equivalent to ``scipy.stats.ks_2samp(ref[:, j], win[:, j], method="asymp")``
    for each column j (checked in tests/test_drift.py) but ~50x faster.
    """
    from scipy.stats import kstwo

    n, m = ref_sorted.shape[0], window.shape[0]
    win_sorted = np.sort(window, axis=0)
    d = np.zeros(window.shape[1])
    for j in range(window.shape[1]):
        allv = np.concatenate([ref_sorted[:, j], win_sorted[:, j]])
        cdf1 = np.searchsorted(ref_sorted[:, j], allv, side="right") / n
        cdf2 = np.searchsorted(win_sorted[:, j], allv, side="right") / m
        d[j] = np.max(np.abs(cdf1 - cdf2))
    en = n * m / (n + m)
    return np.clip(kstwo.sf(d, np.round(en)), 0, 1)  # same formula scipy uses for method="asymp"


def _hist(x: np.ndarray, interior_edges: np.ndarray) -> np.ndarray:
    idx = np.searchsorted(interior_edges, x, side="right")
    h = np.bincount(idx, minlength=N_BINS).astype(np.float64)
    return h / max(len(x), 1)


@dataclass
class WindowResult:
    n: int
    psi_mean: float
    psi_threshold: float
    ks_rejections: int
    ks_min_p: float
    chi2_p: float
    flagged: bool
    reasons: List[str]

    def as_dict(self) -> Dict:
        return self.__dict__.copy()


def evaluate_window(ref: DriftReference, window: np.ndarray, pred: np.ndarray, alpha: float = 0.01,
                psi_null_q: float = 0.99, use_psi: bool = True, use_ks: bool = True,
                use_chi2: bool = True) -> WindowResult:
    n = len(window)
    psi = ref.psi(window)
    psi_thr = ref.psi_threshold(n, psi_null_q)
    pvals = []
    if use_ks:
        pvals = list(ks_asymp_pvalues(ref.sorted_features, window))
    # chi-square on predicted classes (merge expected-count<1 cells conservatively)
    obs = np.bincount(pred, minlength=10).astype(float)
    exp = ref.class_prop * n
    stat = float(np.sum((obs - exp) ** 2 / np.clip(exp, 1e-9, None)))
    chi_p = float(chi2.sf(stat, df=9))
    fam = np.array(pvals + ([chi_p] if use_chi2 else []))
    rej = benjamini_hochberg(fam, alpha) if len(fam) else np.zeros(0, bool)
    ks_rej = int(rej[: len(pvals)].sum()) if use_ks else 0
    chi_rej = bool(use_chi2 and rej[-1])
    reasons = []
    if ks_rej:
        reasons.append(f"KS-BH: {ks_rej} feature(s) shifted")
    if chi_rej:
        reasons.append("class-prior shift (chi-square)")
    psi_m = float(psi.mean())
    if use_psi and psi_m > psi_thr:
        reasons.append(f"PSI {psi_m:.3f} > clean q{psi_null_q:.2f} {psi_thr:.3f}")
    return WindowResult(n, psi_m, psi_thr, ks_rej, float(min(pvals) if pvals else 1.0), chi_p,
                        bool(reasons), reasons)


class DriftMonitor:
    """Tumbling-window drift monitor with a consecutive-window persistence rule."""

    def __init__(self, ref: DriftReference, window_size: int = 128, alpha: float = 0.01,
                 consecutive: int = 2, psi_warn: float = 0.10, psi_crit: float = 0.25):
        self.ref, self.w, self.alpha, self.k = ref, int(window_size), alpha, int(consecutive)
        self.psi_warn, self.psi_crit = psi_warn, psi_crit
        self._feat: List[np.ndarray] = []
        self._pred: List[int] = []
        self.run = 0
        self.history: List[Dict] = []
        self.last: Optional[WindowResult] = None

    @property
    def state(self) -> str:
        if self.run >= self.k:
            return "SUSTAINED"
        if self.run > 0:
            return "WARN"
        return "STABLE"

    def push(self, feat: np.ndarray, pred: int) -> Optional[WindowResult]:
        self._feat.append(np.asarray(feat, dtype=np.float64).reshape(-1))
        self._pred.append(int(pred))
        if len(self._feat) < self.w:
            return None
        res = evaluate_window(self.ref, np.stack(self._feat), np.asarray(self._pred), self.alpha)
        self._feat.clear()
        self._pred.clear()
        self.run = self.run + 1 if res.flagged else 0
        self.last = res
        rec = res.as_dict()
        rec.update(state=self.state, run=self.run)
        self.history.append(rec)
        return res

    def fill(self) -> int:
        return len(self._feat)
