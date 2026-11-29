"""Per-sample anomaly indicators, clean-only calibration and score fusion.

Every indicator is oriented so that *larger = more anomalous*.  All of them
are computed from one primary forward pass (logits + 64-d embedding), except:

* ``squeeze``      – 2 extra forward passes (bit-depth-5 and 2x2-median inputs),
* ``instability``  – K extra passes of the *linear head only* (cheap).

Calibration (``Calibrator``) uses clean data only.  The clean calibration
split is divided in two stratified halves:

* half A  – the empirical CDF of each indicator (normalisation to [0,1]),
* half B  – the fused-score threshold at the target false-positive rate.

so neither the per-indicator normalisation nor the threshold is fitted on the
data it is judged on; the realised FPR is then *measured* on the separate
``eval`` split.  No attack code is imported here (checked by a test).

Legacy mid-semester functions are re-exported from ``aamf.legacy`` so old
scripts keep working.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from aamf.data import normalize
from aamf.legacy import (  # noqa: F401  (backwards compatibility)
    Baseline,
    DriftWindow,
    fuse_decision,
    mahalanobis,
    mean_ks,
    mean_psi,
    psi_1d,
)

LOGIT_INDICATORS = ("msp", "entropy", "margin", "energy")
EMB_INDICATORS = ("maha", "maha_global", "knn")


# ---------------------------------------------------------------- reference
@dataclass
class ReferenceProfile:
    """Statistics of clean *training* embeddings (Lee et al. 2018; Sun et al. 2022)."""

    class_means: np.ndarray      # (10, D)
    tied_precision: np.ndarray   # (D, D)
    global_mean: np.ndarray      # (D,)
    global_precision: np.ndarray  # (D, D)
    knn_bank: np.ndarray         # (M, D) L2-normalised
    emb_std: np.ndarray          # (D,)
    knn_k: int = 10

    @classmethod
    def fit(cls, emb: np.ndarray, y: np.ndarray, knn_bank_size: int = 10000, knn_k: int = 10, seed: int = 0):
        from sklearn.covariance import LedoitWolf

        emb = emb.astype(np.float64)
        means = np.stack([emb[y == c].mean(0) for c in range(10)])
        centred = emb - means[y]
        tied = LedoitWolf().fit(centred)
        glob = LedoitWolf().fit(emb)
        rng = np.random.default_rng(seed)
        bank = emb[rng.permutation(len(emb))[:knn_bank_size]]
        bank = bank / (np.linalg.norm(bank, axis=1, keepdims=True) + 1e-12)
        return cls(means, tied.precision_, glob.location_, glob.precision_, bank.astype(np.float32),
                   emb.std(0) + 1e-6, knn_k)

    def save(self, path) -> None:
        np.savez(path, class_means=self.class_means, tied_precision=self.tied_precision,
                 global_mean=self.global_mean, global_precision=self.global_precision,
                 knn_bank=self.knn_bank, emb_std=self.emb_std, knn_k=self.knn_k)

    @classmethod
    def load(cls, path) -> "ReferenceProfile":
        z = np.load(path)
        return cls(z["class_means"], z["tied_precision"], z["global_mean"], z["global_precision"],
                   z["knn_bank"], z["emb_std"], int(z["knn_k"]))

    # torch views (for differentiable adaptive attack)
    def torch_tensors(self):
        return {
            "mu": torch.tensor(self.class_means, dtype=torch.float32),
            "P": torch.tensor(self.tied_precision, dtype=torch.float32),
            "bank": torch.tensor(self.knn_bank, dtype=torch.float32),
        }


# ---------------------------------------------------------------- squeezing
def bit_depth(pix: torch.Tensor, bits: int = 5) -> torch.Tensor:
    lv = float(2**bits - 1)
    return torch.round(pix * lv) / lv


def median_2x2(pix: torch.Tensor) -> torch.Tensor:
    """2x2 median smoothing (Xu et al. 2018 use 2x2 for CIFAR-10)."""
    p = F.pad(pix, (0, 1, 0, 1), mode="reflect")
    patches = p.unfold(2, 2, 1).unfold(3, 2, 1)  # N,C,32,32,2,2
    flat = patches.reshape(*patches.shape[:4], 4)
    # median of 4 values = mean of the two middle ones
    s = flat.sort(dim=-1).values
    return (s[..., 1] + s[..., 2]) / 2


# ---------------------------------------------------------------- indicators
def _logit_indicators(logits: torch.Tensor) -> Dict[str, np.ndarray]:
    probs = logits.softmax(1)
    top2 = logits.topk(2, dim=1).values
    out = {
        "msp": 1.0 - probs.max(1).values,
        "entropy": -(probs * probs.clamp_min(1e-12).log()).sum(1),
        "margin": -(top2[:, 0] - top2[:, 1]),
        "energy": -torch.logsumexp(logits, 1),
    }
    return {k: v.detach().numpy().astype(np.float64) for k, v in out.items()}


def _emb_indicators(emb: np.ndarray, ref: ReferenceProfile, which: Iterable[str]) -> Dict[str, np.ndarray]:
    out = {}
    e = emb.astype(np.float64)
    if "maha" in which:
        d = e[:, None, :] - ref.class_means[None]               # N,10,D
        m = np.einsum("ncd,de,nce->nc", d, ref.tied_precision, d)
        out["maha"] = np.sqrt(np.clip(m.min(1), 0, None))
    if "maha_global" in which:
        d = e - ref.global_mean
        out["maha_global"] = np.sqrt(np.clip(np.einsum("nd,de,ne->n", d, ref.global_precision, d), 0, None))
    if "knn" in which:
        z = (e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-12)).astype(np.float32)
        sims = z @ ref.knn_bank.T
        k = ref.knn_k
        kth = -np.partition(-sims, k - 1, axis=1)[:, k - 1]
        out["knn"] = 1.0 - kth.astype(np.float64)   # cosine distance to k-th NN
    return out


@torch.no_grad()
def squeeze_score(model, pix: torch.Tensor, probs: torch.Tensor) -> np.ndarray:
    """Max L1 distance between softmax of x and its squeezed versions (Xu et al.)."""
    p1 = model(normalize(bit_depth(pix))).softmax(1)
    p2 = model(normalize(median_2x2(pix))).softmax(1)
    d = torch.stack([(probs - p1).abs().sum(1), (probs - p2).abs().sum(1)], 1).max(1).values
    return d.numpy().astype(np.float64)


@torch.no_grad()
def instability_score(model, emb: torch.Tensor, probs: torch.Tensor, ref: ReferenceProfile,
                      passes: int = 8, sigma: float = 0.25, seed: int = 0) -> np.ndarray:
    """Embedding-noise predictive instability.

    ResNet-20 has no dropout layer, so true MC-dropout is impossible without
    retraining.  This surrogate perturbs the penultimate embedding with
    Gaussian noise (``sigma`` x per-dimension clean std) and measures the mean
    total-variation distance between the perturbed and clean softmax.  Only the
    linear head is re-run, so the cost is tiny.  Reported as a surrogate, not
    as MC-dropout.
    """
    g = torch.Generator().manual_seed(seed)
    std = torch.tensor(ref.emb_std, dtype=emb.dtype)
    acc = torch.zeros(len(emb))
    for _ in range(passes):
        noisy = emb + sigma * std * torch.randn(emb.shape, generator=g)
        acc += 0.5 * (model.head(noisy).softmax(1) - probs).abs().sum(1)
    return (acc / passes).numpy().astype(np.float64)


@torch.no_grad()
def compute_indicators(model, pix: torch.Tensor, ref: ReferenceProfile, which: Sequence[str],
                       instability_passes: int = 8, instability_sigma: float = 0.25,
                       logits: Optional[torch.Tensor] = None, emb: Optional[torch.Tensor] = None,
                       ) -> Dict[str, np.ndarray]:
    """Compute the requested indicators for a batch of pixel tensors in [0,1]."""
    which = list(which)
    if logits is None or emb is None:
        logits, emb = model.forward_features(normalize(pix))
    out: Dict[str, np.ndarray] = {}
    lg = _logit_indicators(logits)
    out.update({k: v for k, v in lg.items() if k in which})
    out.update(_emb_indicators(emb.numpy(), ref, [w for w in which if w in EMB_INDICATORS]))
    probs = logits.softmax(1)
    if "squeeze" in which:
        out["squeeze"] = squeeze_score(model, pix, probs)
    if "instability" in which:
        out["instability"] = instability_score(model, emb, probs, ref, instability_passes, instability_sigma)
    return out


def batched_indicators(model, pix: torch.Tensor, ref: ReferenceProfile, which: Sequence[str],
                       bs: int = 500, **kw) -> Dict[str, np.ndarray]:
    parts: List[Dict[str, np.ndarray]] = []
    for i in range(0, len(pix), bs):
        parts.append(compute_indicators(model, pix[i:i + bs], ref, which, **kw))
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


# ---------------------------------------------------------------- calibration
class Calibrator:
    """Clean-only normalisation and thresholding."""

    def __init__(self, ref_scores: Dict[str, np.ndarray], thr_scores: Dict[str, np.ndarray]):
        self.ref = {k: np.sort(np.asarray(v, dtype=np.float64)) for k, v in ref_scores.items()}
        self.thr = {k: np.asarray(v, dtype=np.float64) for k, v in thr_scores.items()}
        self._cache: Dict = {}

    @property
    def indicators(self) -> List[str]:
        return sorted(self.ref)

    def cdf(self, name: str, scores: np.ndarray) -> np.ndarray:
        """Fraction of clean half-A scores strictly below; in [0, 1]."""
        r = self.ref[name]
        return np.searchsorted(r, np.asarray(scores, dtype=np.float64), side="left") / len(r)

    def pvalue(self, name: str, scores: np.ndarray) -> np.ndarray:
        r = self.ref[name]
        n_ge = len(r) - np.searchsorted(r, np.asarray(scores, dtype=np.float64), side="left")
        return (1.0 + n_ge) / (len(r) + 1.0)

    def normalise(self, scores: Dict[str, np.ndarray], which: Sequence[str]) -> Dict[str, np.ndarray]:
        return {k: self.cdf(k, scores[k]) for k in which}

    def fuse(self, scores: Dict[str, np.ndarray], which: Sequence[str], rule: str) -> np.ndarray:
        return fuse({k: scores[k] for k in which}, rule, self)

    def threshold(self, which: Sequence[str], rule: str, fpr: float) -> float:
        key = (tuple(sorted(which)), rule, round(fpr, 6))
        if key not in self._cache:
            fused = self.fuse(self.thr, which, rule)
            self._cache[key] = float(np.quantile(fused, 1.0 - fpr, method="higher"))
        return self._cache[key]

    def save(self, path) -> None:
        np.savez(path, **{f"ref__{k}": v for k, v in self.ref.items()},
                 **{f"thr__{k}": v for k, v in self.thr.items()})

    @classmethod
    def load(cls, path) -> "Calibrator":
        z = np.load(path)
        ref = {k[5:]: z[k] for k in z.files if k.startswith("ref__")}
        thr = {k[5:]: z[k] for k in z.files if k.startswith("thr__")}
        return cls(ref, thr)


def fuse(raw: Dict[str, np.ndarray], rule: str, cal: Calibrator) -> np.ndarray:
    """Combine raw indicator scores into one anomaly score (higher = worse).

    * ``max``    – max of clean-CDF-normalised scores (equivalent to taking
                   the smallest per-indicator p-value).
    * ``mean``   – mean of normalised scores (the original equal-weight rule).
    * ``fisher`` – Fisher's combination  -2 * sum(log p_i).  Independence is
                   not assumed for validity because the threshold is set
                   empirically on clean data.
    No rule is fitted on adversarial data.
    """
    names = list(raw)
    if rule == "max":
        return np.max(np.stack([cal.cdf(k, raw[k]) for k in names]), 0)
    if rule == "mean":
        return np.mean(np.stack([cal.cdf(k, raw[k]) for k in names]), 0)
    if rule == "fisher":
        return -2.0 * np.sum(np.log(np.stack([cal.pvalue(k, raw[k]) for k in names])), 0)
    raise ValueError(f"unknown fusion rule {rule}")


# ---------------------------------------------------------------- metrics
def auroc(neg: np.ndarray, pos: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    y = np.r_[np.zeros(len(neg)), np.ones(len(pos))]
    return float(roc_auc_score(y, np.r_[neg, pos]))


# ---------------------------------------------------------------- adaptive surrogate
class DifferentiableDetector:
    """Smooth surrogate of the deployed detector, used *only* by the adaptive attack.

    Each indicator is standardised with clean half-A mean/std and combined with
    a soft maximum (logsumexp/beta), mirroring the deployed max rule.  Squeezing
    uses a straight-through estimator for rounding (BPDA, Athalye et al. 2018).
    """

    def __init__(self, model, ref: ReferenceProfile, cal: Calibrator, which: Sequence[str], beta: float = 5.0):
        self.model, self.ref, self.which, self.beta = model, ref, list(which), beta
        self.t = ref.torch_tensors()
        self.stats = {k: (float(cal.ref[k].mean()), float(cal.ref[k].std() + 1e-8)) for k in self.which}

    def _ste_bits(self, pix):
        return pix + (bit_depth(pix) - pix).detach()

    def __call__(self, pix: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        model = self.model
        emb = model.embed(normalize(pix))
        terms = []
        for k in self.which:
            if k == "maha":
                d = emb[:, None, :] - self.t["mu"][None]
                s = torch.einsum("ncd,de,nce->nc", d, self.t["P"], d).clamp_min(0).min(1).values.add(1e-9).sqrt()
            elif k == "knn":
                z = emb / (emb.norm(dim=1, keepdim=True) + 1e-12)
                s = 1.0 - (z @ self.t["bank"].T).topk(self.ref.knn_k, dim=1).values[:, -1]
            elif k == "margin":
                t2 = logits.topk(2, dim=1).values
                s = -(t2[:, 0] - t2[:, 1])
            elif k == "msp":
                s = 1.0 - logits.softmax(1).max(1).values
            elif k == "entropy":
                p = logits.softmax(1)
                s = -(p * p.clamp_min(1e-12).log()).sum(1)
            elif k == "energy":
                s = -torch.logsumexp(logits, 1)
            elif k == "squeeze":
                p = logits.softmax(1)
                p1 = model(normalize(self._ste_bits(pix))).softmax(1)
                p2 = model(normalize(median_2x2(pix))).softmax(1)
                s = torch.maximum((p - p1).abs().sum(1), (p - p2).abs().sum(1))
            else:
                continue
            mu, sd = self.stats[k]
            terms.append((s - mu) / sd)
        z = torch.stack(terms, 1)
        return torch.logsumexp(self.beta * z, 1) / self.beta
