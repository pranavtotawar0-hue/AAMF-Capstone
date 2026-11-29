"""End-to-end monitoring pipeline.

input -> shared preprocessing -> ONE forward pass (logits + embedding)
      -> per-sample indicators -> clean-calibrated fusion -> drift window
      -> policy (NORMAL/LOW/MEDIUM/HIGH) -> action (serve / annotate / flag /
         withhold + fallback) -> persistence (via an EventSink).

The pipeline has no knowledge of whether an input is clean or attacked: the
simulator only produces pixels, and those pixels go through exactly this path.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Protocol

import numpy as np
import torch

from aamf.config import CIFAR_CLASSES, MODEL_DIR, MODEL_VERSION, MonitorConfig, load_config
from aamf.control import ModelControl
from aamf.data import normalize
from aamf.detectors import Calibrator, ReferenceProfile, compute_indicators
from aamf.drift import DriftMonitor, DriftReference, features_from
from aamf.policy import PolicyEngine, SystemEvent, Thresholds

log = logging.getLogger("aamf.pipeline")
EXPENSIVE = ("squeeze", "instability")


class EventSink(Protocol):
    def record_prediction(self, rec: Dict) -> Optional[str]: ...
    def record_system_event(self, ev: SystemEvent, config_id: str) -> None: ...
    def record_drift_window(self, rec: Dict, config_id: str) -> None: ...


class NullSink:
    def record_prediction(self, rec):
        return None

    def record_system_event(self, ev, config_id):
        pass

    def record_drift_window(self, rec, config_id):
        pass


class ArtifactsMissing(FileNotFoundError):
    pass


@dataclass
class Artifacts:
    ref: ReferenceProfile
    cal: Calibrator
    drift_ref: DriftReference

    @classmethod
    def load(cls, model_dir=MODEL_DIR) -> "Artifacts":
        paths = [model_dir / n for n in ("reference_profile.npz", "calibration.npz", "drift_reference.npz")]
        missing = [p.name for p in paths if not p.exists()]
        if missing:
            raise ArtifactsMissing(f"missing {missing}; run: python scripts/build_reference.py")
        return cls(ReferenceProfile.load(paths[0]), Calibrator.load(paths[1]), DriftReference.load(paths[2]))


class MonitoringPipeline:
    def __init__(self, cfg: Optional[MonitorConfig] = None, control: Optional[ModelControl] = None,
                 artifacts: Optional[Artifacts] = None, sink: Optional[EventSink] = None):
        self.cfg = cfg or load_config()
        self.control = control or ModelControl(fallback_enabled=self.cfg.fallback_enabled)
        self.art = artifacts or Artifacts.load()
        self.sink = sink or NullSink()
        cal, ind, rule = self.art.cal, self.cfg.indicators, self.cfg.fusion_rule
        self.th = Thresholds(cal.threshold(ind, rule, self.cfg.low_fpr),
                             cal.threshold(ind, rule, self.cfg.target_fpr),
                             cal.threshold(ind, rule, self.cfg.high_fpr))
        self.cheap = [i for i in ind if i not in EXPENSIVE]
        self.policy = PolicyEngine(self.th, self.cfg.min_conf, self.cfg.high_cluster_count,
                                   self.cfg.cluster_window, self.cfg.target_fpr)
        self.drift = DriftMonitor(self.art.drift_ref, self.cfg.window_size, self.cfg.drift_alpha,
                                  self.cfg.drift_consecutive, self.cfg.psi_warn, self.cfg.psi_crit)
        self.n_seen = 0

    # ------------------------------------------------------------------
    def _indicators(self, pix, logits, emb) -> Dict[str, float]:
        cfg = self.cfg
        which = list(cfg.indicators)
        if cfg.selective_instability and any(e in which for e in EXPENSIVE) and self.cheap:
            s = compute_indicators(self.control.primary, pix, self.art.ref, self.cheap, logits=logits, emb=emb)
            # The fused score over a subset can only be <= the full max-fused score, so if the
            # cheap subset already crosses LOW we compute the expensive ones too; otherwise skip.
            partial = float(self.art.cal.fuse(s, self.cheap, "max")[0])
            if cfg.fusion_rule != "max" or partial >= self.th.low:
                s.update(compute_indicators(self.control.primary, pix, self.art.ref,
                                            [w for w in which if w in EXPENSIVE], cfg.instability_passes,
                                            cfg.instability_sigma, logits=logits, emb=emb))
            else:
                for w in which:
                    if w in EXPENSIVE:
                        s[w] = np.array([-np.inf])  # not computed (cannot raise a max-fused score)
        else:
            s = compute_indicators(self.control.primary, pix, self.art.ref, which, cfg.instability_passes,
                                   cfg.instability_sigma, logits=logits, emb=emb)
        return {k: float(v[0]) for k, v in s.items()}

    def process(self, pix: torch.Tensor, image_name: str = "input", source: str = "client",
                persist: bool = True) -> Dict:
        """Process ONE image (pixels in [0,1], shape (1,3,32,32) or (3,32,32))."""
        if pix.dim() == 3:
            pix = pix.unsqueeze(0)
        if pix.shape[1:] != (3, 32, 32):
            raise ValueError(f"expected 3x32x32 input, got {tuple(pix.shape)}")
        if not torch.isfinite(pix).all() or pix.min() < 0 or pix.max() > 1:
            raise ValueError("pixel values must be finite and in [0, 1]")
        t0 = time.perf_counter()
        with torch.no_grad():
            logits, emb = self.control.primary.forward_features(normalize(pix))
        t_inf = time.perf_counter()
        probs = logits.softmax(1)[0]
        pred = int(probs.argmax())
        conf = float(probs[pred])
        degraded = False
        try:
            raw = self._indicators(pix, logits, emb)
            norm = {k: (float(self.art.cal.cdf(k, np.array([v]))[0]) if np.isfinite(v) else None)
                    for k, v in raw.items()}
            fused = float(self.art.cal.fuse({k: np.array([v]) for k, v in raw.items()},
                                            self.cfg.indicators, self.cfg.fusion_rule)[0])
            raw = {k: (v if np.isfinite(v) else None) for k, v in raw.items()}  # None = skipped (selective)
        except Exception as e:  # NFR-S2: a failing detector must not stop serving
            log.exception("detector failure")
            raw, norm, fused, degraded = {"error": str(e)}, {}, 0.0, True
        decision = self.policy.decide(fused, conf, self.drift.state, degraded)

        # drift window: suspicious inputs are kept out so attacks cannot masquerade as drift
        window_result, events = None, []
        if not (self.cfg.exclude_flagged_from_drift and decision.severity in ("MEDIUM", "HIGH")):
            feat = features_from(logits.numpy(), emb.numpy())[0]
            window_result = self.drift.push(feat, pred)
            if window_result is not None:
                events = self.policy.on_drift_state(self.drift.state, window_result.as_dict())

        served = {"class_id": pred, "class_name": CIFAR_CLASSES[pred], "confidence": conf, "model": "primary"}
        fallback = None
        if decision.action == "WITHHOLD_FALLBACK":
            fallback = self.control.fallback_predict(pix)
            served = ({**fallback, "model": "fallback"} if fallback else
                      {"class_id": None, "class_name": None, "confidence": None, "model": "abstain"})
        t_end = time.perf_counter()
        self.n_seen += 1
        rec = {
            "version_id": MODEL_VERSION,
            "config_id": self.cfg.config_id,
            "image_name": image_name,
            "source": source,
            "primary_class": CIFAR_CLASSES[pred],
            "primary_confidence": conf,
            "class_id": served["class_id"],
            "class_name": served["class_name"],
            "confidence": served["confidence"],
            "served_by": served["model"],
            "fallback_class": fallback["class_name"] if fallback else None,
            "fallback_confidence": fallback["confidence"] if fallback else None,
            "entropy": float(-(probs * probs.clamp_min(1e-12).log()).sum()),
            "fused_score": fused,
            "thresholds": {"low": self.th.low, "medium": self.th.medium, "high": self.th.high},
            "indicators_raw": raw,
            "indicators_norm": norm,
            "severity": decision.severity,
            "decision": decision.category,
            "action": decision.action,
            "alert": decision.alert,
            "reason": "; ".join(decision.reasons),
            "drift_state": self.drift.state,
            "drift_window_fill": self.drift.fill(),
            "degraded": degraded,
            "quarantined": decision.action == "WITHHOLD_FALLBACK",
            "latency_ms": round((t_end - t0) * 1000, 3),
            "inference_ms": round((t_inf - t0) * 1000, 3),
            "probs": {CIFAR_CLASSES[i]: float(probs[i]) for i in range(10)},
        }
        if persist:
            rec["pred_id"] = self.sink.record_prediction(rec)
            if window_result is not None:
                self.sink.record_drift_window({**window_result.as_dict(), "state": self.drift.state},
                                              self.cfg.config_id)
            for ev in events:
                self.sink.record_system_event(ev, self.cfg.config_id)
        rec["system_events"] = [e.__dict__ for e in events]
        return rec

    def process_batch(self, pix: torch.Tensor, names: Optional[List[str]] = None, **kw) -> List[Dict]:
        names = names or [f"input_{i}" for i in range(len(pix))]
        return [self.process(pix[i:i + 1], names[i], **kw) for i in range(len(pix))]
