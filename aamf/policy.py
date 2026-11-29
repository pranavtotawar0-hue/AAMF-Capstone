"""Graded response policy (report Table 13), cause-aware.

Severity per sample
-------------------
HIGH    fused score >= HIGH threshold (clean FPR ``high_fpr``), or
        score >= MEDIUM threshold while drift is SUSTAINED, or
        score >= MEDIUM threshold inside a cluster of >= ``high_cluster_count``
        MEDIUM+ events in the last ``cluster_window`` samples.
        -> withhold primary prediction, serve fallback (or abstain), HIGH alert.
MEDIUM  fused score >= MEDIUM threshold (clean FPR ``target_fpr``)
        -> serve with reliability flag, alert, flag for review.
LOW     borderline score (>= LOW threshold), drift WARN/SUSTAINED, or
        confidence < ``min_conf`` -> serve with degradation annotation.
NORMAL  otherwise -> serve.

Retraining (never automatic, NFR-S4)
------------------------------------
When drift becomes SUSTAINED a retraining request is *queued for human
approval* — unless the share of MEDIUM+ samples in the recent window is
elevated (> ``attack_rate_factor`` x target FPR), in which case the request is
blocked and a "drift with suspected attack" event is raised instead, because
retraining on traffic that may be adversarial is harmful.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional

SEVERITIES = ("NORMAL", "LOW", "MEDIUM", "HIGH")


@dataclass
class Thresholds:
    low: float
    medium: float
    high: float


@dataclass
class Decision:
    severity: str
    category: str            # NORMAL | LOW_CONF | DRIFT | SUSPICIOUS | ADVERSARIAL
    action: str              # SERVE | SERVE_ANNOTATED | SERVE_FLAGGED | WITHHOLD_FALLBACK
    alert: bool
    reasons: List[str] = field(default_factory=list)

    def as_dict(self) -> Dict:
        return self.__dict__.copy()


@dataclass
class SystemEvent:
    kind: str                # RETRAIN_REQUESTED | RETRAIN_BLOCKED | DRIFT_SUSTAINED | DRIFT_CLEARED
    severity: str
    details: Dict


class PolicyEngine:
    def __init__(self, thresholds: Thresholds, min_conf: float = 0.5, high_cluster_count: int = 5,
                 cluster_window: int = 50, target_fpr: float = 0.05, attack_rate_factor: float = 3.0):
        self.th = thresholds
        self.min_conf = min_conf
        self.cluster_count = high_cluster_count
        self.recent: Deque[int] = deque(maxlen=cluster_window)
        self.target_fpr = target_fpr
        self.attack_rate_factor = attack_rate_factor
        self._drift_episode_open = False

    def recent_flag_rate(self) -> float:
        return sum(self.recent) / len(self.recent) if self.recent else 0.0

    def decide(self, fused: float, confidence: float, drift_state: str, degraded: bool = False) -> Decision:
        reasons: List[str] = []
        suspicious = fused >= self.th.medium
        cluster = sum(self.recent) + int(suspicious)
        if fused >= self.th.high:
            sev, cat = "HIGH", "ADVERSARIAL"
            reasons.append(f"fused score {fused:.4f} >= HIGH threshold {self.th.high:.4f}")
        elif suspicious and drift_state == "SUSTAINED":
            sev, cat = "HIGH", "ADVERSARIAL"
            reasons.append("per-sample anomaly during sustained drift")
        elif suspicious and cluster >= self.cluster_count:
            sev, cat = "HIGH", "ADVERSARIAL"
            reasons.append(f"cluster of {cluster} suspicious inputs in last {self.recent.maxlen}")
        elif suspicious:
            sev, cat = "MEDIUM", "SUSPICIOUS"
            reasons.append(f"fused score {fused:.4f} >= MEDIUM threshold {self.th.medium:.4f}")
        else:
            sev, cat = "NORMAL", "NORMAL"
            if drift_state in ("WARN", "SUSTAINED"):
                sev, cat = "LOW", "DRIFT"
                reasons.append(f"window drift state {drift_state}")
            if fused >= self.th.low:
                sev = "LOW"
                cat = cat if cat != "NORMAL" else "SUSPICIOUS"
                reasons.append(f"borderline score {fused:.4f} >= LOW threshold {self.th.low:.4f}")
            if confidence < self.min_conf:
                sev = "LOW"
                cat = cat if cat != "NORMAL" else "LOW_CONF"
                reasons.append(f"confidence {confidence:.2f} < {self.min_conf:.2f}")
        if degraded:
            reasons.append("monitoring degraded: a detector failed, passive mode")
        self.recent.append(int(suspicious))
        action = {"NORMAL": "SERVE", "LOW": "SERVE_ANNOTATED", "MEDIUM": "SERVE_FLAGGED",
                  "HIGH": "WITHHOLD_FALLBACK"}[sev]
        return Decision(sev, cat, action, sev in ("MEDIUM", "HIGH"), reasons or ["all indicators below threshold"])

    def on_drift_state(self, state: str, window_info: Optional[Dict] = None) -> List[SystemEvent]:
        """Called after each completed drift window. Returns system-level events."""
        ev: List[SystemEvent] = []
        info = dict(window_info or {})
        if state == "SUSTAINED" and not self._drift_episode_open:
            self._drift_episode_open = True
            rate = self.recent_flag_rate()
            info["recent_suspicious_rate"] = round(rate, 4)
            ev.append(SystemEvent("DRIFT_SUSTAINED", "MEDIUM", info))
            if rate > self.attack_rate_factor * self.target_fpr:
                ev.append(SystemEvent("RETRAIN_BLOCKED", "HIGH", {
                    **info, "reason": "sustained drift coincides with elevated suspicious-input rate; "
                                      "retraining on this traffic is unsafe — human review required"}))
            else:
                ev.append(SystemEvent("RETRAIN_REQUESTED", "MEDIUM", {
                    **info, "status": "PENDING_APPROVAL",
                    "reason": "sustained population drift with no elevated attack signal"}))
        elif state == "STABLE" and self._drift_episode_open:
            self._drift_episode_open = False
            ev.append(SystemEvent("DRIFT_CLEARED", "LOW", info))
        return ev
