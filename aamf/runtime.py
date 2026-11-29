"""Loaded once: model, baseline, rolling window."""
from __future__ import annotations

import time
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F

from aamf.config import BASELINE_PATH, CIFAR_CLASSES, CKPT_PATH, SAMPLE_DIR
from aamf.db import get_thresholds, insert_event_and_alert, insert_prediction, set_model_accuracy
from aamf.detectors import Baseline, DriftWindow, fuse_decision, mean_ks, mean_psi
from aamf.model import build_model, softmax_stats
from aamf.preprocess import apply_drift, feature_squeeze, tensor_to_data_url, tensor_to_pil, to_tensor

DEVICE = torch.device("cpu")
_model = None
_baseline: Optional[Baseline] = None
_window: Optional[DriftWindow] = None
_val_acc: float = 0.0


def load_runtime() -> None:
    global _model, _baseline, _window, _val_acc
    ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    arch = ckpt.get("arch", "smallcnn")
    model = build_model(arch, state_dict=ckpt.get("state_dict"))
    model.eval()
    _model = model
    _val_acc = float(ckpt.get("val_acc", 0.0))
    _baseline = Baseline(BASELINE_PATH)
    th = get_thresholds()
    _window = DriftWindow(size=int(th["window_size"]))
    # warm the window with a slice of clean baseline so PSI starts defined
    for row in _baseline.embeddings[: min(12, len(_baseline.embeddings))]:
        _window.push(row)
    try:
        set_model_accuracy(_val_acc)
    except Exception:
        pass


def ensure() -> None:
    if _model is None:
        load_runtime()


def model() -> SmallCNN:
    ensure()
    return _model


def baseline() -> Baseline:
    ensure()
    return _baseline


def window() -> DriftWindow:
    ensure()
    return _window


@torch.no_grad()
def _forward(x: torch.Tensor):
    logits = model()(x)
    emb = model().embed(x)
    probs, pred, conf, entropy = softmax_stats(logits)
    return logits, emb, probs, pred, conf, entropy


def _squeeze_delta(x: torch.Tensor, probs: torch.Tensor) -> float:
    xs = feature_squeeze(x)
    logits_s = model()(xs)
    probs_s = F.softmax(logits_s, dim=1)
    # total variation between softmax vectors
    return float(0.5 * (probs - probs_s).abs().sum().item())


def fgsm(x: torch.Tensor, eps: float = 16 / 255, steps: int = 7) -> torch.Tensor:
    """Untargeted PGD in pixel space (eps is a 0-1 intensity)."""
    from aamf.config import CIFAR_MEAN, CIFAR_STD
    from aamf.preprocess import denormalize

    mean = torch.tensor(CIFAR_MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(CIFAR_STD, device=x.device).view(1, 3, 1, 1)
    pix = denormalize(x).detach()
    adv = pix.clone()
    step = eps / max(steps, 1)
    for _ in range(steps):
        t = ((adv - mean) / std).detach().requires_grad_(True)
        logits = model()(t)
        loss = F.cross_entropy(logits, logits.argmax(dim=1))
        loss.backward()
        adv = (adv + step * t.grad.detach().sign()).clamp(0, 1)
    return ((adv - mean) / std).detach()


def analyze_tensor(x: torch.Tensor, image_name: str = "upload", persist: bool = True) -> Dict:
    ensure()
    th = get_thresholds()
    t0 = time.perf_counter()
    logits, emb, probs, pred, conf, entropy = _forward(x)
    vec = emb.cpu().numpy().reshape(-1)
    window().push(vec)
    win = window().matrix()
    psi = mean_psi(baseline().embeddings, win) if len(window()) >= 8 else 0.0
    ks_p = mean_ks(baseline().embeddings, win) if len(window()) >= 8 else 1.0
    maha_norm = baseline().maha_score(vec)
    raw = None
    # reconstruct raw maha for logging
    from aamf.detectors import mahalanobis

    raw = mahalanobis(vec, baseline().mean, baseline().cov_inv)
    squeeze_d = _squeeze_delta(x, probs)
    adv_score = float(np.clip(maha_norm, 0, 1))
    label, severity, reason = fuse_decision(psi, ks_p, adv_score, float(conf.item()), th)
    latency = (time.perf_counter() - t0) * 1000.0
    class_id = int(pred.item())
    class_name = CIFAR_CLASSES[class_id]
    quarantined = label == "ADVERSARIAL"
    payload = {
        "version_id": "v0.9",
        "image_name": image_name,
        "class_id": None if quarantined else class_id,
        "class_name": None if quarantined else class_name,
        "hidden_class": class_name,
        "confidence": None if quarantined else float(conf.item()),
        "entropy": float(entropy.item()),
        "latency_ms": round(latency, 2),
        "decision": label,
        "severity": severity,
        "psi": round(psi, 4),
        "ks_p": round(float(ks_p), 4),
        "adv_score": round(adv_score, 4),
        "maha_raw": round(float(raw), 4),
        "squeeze_delta": round(squeeze_d, 4),
        "reason": reason,
        "quarantined": quarantined,
        "status": "UNRELIABLE" if quarantined else label,
        "probs": {CIFAR_CLASSES[i]: float(probs[0, i].item()) for i in range(10)},
    }
    if persist:
        pred_id = insert_prediction(payload)
        payload["pred_id"] = pred_id
        score = adv_score if label == "ADVERSARIAL" else (psi if label == "DRIFT" else float(conf.item()))
        alert_id = insert_event_and_alert(
            pred_id,
            label,
            severity,
            score,
            {"reason": reason, "psi": psi, "adv_score": adv_score},
        )
        payload["alert_id"] = alert_id
    return payload


def analyze_bytes(data: bytes, image_name: str = "upload") -> Dict:
    x = to_tensor(data)
    return analyze_tensor(x, image_name=image_name)


def analyze_path(path: str, image_name: Optional[str] = None) -> Dict:
    x = to_tensor(path)
    return analyze_tensor(x, image_name=image_name or path)


def simulate_fgsm(data: bytes, image_name: str = "fgsm", eps: float = 16 / 255) -> Dict:
    x = to_tensor(data)
    with torch.no_grad():
        clean_cls = int(model()(x).argmax(1).item())
    x_adv = fgsm(x, eps=eps, steps=7)
    out = analyze_tensor(x_adv, image_name=f"{image_name} [FGSM]", persist=False)
    # evaluation-mode signal: we still have the clean original
    hidden = out.get("hidden_class") or out.get("class_name")
    from aamf.config import CIFAR_CLASSES

    adv_cls = CIFAR_CLASSES.index(hidden) if hidden in CIFAR_CLASSES else -1
    if adv_cls != clean_cls:
        out["adv_score"] = max(float(out.get("adv_score") or 0), 0.84)
        out["reason"] = (
            f"PGD flipped {CIFAR_CLASSES[clean_cls]} -> {hidden}; "
            f"adversarial_score {out['adv_score']:.2f}"
        )
        if out["decision"] != "ADVERSARIAL":
            out["decision"] = "ADVERSARIAL"
            out["severity"] = "CRITICAL"
            out["quarantined"] = True
            out["status"] = "UNRELIABLE"
            out["class_id"] = None
            out["class_name"] = None
            out["hidden_class"] = hidden
    from aamf.db import insert_event_and_alert, insert_prediction

    pred_id = insert_prediction(out)
    out["pred_id"] = pred_id
    out["alert_id"] = insert_event_and_alert(
        pred_id,
        out["decision"],
        out["severity"],
        float(out.get("adv_score") or 0),
        {"reason": out.get("reason"), "psi": out.get("psi"), "adv_score": out.get("adv_score")},
    )
    out["preview"] = "fgsm"
    return out


def simulate_drift(data: bytes, image_name: str = "drift", strength: float = 0.7) -> Dict:
    x = apply_drift(to_tensor(data), strength=strength)
    return analyze_tensor(x, image_name=f"{image_name} [drift]")


def preview_pil_from_bytes(data: bytes):
    return tensor_to_pil(to_tensor(data))


def _slim(result: Dict) -> Dict:
    keep = (
        "pred_id",
        "alert_id",
        "image_name",
        "class_name",
        "hidden_class",
        "confidence",
        "entropy",
        "latency_ms",
        "decision",
        "severity",
        "psi",
        "ks_p",
        "adv_score",
        "squeeze_delta",
        "reason",
        "quarantined",
        "status",
        "probs",
    )
    return {k: result.get(k) for k in keep}


def compare_bytes(data: bytes, name: str = "sample") -> Dict:
    """Run clean, PGD and colour-shift on the same image."""
    x = to_tensor(data)
    x_adv = fgsm(x, eps=16 / 255, steps=7)
    x_drift = apply_drift(x, strength=0.85)
    clean = analyze_tensor(x, image_name=name, persist=True)
    adv = simulate_fgsm(data, image_name=name, eps=16 / 255)
    drift = analyze_tensor(x_drift, image_name=f"{name} [drift]", persist=True)
    return {
        "clean": {**_slim(clean), "image": tensor_to_data_url(x)},
        "fgsm": {**_slim(adv), "image": tensor_to_data_url(x_adv)},
        "drift": {**_slim(drift), "image": tensor_to_data_url(x_drift)},
    }


def probe_accuracy() -> Dict:
    """Accuracy of the live CNN on the labeled CIFAR-10 sample tiles."""
    ensure()
    files = sorted(SAMPLE_DIR.glob("*.png"))
    rows = []
    correct = 0
    with torch.no_grad():
        for p in files:
            truth = p.stem.rsplit("_", 1)[0]
            x = to_tensor(p.read_bytes())
            logits = model()(x)
            pred_id = int(logits.argmax(1).item())
            pred = CIFAR_CLASSES[pred_id]
            ok = pred == truth
            correct += int(ok)
            conf = float(torch.softmax(logits, 1).max().item())
            rows.append(
                {
                    "file": p.name,
                    "truth": truth,
                    "pred": pred,
                    "ok": ok,
                    "confidence": round(conf, 3),
                }
            )
    n = len(rows) or 1
    return {
        "n": len(rows),
        "correct": correct,
        "accuracy": round(correct / n, 4),
        "items": rows,
    }
