"""Process-wide runtime: one MonitoringPipeline bound to the SQLite store.

Public functions keep the mid-semester names used by ``api/main.py`` and the
dashboards, but every path now goes through ``aamf.pipeline`` — the decision
is made only from the input pixels.

Removed (see docs/AUDIT.md, finding F1): the old ``simulate_fgsm`` compared
the attacked prediction with the *clean* prediction and, if they differed,
forced ``adv_score >= 0.84`` and the ADVERSARIAL label.  That used ground
truth the monitor cannot have and made the demo's detections fictitious.
The old ``fgsm`` was also a 7-step iterative attack; real FGSM/PGD/DeepFool
now come from ``aamf.attacks``.
"""
from __future__ import annotations

import threading
from typing import Dict, Optional

import torch

from aamf.config import CIFAR_CLASSES, SAMPLE_DIR, load_config
from aamf.db import SqliteSink, init_db, record_config_change, set_model_accuracy
from aamf.pipeline import MonitoringPipeline
from aamf.preprocess import colour_shift, pixels_to_data_url, to_pixels

_lock = threading.RLock()
_pipe: Optional[MonitoringPipeline] = None

ATTACKS = ("fgsm", "pgd", "deepfool")
DRIFTS = ("colour", "gaussian_noise", "shot_noise", "gaussian_blur", "contrast", "brightness", "jpeg", "pixelate")


def load_runtime(**cfg_overrides) -> MonitoringPipeline:
    global _pipe
    with _lock:
        init_db()
        cfg = load_config(**cfg_overrides)
        _pipe = MonitoringPipeline(cfg, sink=SqliteSink())
        record_config_change(cfg.config_id, {"event": "runtime_loaded", **cfg.to_dict()})
        try:
            set_model_accuracy(float(_pipe.control.primary_meta.get("val_acc", 0.0)))
        except Exception:
            pass
        return _pipe


def pipeline() -> MonitoringPipeline:
    if _pipe is None:
        load_runtime()
    return _pipe


def _label_from_name(name: str) -> Optional[int]:
    stem = name.rsplit("/", 1)[-1].split(".")[0].rsplit("_", 1)[0]
    return CIFAR_CLASSES.index(stem) if stem in CIFAR_CLASSES else None


def analyze_tensor(pix: torch.Tensor, image_name: str = "upload", source: str = "client",
                   persist: bool = True) -> Dict:
    with _lock:
        return pipeline().process(pix, image_name, source=source, persist=persist)


def analyze_bytes(data: bytes, image_name: str = "upload") -> Dict:
    return analyze_tensor(to_pixels(data), image_name)


def analyze_path(path: str, image_name: Optional[str] = None) -> Dict:
    return analyze_tensor(to_pixels(path), image_name or path)


def make_attack(pix: torch.Tensor, attack: str, eps: float, label: Optional[int] = None) -> torch.Tensor:
    """Simulator: craft an adversarial version of ``pix`` against the primary model.

    The label used to craft the attack is the true label when known (sample
    filenames), otherwise the model's own clean prediction.  It is used only to
    *generate* the perturbation, never by the detector.
    """
    from aamf import attacks

    m = pipeline().control.primary
    with torch.no_grad():
        y = label if label is not None else int(m(attacks.normalize(pix)).argmax(1))
    y = torch.tensor([y])
    if attack == "fgsm":
        return attacks.fgsm(m, pix, y, eps)
    if attack == "pgd":
        return attacks.pgd(m, pix, y, eps, steps=10, generator=torch.Generator().manual_seed(0))
    if attack == "deepfool":
        return attacks.deepfool(m, pix)
    raise ValueError(f"unknown attack {attack}; choose from {ATTACKS}")


def make_drift(pix: torch.Tensor, kind: str = "colour", strength: float = 0.7, severity: int = 3) -> torch.Tensor:
    from aamf.attacks import corrupt

    if kind == "colour":
        return colour_shift(pix, strength)
    return corrupt(pix, kind, severity)


def simulate_attack(data: bytes, attack: str = "pgd", eps: float = 8 / 255, image_name: str = "upload") -> Dict:
    pix = to_pixels(data)
    adv = make_attack(pix, attack, eps, _label_from_name(image_name))
    out = analyze_tensor(adv, f"{image_name} [{attack.upper()}]", source=f"simulator:{attack}")
    out["simulator"] = {"attack": attack, "eps_255": round(eps * 255, 2),
                        "linf_255": round(float((adv - pix).abs().max()) * 255, 2),
                        "l2": round(float((adv - pix).norm()), 4),
                        "note": "ground truth for display only; not available to the detector"}
    return out


def simulate_fgsm(data: bytes, image_name: str = "fgsm", eps: float = 8 / 255) -> Dict:
    """Backwards-compatible name; now a *real* one-step FGSM through the real pipeline."""
    return simulate_attack(data, "fgsm", eps, image_name)


def simulate_drift(data: bytes, image_name: str = "drift", strength: float = 0.7, kind: str = "colour",
                   severity: int = 3) -> Dict:
    pix = make_drift(to_pixels(data), kind, strength, severity)
    return analyze_tensor(pix, f"{image_name} [drift:{kind}]", source=f"simulator:drift:{kind}")


_SLIM = ("pred_id", "image_name", "class_name", "primary_class", "confidence", "primary_confidence",
         "served_by", "fallback_class", "severity", "decision", "action", "fused_score", "thresholds",
         "indicators_norm", "reason", "quarantined", "latency_ms", "drift_state", "probs", "simulator")


def compare_bytes(data: bytes, name: str = "sample", attack: str = "pgd", eps: float = 8 / 255) -> Dict:
    """Clean vs attacked vs drifted versions of the same image, each through the live pipeline."""
    pix = to_pixels(data)
    adv = make_attack(pix, attack, eps, _label_from_name(name))
    dr = make_drift(pix, "colour", 0.85)
    res = {
        "clean": analyze_tensor(pix, name),
        "attack": analyze_tensor(adv, f"{name} [{attack.upper()}]", source=f"simulator:{attack}"),
        "drift": analyze_tensor(dr, f"{name} [drift]", source="simulator:drift:colour"),
    }
    imgs = {"clean": pix, "attack": adv, "drift": dr}
    out = {k: {**{f: v.get(f) for f in _SLIM}, "image": pixels_to_data_url(imgs[k])} for k, v in res.items()}
    out["fgsm"] = out["attack"]  # old web UI key
    out["truth"] = CIFAR_CLASSES[_label_from_name(name)] if _label_from_name(name) is not None else None
    return out


def probe_accuracy() -> Dict:
    """Accuracy of the primary on the 20 shipped sample tiles (display only)."""
    m = pipeline().control.primary
    from aamf.attacks import normalize

    rows, correct = [], 0
    for p in sorted(SAMPLE_DIR.glob("*.png")):
        truth = p.stem.rsplit("_", 1)[0]
        with torch.no_grad():
            probs = m(normalize(to_pixels(p.read_bytes()))).softmax(1)[0]
        pred = CIFAR_CLASSES[int(probs.argmax())]
        correct += int(pred == truth)
        rows.append({"file": p.name, "truth": truth, "pred": pred, "ok": pred == truth,
                     "confidence": round(float(probs.max()), 3)})
    return {"n": len(rows), "correct": correct, "accuracy": round(correct / max(len(rows), 1), 4), "items": rows}


def _stream_source(n: int, seed: int):
    """Unlabelled-at-serving images for the live demo: CIFAR-10 eval split if present, else the 20 samples."""
    import numpy as np

    try:
        from aamf.config import CIFAR_DIR
        from aamf.data import get_split, load_cifar10, pixels

        load_cifar10.cache_clear() if not (CIFAR_DIR / "test_batch.bin").exists() else None
        x, y = get_split("eval")
        idx = np.random.default_rng(seed).choice(len(x), n, replace=False)
        return pixels(x[idx]), y[idx], "cifar10-eval"
    except Exception:
        files = sorted(SAMPLE_DIR.glob("*.png"))
        pix = torch.cat([to_pixels(f.read_bytes()) for f in files])
        y = np.array([_label_from_name(f.name) for f in files])
        idx = np.random.default_rng(seed).integers(0, len(files), n)
        return pix[idx], y[idx], "samples"


def stream(kind: str = "clean", n: int = 64, attack: str = "pgd", eps: float = 8 / 255, drift_kind: str = "colour",
           severity: int = 3, strength: float = 0.7, adv_fraction: float = 0.1, seed: int = 0) -> Dict:
    """Push a batch of simulated traffic through the live pipeline and summarise what the monitor did.

    kind: clean | attack | drift | mixed (drift + adv_fraction attacked).  Ground truth is used
    only for this summary, never by the monitor.
    """
    import numpy as np

    if kind not in ("clean", "attack", "drift", "mixed"):
        raise ValueError("kind must be clean|attack|drift|mixed")
    if not 1 <= n <= 1000:
        raise ValueError("n must be in [1, 1000]")
    pix, y, src = _stream_source(n, seed)
    is_adv = np.zeros(n, bool)
    if kind in ("drift", "mixed"):
        pix = make_drift(pix, drift_kind, strength, severity)
    if kind == "attack":
        is_adv[:] = True
    elif kind == "mixed":
        is_adv[np.random.default_rng(seed + 1).random(n) < adv_fraction] = True
    if is_adv.any():
        from aamf import attacks

        m = pipeline().control.primary
        sel = np.nonzero(is_adv)[0]
        yt = torch.from_numpy(y[sel])
        sub = pix[sel]
        if attack == "fgsm":
            adv = attacks.fgsm(m, sub, yt, eps)
        elif attack == "pgd":
            adv = attacks.pgd(m, sub, yt, eps, steps=10, generator=torch.Generator().manual_seed(seed))
        else:
            adv = attacks.deepfool(m, sub)
        pix = pix.clone()
        pix[sel] = adv
    sev, served, correct, events = {}, {}, 0, []
    flagged_adv = flagged_clean = 0
    for i in range(n):
        tag = f"stream:{kind}" + (f":{attack}" if is_adv[i] else "")
        r = analyze_tensor(pix[i:i + 1], f"{src}#{i}", source=tag)
        sev[r["severity"]] = sev.get(r["severity"], 0) + 1
        served[r["served_by"]] = served.get(r["served_by"], 0) + 1
        correct += int(r["class_id"] is not None and r["class_id"] == int(y[i]))
        flag = r["severity"] in ("MEDIUM", "HIGH")
        flagged_adv += int(flag and is_adv[i])
        flagged_clean += int(flag and not is_adv[i])
        events += [e["kind"] for e in r["system_events"]]
    return {"kind": kind, "n": n, "source": src, "n_adversarial": int(is_adv.sum()),
            "severity_counts": sev, "served_by": served, "served_accuracy": round(correct / n, 4),
            "adv_flagged": flagged_adv, "non_adv_flagged": flagged_clean,
            "drift_state": pipeline().drift.state, "system_events": events}
