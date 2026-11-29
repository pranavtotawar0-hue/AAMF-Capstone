#!/usr/bin/env python3
"""
Real, honest evaluation of the AAMF prototype, run on 2026-08-21 as part of
report verification. Uses the project's OWN model checkpoint, its OWN
Mahalanobis detector (aamf/detectors.py), and its OWN clean baseline
(models/baseline.npz, n=2500 real CIFAR-10 training embeddings).

Adversarial examples are generated fresh here with textbook FGSM and PGD
implementations (the shipped aamf/runtime.py::fgsm() is actually an
iterative method mislabeled "fgsm" - noted separately, not reused here so
the FGSM/PGD distinction in the report is genuine).

Data: the only labelled images available in this environment are the 20
CIFAR-10 test thumbnails already shipped in data/samples/ (2 per class).
No larger CIFAR-10 split could be downloaded (network to the CIFAR-10
mirrors is blocked in this environment, same limitation the report itself
notes). All "under attack" and "TPR" numbers below are therefore n=20 and
explicitly reported as such - not padded or extrapolated to n=2000.

The clean-side calibration numbers (accuracy is not applicable here, but
false-positive-rate calibration) use the real 2500-embedding baseline
file, held out 500/2000, which is a legitimate large-n clean sample.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from aamf.config import CIFAR_CLASSES, CIFAR_MEAN, CIFAR_STD
from aamf.detectors import Baseline, mahalanobis
from aamf.model import build_model, softmax_stats
from aamf.preprocess import denormalize, feature_squeeze, to_tensor

RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

MEAN = torch.tensor(CIFAR_MEAN).view(1, 3, 1, 1)
STD = torch.tensor(CIFAR_STD).view(1, 3, 1, 1)
ADV_TH = 0.80  # the real, shipped decision threshold from aamf/config.py DEFAULT_THRESHOLDS


def load_samples():
    files = sorted((ROOT / "data" / "samples").glob("*.png"))
    items = []
    for p in files:
        truth = p.stem.rsplit("_", 1)[0]
        items.append((p, truth))
    return items


def forward(model, x):
    with torch.no_grad():
        logits = model(x)
        emb = model.embed(x)
        probs, pred, conf, entropy = softmax_stats(logits)
    return logits, emb, probs, pred, conf, entropy


def fgsm_attack(model, x, y, eps):
    """Textbook one-step FGSM in pixel space, eps as an intensity in [0,1]."""
    pix = denormalize(x).clone().detach().requires_grad_(True)
    norm = (pix - MEAN) / STD
    logits = model(norm)
    loss = F.cross_entropy(logits, y)
    loss.backward()
    adv_pix = (pix + eps * pix.grad.sign()).clamp(0, 1).detach()
    return (adv_pix - MEAN) / STD


def pgd_attack(model, x, y, eps, alpha=None, steps=10):
    """Textbook multi-step PGD (L-infinity), random start, project each step."""
    if alpha is None:
        alpha = eps / 4
    pix0 = denormalize(x).detach()
    delta = (torch.empty_like(pix0).uniform_(-eps, eps)).detach()
    pix = (pix0 + delta).clamp(0, 1).detach()
    for _ in range(steps):
        pix.requires_grad_(True)
        norm = (pix - MEAN) / STD
        logits = model(norm)
        loss = F.cross_entropy(logits, y)
        grad = torch.autograd.grad(loss, pix)[0]
        pix = pix.detach() + alpha * grad.sign()
        pix = torch.max(torch.min(pix, pix0 + eps), pix0 - eps).clamp(0, 1)
    return (pix.detach() - MEAN) / STD


def detector_score(baseline: Baseline, emb_np):
    return baseline.maha_score(emb_np)


def main():
    ckpt = torch.load(ROOT / "models" / "cifar10_cnn.pt", map_location="cpu", weights_only=False)
    model = build_model(ckpt.get("arch", "resnet20"), state_dict=ckpt.get("state_dict"))
    model.eval()
    baseline = Baseline(ROOT / "models" / "baseline.npz")

    items = load_samples()
    class_to_idx = {c: i for i, c in enumerate(CIFAR_CLASSES)}

    # ---------- 0. Model sanity / parameter count ----------
    n_params_all = sum(p.numel() for p in model.state_dict().values())
    n_params_nobn = sum(
        v.numel() for k, v in model.state_dict().items()
        if "running" not in k and "num_batches_tracked" not in k
    )

    # ---------- 1. Calibration: FPR at ADV_TH=0.80 on real clean embeddings ----------
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(baseline.embeddings))
    calib_idx, heldout_idx = idx[:2000], idx[2000:]
    calib_scores = np.array([baseline.maha_score(baseline.embeddings[i]) for i in calib_idx])
    heldout_scores = np.array([baseline.maha_score(baseline.embeddings[i]) for i in heldout_idx])
    fpr_calib = float((calib_scores >= ADV_TH).mean())
    fpr_heldout = float((heldout_scores >= ADV_TH).mean())

    calibration = {
        "note": "Real calibration using the project's own models/baseline.npz "
                "(n=2500 genuine CIFAR-10-train embeddings from this checkpoint). "
                "Threshold 0.80 is the shipped DEFAULT_THRESHOLDS['adv_th'] in "
                "aamf/config.py -- it is a fixed constant in the code, not fit "
                "by a calibration procedure, so this reports the FPR IT PRODUCES "
                "rather than a threshold chosen to hit a target FPR.",
        "adv_threshold": ADV_TH,
        "n_calib": int(len(calib_idx)),
        "n_heldout": int(len(heldout_idx)),
        "fpr_calib": round(fpr_calib, 4),
        "fpr_heldout": round(fpr_heldout, 4),
        "calib_score_mean": round(float(calib_scores.mean()), 4),
        "calib_score_p95": round(float(np.percentile(calib_scores, 95)), 4),
        "heldout_score_mean": round(float(heldout_scores.mean()), 4),
    }

    # ---------- 2. Clean probe accuracy on the 20 labelled thumbnails ----------
    clean_rows = []
    for p, truth in items:
        x = to_tensor(str(p))
        t0 = time.perf_counter()
        logits, emb, probs, pred, conf, entropy = forward(model, x)
        latency = (time.perf_counter() - t0) * 1000
        emb_np = emb.numpy().reshape(-1)
        score = detector_score(baseline, emb_np)
        pred_name = CIFAR_CLASSES[int(pred.item())]
        clean_rows.append({
            "file": p.name, "truth": truth, "pred": pred_name,
            "correct": pred_name == truth,
            "confidence": round(float(conf.item()), 4),
            "entropy": round(float(entropy.item()), 4),
            "adv_score": round(float(score), 4),
            "flagged_adversarial": bool(score >= ADV_TH),
            "latency_ms": round(latency, 3),
        })
    clean_acc = sum(r["correct"] for r in clean_rows) / len(clean_rows)
    clean_mean_conf = float(np.mean([r["confidence"] for r in clean_rows]))
    clean_fp_rate = float(np.mean([r["flagged_adversarial"] for r in clean_rows]))
    clean_mean_latency = float(np.mean([r["latency_ms"] for r in clean_rows]))

    model_eval = {
        "checkpoint_arch": ckpt.get("arch"),
        "checkpoint_source": ckpt.get("source"),
        "checkpoint_reported_val_acc": ckpt.get("val_acc"),
        "n_params_total_state_dict": int(n_params_all),
        "n_params_excl_bn_running_stats": int(n_params_nobn),
        "embedding_dim": int(baseline.embeddings.shape[1]),
        "probe_set": "data/samples (20 real CIFAR-10 test thumbnails shipped with the project, 2 per class)",
        "probe_accuracy": round(clean_acc, 4),
        "probe_mean_confidence": round(clean_mean_conf, 4),
        "probe_mean_latency_ms": round(clean_mean_latency, 4),
        "probe_false_positive_rate_at_adv_th_0.80": round(clean_fp_rate, 4),
        "rows": clean_rows,
    }

    # ---------- 3. Attacks: FGSM (1-step) and PGD-10, across epsilon budgets ----------
    eps_list = [1 / 255, 2 / 255, 4 / 255, 8 / 255, 16 / 255]
    conditions = []
    for attack_name, attack_fn in [("FGSM", fgsm_attack), ("PGD-10", pgd_attack)]:
        for eps in eps_list:
            n = 0
            n_correct = 0
            n_flip = 0
            confs, entropies, scores, squeezes, latencies = [], [], [], [], []
            n_flagged = 0
            for p, truth in items:
                x = to_tensor(str(p))
                y = torch.tensor([class_to_idx[truth]])
                clean_logits, _, _, clean_pred, _, _ = forward(model, x)
                if attack_name == "FGSM":
                    x_adv = fgsm_attack(model, x, y, eps)
                else:
                    x_adv = pgd_attack(model, x, y, eps, steps=10)
                t0 = time.perf_counter()
                logits, emb, probs, pred, conf, entropy = forward(model, x_adv)
                latency = (time.perf_counter() - t0) * 1000
                emb_np = emb.numpy().reshape(-1)
                score = detector_score(baseline, emb_np)
                probs_sq = F.softmax(model(feature_squeeze(x_adv)), dim=1)
                squeeze_delta = float(0.5 * (probs - probs_sq).abs().sum().item())

                n += 1
                is_correct = int(pred.item()) == class_to_idx[truth]
                n_correct += int(is_correct)
                n_flip += int(int(pred.item()) != int(clean_pred.item()))
                flagged = score >= ADV_TH
                n_flagged += int(flagged)
                confs.append(float(conf.item()))
                entropies.append(float(entropy.item()))
                scores.append(float(score))
                squeezes.append(squeeze_delta)
                latencies.append(latency)

            conditions.append({
                "attack": attack_name,
                "eps_255": round(eps * 255, 3),
                "n": n,
                "model_accuracy": round(n_correct / n, 4),
                "attack_success_rate": round(n_flip / n, 4),
                "mean_confidence": round(float(np.mean(confs)), 4),
                "mean_entropy": round(float(np.mean(entropies)), 4),
                "mean_adv_score": round(float(np.mean(scores)), 4),
                "mean_squeeze_delta": round(float(np.mean(squeezes)), 4),
                "detector_tpr_at_adv_th_0.80": round(n_flagged / n, 4),
                "mean_latency_ms": round(float(np.mean(latencies)), 4),
            })

    # ---------- 4. Non-adversarial controls: Gaussian pixel noise, matched budgets ----------
    controls = []
    torch.manual_seed(0)
    for sigma in [1 / 255, 8 / 255, 16 / 255]:
        n = 0
        n_correct = 0
        confs, scores = [], []
        n_flagged = 0
        for p, truth in items:
            x = to_tensor(str(p))
            pix = denormalize(x)
            noisy_pix = (pix + torch.randn_like(pix) * sigma).clamp(0, 1)
            x_noisy = (noisy_pix - MEAN) / STD
            logits, emb, probs, pred, conf, entropy = forward(model, x_noisy)
            emb_np = emb.numpy().reshape(-1)
            score = detector_score(baseline, emb_np)
            n += 1
            n_correct += int(int(pred.item()) == class_to_idx[truth])
            n_flagged += int(score >= ADV_TH)
            confs.append(float(conf.item()))
            scores.append(float(score))
        controls.append({
            "condition": "Gaussian noise",
            "sigma_255": round(sigma * 255, 3),
            "n": n,
            "model_accuracy": round(n_correct / n, 4),
            "mean_confidence": round(float(np.mean(confs)), 4),
            "mean_adv_score": round(float(np.mean(scores)), 4),
            "detector_flag_rate_at_adv_th_0.80": round(n_flagged / n, 4),
        })

    evaluation = {"adversarial_conditions": conditions, "non_adversarial_controls": controls}

    # ---------- 5. Drift: push real baseline embeddings, then drifted embeddings ----------
    from aamf.detectors import DriftWindow, mean_psi
    from aamf.preprocess import apply_drift

    window = DriftWindow(size=16)
    # warm with genuine clean embeddings (held-out slice, distinct from calibration)
    warm_idx = heldout_idx[:16]
    for i in warm_idx:
        window.push(baseline.embeddings[i])

    drift_trace = []
    # 8 more clean windows (control) then switch to drifted inputs generated from
    # the real sample images via the project's own apply_drift()
    clean_pool = list(heldout_idx[16:16 + 16 * 8])
    ptr = 0
    for w in range(8):
        for _ in range(16):
            window.push(baseline.embeddings[clean_pool[ptr]])
            ptr += 1
        psi = mean_psi(baseline.embeddings, window.matrix())
        drift_trace.append({"window": w, "regime": "clean (control)", "psi": round(psi, 4)})

    # onset: replace subsequent windows with real drifted images (repeat 20 samples to fill windows)
    drift_imgs = (items * 5)[:16 * 6]
    for w in range(6):
        for k in range(16):
            p, _ = drift_imgs[w * 16 + k]
            x = to_tensor(str(p))
            x_drift = apply_drift(x, strength=0.55)
            with torch.no_grad():
                emb = model.embed(x_drift).numpy().reshape(-1)
            window.push(emb)
        psi = mean_psi(baseline.embeddings, window.matrix())
        drift_trace.append({"window": 8 + w, "regime": "drifted (apply_drift, strength=0.55)", "psi": round(psi, 4)})

    drift_summary = {
        "note": "Real drift trace: PSI-analog computed by the project's own "
                "aamf.detectors.mean_psi over 16-sample windows (the shipped "
                "DEFAULT_THRESHOLDS['window_size']=16, not 200 as the original "
                "report claimed). Control windows use genuine held-out CIFAR-10 "
                "embeddings; drift windows apply the project's own apply_drift() "
                "colour/gamma perturbation to the 20 real sample images.",
        "psi_warn": 0.10,
        "psi_crit": 0.25,
        "window_size": 16,
        "trace": drift_trace,
    }

    # ---------- write result files (mirrors what the report cites) ----------
    (RESULTS / "model_eval.json").write_text(json.dumps(model_eval, indent=2))
    (RESULTS / "calibration.json").write_text(json.dumps(calibration, indent=2))
    (RESULTS / "evaluation.json").write_text(json.dumps(evaluation, indent=2))
    (RESULTS / "drift_summary.json").write_text(json.dumps(drift_summary, indent=2))

    print(json.dumps({
        "model_eval": model_eval["probe_accuracy"],
        "n_params_excl_bn": model_eval["n_params_excl_bn_running_stats"],
        "fpr_heldout": calibration["fpr_heldout"],
    }, indent=2))
    print("done")


if __name__ == "__main__":
    main()
