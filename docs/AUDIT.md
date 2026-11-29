# Repository audit: mid-semester prototype vs report (2026-11-29)

Baseline = commit `cc866d7` on `main` (code exactly as at mid-sem). Status after the
final-evaluation branch in the last column.

## Findings that affected correctness

| ID | Finding (mid-sem code) | Evidence | Status |
|---|---|---|---|
| F1 | `runtime.simulate_fgsm` compared the attacked prediction with the clean prediction and, if they differed, set `adv_score = max(score, 0.84)` and ADVERSARIAL. Ground truth leaked into the decision. | All 19 ADVERSARIAL rows in `data/midsem_aamf.db` have `adv_score` exactly 0.84 with reason "PGD flipped …". | Removed; `tests/test_integrity.py` guards it. |
| F2 | Live "FGSM" was a 7-step iterative attack, no random start, on the model's own label. | `runtime.fgsm` (mid-sem). | Real FGSM/PGD/DeepFool in `aamf/attacks.py`; FGSM single-step is tested. |
| F3 | "PSI" was 0.35 × RMS z-score of the window mean on 16 dims; real `psi_1d` unused; Benjamini–Hochberg not implemented; KS computed but unused. | `detectors.mean_psi`. | `aamf/drift.py`; legacy kept in `aamf/legacy.py`. |
| F4 | No calibration: `adv_th = 0.80` constant, editable by operators. | `config.DEFAULT_THRESHOLDS`. | Thresholds are clean-data quantiles; not editable. |
| F5 | Mahalanobis was one class-agnostic Gaussian fitted on *training* embeddings; "held-out" FPR came from the same training pool. | `upgrade_resnet20.py`, `results/run_eval.py`. | Class-conditional (`maha`); FPR measured on held-out test images. |
| F6 | Adversarial and drifted inputs shared the drift window. | `runtime.analyze_tensor`. | Suspicious inputs excluded (D8). |
| F7 | Two full forward passes per request (logits, then embedding) + one for squeezing. | `runtime._forward`. | Single pass + 2 squeeze passes. |
| F8 | No NORMAL/LOW/MEDIUM/HIGH policy, no fallback, no retrain queue (escalate only changed a status). | `fuse_decision`, `db.update_alert`. | `policy.py`, `control.py`, `retrain_request` table. |
| F9 | MC-dropout absent (ResNet-20 has no dropout); median squeezing absent; corruptions absent. | `aamf/`. | Instability surrogate (named honestly), 2×2 median, 7 corruptions. |
| F10 | No tests; `seed_traffic.py` hard-codes `/home/user/...`; `streamlit`/`requests` missing from requirements; `web/assets/app.js` unused duplicate; config changes not logged. | — | 51 tests; requirements fixed; `config_event` table. |
| F11 | `train_and_baseline.py`, `train_demo.py`, `train_official_cifar.py` train SmallCNN and **overwrite** `models/cifar10_cnn.pt`/`baseline.npz`; `upgrade_resnet20.py` evaluates an *untrained* ResNet-20 (weights never loaded). | Source. | Kept for history but marked legacy in their docstrings — do not run. |

## Report claims that could not be reproduced from the repository

`run_all.py`, `qc_audit.py` and its "53-check audit", `results/jpeg_sensitivity.json`, the
28-condition evaluation, the 13-configuration ablation, the 540-input replay ("78 quarantined",
"271/271 alerts"), the 5,000-image profiler, D3's 3.99 vs 1.07 ms, R1's "6.12 % realised vs 5 %
target", D4's "drift signalled 2 windows after onset, 0 false alarms in 14 windows" (contradicted
by Table 18), "five indicators implemented" (D6; three were). The final report should use only
`results/final/`.

## What was verified as working at mid-sem

ResNet-20, 272,474 parameters, 64-d embedding; shared preprocessing; SQLite store with one
alert per non-NORMAL decision (35/35 in the shipped DB); FastAPI + web UI + Streamlit shell;
`results/run_eval.py` numbers (n = 20).

## Correction to a mid-sem caveat

The report attributed a ~20-point accuracy gap to JPEG-mirrored data. On the original lossless
test set the shipped checkpoint scores **0.9212** (10,000 images, `results/final/model_eval` in
`detection.json` → `clean`), so the published accuracy is now independently measured.
