# Final report material (end-semester, TIET template chapters)

Draft text for the chapters that change since the mid-semester report. Every number
is taken from `docs/RESULTS.md` (generated from `results/final/`); re-check against that
file after any re-run. Figures are in `results/final/figures/`. Keep the mid-sem
framing: the contribution is **integration and empirical evaluation**, not a new
attack, test or detector.

---

## Abstract (≈250 words)

Machine-learning models deployed in the open world fail in two distinct ways: the input
population drifts away from the training distribution, and individual inputs are perturbed
to be misclassified with high confidence. Monitoring platforms address the first and
ignore the second; adversarial-detection research addresses the second offline. This
project presents the Adversarial-Aware Monitoring Framework (AAMF), a monitoring layer
around a deployed CIFAR-10 ResNet-20 that, from a single forward pass per inference,
computes per-sample anomaly indicators and window-level drift statistics, fuses the
per-sample evidence into a score calibrated on clean data only, and maps both to a
graded response: serve, annotate, flag, or withhold the prediction and serve a fallback
classifier. Sustained drift queues a retraining request for human approval; the request
is blocked when the drifting traffic also contains an elevated share of suspicious inputs.
On 4,000 held-out lossless test images the clean-calibrated operating point realises a
5.1 % false-positive rate (target 5 %). At that point the deployed detector (feature
squeezing + class-conditional Mahalanobis, Fisher fusion) detects 99.9 % of successful
PGD-10 examples at ε = 8/255 (mid-semester detector: 70 %) and 23–42 % of FGSM examples
(previously 0 %), but only 11.5 % of DeepFool examples, an attack family held out from
all design decisions. Drift from the project's own colour-shift transform, undetectable at
mid-semester, is detected in every run at a 128-sample window with no false alarms on clean
windows. A detector-aware white-box attacker evades the monitor almost completely, which
bounds every detection claim to non-adaptive attackers.

## 1.7 / 5.7 Validation of objectives

| Objective | Evidence (final) |
|---|---|
| O1 real-time monitoring | single-pass instrumentation (`aamf/pipeline.py`); latency in RESULTS §8; every inference persisted with config hash |
| O2 detect drift & adversarial inputs | RESULTS §2–§5 (detection at fixed FPR, controls, ablation, drift windows) |
| O3 dashboard | 7-page Streamlit console reading only the API/result files; KPIs verified equal to stream ground truth |
| O4 automated response | 4-level policy, withhold + fallback (served accuracy under PGD@8: 77.8 % vs 0 %), retrain request/block, alert lifecycle |

## 3.2 Methodology changes since mid-semester (summarise in prose)

1. **Data**: lossless CIFAR-10; fixed splits — reference (10k train), calib A/B (2.5k + 2.5k test, clean only),
   dev (1k test, design choices), eval (4k test, all reported numbers). `docs/DECISIONS.md` D1–D2.
2. **Indicators** (9): MSP, entropy, logit margin, energy, feature-squeezing (5-bit + 2×2 median, max L1),
   class-conditional Mahalanobis (tied covariance), global Mahalanobis (mid-sem), kNN cosine distance,
   embedding-noise instability (honest MC-dropout surrogate — ResNet-20 has no dropout).
3. **Calibration**: per-indicator empirical CDF on calib-A; fused-score thresholds as clean quantiles on calib-B
   at 20 / 5 / 1 % → LOW / MEDIUM / HIGH. No adversarial data anywhere in calibration (checked by test).
4. **Fusion**: max, mean and Fisher (−2 Σ log p) compared; selection on dev with FGSM/PGD only.
5. **Drift**: KS per feature + Benjamini–Hochberg, χ² on predicted classes, PSI vs its clean-window 99th
   percentile; reference = clean test data; 2 consecutive windows = sustained. Explain why fixed PSI bands fail at
   small windows (clean mean PSI 1.55 at W = 16).
6. **Response**: Table 13 implemented literally (see README table); flagged inputs excluded from drift windows.
7. **Fallback**: SmallCNN trained with noise augmentation (84.3 % clean accuracy).
8. **Evaluation**: unseen family (DeepFool), 7 corruptions × 3 severities, drift sweep (6 windows × 34 streams × 3 reps),
   mixed streams, adaptive white-box attack (CE and Carlini–Wagner hinge objectives), latency.

## 5.4 Testing (template section)

* **Plan/strategy**: unit tests per module, integration tests of the full inference → response → persistence path,
  API tests, and *integrity guards* that encode the mid-semester audit findings.
* **Test cases** (51, `tests/`): config validation (8); calibrator / fusion / squeezers / BH (5); drift tests incl.
  vectorised KS equals SciPy (6); policy ladder, escalation, retrain request/block (5); pipeline integration — clean
  served, PGD withheld + fallback + alert + persisted, one alert per MEDIUM/HIGH, model checksum unchanged, detector
  failure → degraded mode, invalid inputs rejected, flagged inputs excluded from drift, sustained drift → retrain
  request (8); model loading incl. missing/corrupt checkpoint and missing fallback → abstain (4); API incl. bad uploads,
  path traversal, operator cannot set detector threshold (6); integrity — no attack import in calibration/decision code,
  no oracle in runtime, FGSM single step, PGD bounded, splits disjoint, single primary forward pass (5+).
* **Results**: `python -m pytest -q tests` → 51 passed. Dashboard verified with Streamlit AppTest (all pages, no
  exceptions; KPIs equal ground truth of a 250-sample stream).

## 5.5 Results and discussion — talking points

* **Calibration holds out of sample** (5.08 % / 1.00 % realised): the operating point is a property of clean data,
  not tuned on attacks (answers Gap 4).
* **Confidence-type signals are inverted under PGD** (MSP/entropy/margin/energy AUROC ≈ 0.00–0.04): direct evidence
  for Gap 3 on 1,000 images, replacing the n = 20 mid-sem observation.
* **No single indicator covers all families**: Mahalanobis catches PGD (AUROC 0.999) but not DeepFool (0.78);
  margin catches DeepFool (1.000) but is inverted for PGD. This is the empirical case for multi-view monitoring the
  mid-sem report argued for; the deployed rule, chosen on FGSM/PGD, under-weights the DeepFool view (11.5 %).
  Post-hoc, `squeeze + maha + margin` would fix it — reported as a recommendation, not as a result.
* **FGSM stays hard** (23–42 %): single-step perturbations leave the embedding near its class cluster.
* **Controls**: mild corruptions are flagged at ≈ the clean rate; severe corruptions (accuracy < 30 %) are flagged
  often. The per-sample path is a reliability detector, not an adversarial-only one; cause attribution comes from the
  window path (sustained drift) and the policy.
* **Drift**: the final drift path detects the mid-sem colour shift at W = 128 in every run (delay 256 samples) with
  zero clean false alarms at W = 64–512; the mid-sem statistic never detected it at W ≥ 64. Mild brightness needs
  W = 512 — and barely affects accuracy (benign drift).
* **Mixed**: drift raises the clean per-sample flag rate (contrast@3: 21 %), i.e. the detector decalibrates under drift
  (Gap 1, now measured). Attacks inside drifting traffic are still withheld (≥ 99.5 % for PGD), drift is still detected,
  and retraining is blocked. With FGSM the attack is mostly unseen, so retraining is requested — a limitation.
  Including flagged inputs in drift windows lets attacks alone trigger "drift" — the exclusion rule matters.
* **Adaptive**: the CE-based adaptive attack trades away its own success; the Carlini–Wagner hinge attack keeps
  ≈ 99 % success and evades the detector almost entirely. All detection numbers are upper bounds for non-adaptive
  attackers (assumption A6), as the literature predicts [30]–[32].
* **Overhead** (batch 1, 1 thread): bare inference 1.73 ms; deployed monitor 6.32 ms (×3.7), almost all from the two
  feature-squeezing passes; without squeezing 2.26 ms (×1.31, meets NFR-P1); selective squeezing under the max rule
  2.57 ms median (×1.49) — the price is that selective execution is only exact for the max rule.
* **Fallback**: 84.3 % clean accuracy (primary 92.0 %); on attacks crafted against the primary it keeps 74–83 %
  (transfer), e.g. 78.4 % under PGD@8 where the primary has 0 %. Not adversarially trained; an attacker who targets
  the fallback too is out of scope.
* **Response value**: withholding + fallback turns 0 % served accuracy under PGD@8 into 77.8 %, at a cost of 1 % of
  clean traffic being served by the weaker fallback (clean served accuracy 91.75 % vs 92.0 %).

## 6.1 Conclusions (draft)

AAMF shows that per-sample adversarial detection and window-level drift detection can share one instrumentation
path, one clean-only calibration discipline and one response policy, and that the combination supports decisions a
single path cannot make: withhold an attacked input without retraining, request retraining for benign drift, and refuse
to retrain when drift and attack co-occur. It does not show robustness: the detector is blind to most FGSM inputs, to a
held-out attack family unless a complementary indicator is included, and to an adaptive attacker.

## 6.4 Future work

1. Validate `squeeze + maha + margin` on a further held-out family (C&W-L2, AutoAttack) before deploying it.
2. Adaptive robustness: randomised/ensemble detectors, detector-in-the-loop adversarial training, or abstention
   certificates; evaluate with EOT/BPDA-aware attacks.
3. Re-calibrate per-sample thresholds during sustained benign drift (labelled audit sample) to stop decalibration.
4. Second architecture / dataset; asynchronous squeezing for latency; authentication and retention for the dashboard.

## 7.1 Challenges faced (examples)

Dataset host blocked → recovered lossless binaries and verified them via the checkpoint's published accuracy;
discovering and removing the demo oracle; PSI bias at small windows; CPU-only compute budget.
