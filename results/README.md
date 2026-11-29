# AAMF Verified Results (Mid-Semester Correction)

Generated 2026-08-21 while checking the mid-semester report against the actual project code.

## Why this folder exists

The submitted report (`midesem final report FIXED A4.pdf`, Section 5.1.1) cites result
files — `evaluation.csv`, `ablation.csv`, `calibration.json`, `model_eval.json`,
`drift_summary.json`, `seed_summary.json` — that did not exist anywhere in the project,
and describes an evaluation (thousands of images per condition, a 13-configuration
indicator ablation, a 200-sample drift window, MC-dropout as a fifth indicator) that no
script in the repository actually performs. See the correction document delivered
alongside this folder for the full comparison.

This folder contains a *real* re-run, using:
- the project's actual checkpoint (`models/cifar10_cnn.pt`, ResNet-20, val_acc 0.9212 as shipped)
- the project's actual clean baseline (`models/baseline.npz`, 2,500 genuine CIFAR-10 embeddings)
- the project's actual detector code (`aamf/detectors.py`, `aamf/model.py`, `aamf/preprocess.py`, copied in unmodified)
- the 20 real labelled CIFAR-10 thumbnails shipped in `data/samples/`

## Honest scope

- **Calibration / false-positive rate** (`calibration.json`) uses n=2,000 / n=500 real
  embeddings — a legitimate sample size.
- **Attack and drift numbers** (`evaluation.json`, `drift_summary.json`, and the probe
  rows in `model_eval.json`) are n=20 — the only labelled images available in this
  environment, since the CIFAR-10 dataset servers were not reachable here either (the
  same limitation the original report describes). These numbers are directionally real
  and reproducible, but n=20 is a small sample — say so if you cite them, and re-run with
  more images if you can get a larger labelled set before final submission.
- The detector threshold used throughout (`adv_th = 0.80`) is the literal constant
  shipped in `aamf/config.py`, not a value calibrated to a target false-positive rate —
  the code does not currently implement a calibration procedure.
- Only three of the "five indicators" described in the report are actually computed by
  the shipped code: confidence/entropy (from the softmax), the Mahalanobis embedding
  distance (`adv_score`), and feature-squeezing disagreement (`squeeze_delta`). MC-dropout
  is not implemented anywhere in `aamf/`, and the model is run in `.eval()` mode, so even
  the dropout layer that exists in `SmallCNN` (unused — the deployed arch is ResNet-20,
  which has no dropout layer at all) would be inactive.

## Reproduce

```
pip install torch torchvision numpy scipy pillow pandas
python run_eval.py
```

Runs in under a minute on CPU. Writes `model_eval.json`, `calibration.json`,
`evaluation.json`, `drift_summary.json` into this folder.
