# AAMF — Adversarial-Aware Monitoring Framework (CPG 340, TIET)

A monitoring layer around a deployed CIFAR-10 ResNet-20 that, for every inference,
decides whether **this input** looks adversarial/unreliable and whether **the input
population** has drifted — and responds differently to each:

| Severity | Trigger | Action |
|---|---|---|
| NORMAL | nothing unusual | serve |
| LOW | borderline score, drift warning, or low confidence | serve + degradation annotation |
| MEDIUM | fused score above the 5 %-clean-FPR threshold | serve + reliability flag + alert |
| HIGH | above the 1 % threshold, or MEDIUM during sustained drift / in a cluster | **withhold primary, serve fallback model**, high alert |
| (window) | drift sustained for 2 windows | retraining **requested for human approval** — or **blocked** if suspicious inputs are elevated |

The framework detects and responds; it does not repair inputs or claim certified robustness.

## Live demo

**https://aamf-cpg340.streamlit.app/** runs the same pipeline, model, detectors and thresholds on Streamlit Community Cloud, in-process (`deploy/streamlit_app.py`). It was verified through its UI on 29 Nov 2026. The free tier sleeps when idle, so the first visit takes about a minute. Its event log resets whenever the app restarts.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python scripts/fetch_cifar10.py        # lossless CIFAR-10 (only needed for experiments / stream demo)

# terminal 1 – API (binds to localhost)
PYTHONPATH=. python -m uvicorn api.main:app --port 8000
# terminal 2 – operator dashboard
PYTHONPATH=. streamlit run dashboard/app.py          # http://localhost:8501
```

Windows PowerShell: `$env:PYTHONPATH="$PWD"` instead of `PYTHONPATH=.`.
Single process (no separate API, the mode the hosted demo uses): `AAMF_API=inprocess PYTHONPATH=. streamlit run dashboard/app.py`.
To stop, press Ctrl+C in each terminal. To reset the live data, use the sidebar: **Enable reset → Reset live data**.
The model, fallback, calibration and reference artefacts are committed under `models/`,
so the API and dashboard run without the dataset (the stream simulator then uses the 20 sample images).

**Demo path (≈3 min):** Live Inference → `dog_1.png`, mode `pgd`, ε 8 → HIGH, primary withheld,
fallback serves "dog" · Simulation Console → `drift` 384 → drift SUSTAINED + retraining request ·
`mixed` 256 → attacks withheld, retraining **blocked** · Alerts & Response → approve/reject request ·
Experiments → figures.

## Troubleshooting

| Symptom | Fix |
|---|---|
| Sidebar shows **API offline** | Start the API first, or use `AAMF_API=inprocess`. If the API runs on another port, set `AAMF_API=http://127.0.0.1:<port>` |
| `ModuleNotFoundError: aamf` | Run from the repository root with `PYTHONPATH=.` |
| Stream simulator says `samples` instead of `cifar10-eval` | Run `python scripts/fetch_cifar10.py`; it tries the official host and then a checksum-verified mirror |
| Port 8501 in use | `streamlit run dashboard/app.py --server.port 8502` |
| Hosted app slow on first open | Free-tier wake-up; wait about 1 minute |
| Docker | `Dockerfile` / `docker-compose.yml` are provided but **untested** |

## Final deliverables

| What | Where |
|---|---|
| Final report (TIET format, PDF + LaTeX source) | `deliverables/report/AAMF_CPG340_Final_Report.pdf`, source in `report/` (`report/PLACEHOLDERS.md` lists what the team must fill in) |
| Presentation, 18 slides with speaker notes | `deliverables/presentation/AAMF_CPG340_Presentation.pptx` (+ `.pdf`) |
| A3 landscape poster | `deliverables/poster/AAMF_CPG340_Poster_A3.pdf` (source `poster.html`) |
| Video script and recording plan | `deliverables/video/VIDEO_SCRIPT.md`; **each member records their own video** |
| UI evidence | `docs/screenshots/` (from `qa/ui_walkthrough.py`) |

## Reproduce every number

```bash
python experiments/run_all.py              # ~1.5–2 h on a 2-core CPU; add --skip-train to reuse the fallback
python -m pytest -q tests                  # 51 tests (unit + integration + API + integrity guards)
```

Outputs go to `results/final/` (JSON with seed, split hashes, model checksum; CSV tables;
`figures/*.png`). The mid-semester results remain in `results/*.json` for comparison.

## Layout

```
aamf/
  config.py      validated MonitorConfig (+ configs/aamf.json), config hash on every record
  data.py        lossless CIFAR-10 loader, fixed seeded splits (reference/calib/dev/eval)
  model.py       ResNet-20 (single-pass logits+embedding), SmallCNN fallback, safe checkpoint loading
  attacks.py     FGSM, PGD, DeepFool, adaptive PGD, noise + 7 common corruptions (simulator only)
  detectors.py   9 indicators, clean-only Calibrator, max/mean/Fisher fusion, differentiable surrogate
  drift.py       PSI on reference deciles, KS + Benjamini–Hochberg, χ² class prior, DriftMonitor
  policy.py      NORMAL/LOW/MEDIUM/HIGH ladder, retrain request/block logic
  control.py     IModelControl: primary + fallback, checksum (model never modified)
  pipeline.py    input → 1 forward pass → indicators → fusion → drift → policy → action → sink
  runtime.py     process-wide pipeline bound to SQLite; simulators (attack, drift, stream)
  db.py          SQLite schema (+ additive migration), SqliteSink, queries for the dashboard
  legacy.py      mid-semester detector code, unchanged, for comparison
api/main.py      FastAPI (validated inputs, attack/drift/stream simulators, alerts, retrain queue)
dashboard/app.py Streamlit operator console (7 pages)
web/             mid-semester single-page UI (served at / by the API; updated to the new fields)
experiments/     selection, detection, drift, mixed, adaptive, fallback+latency, figures, run_all
scripts/         fetch_cifar10, build_reference, train_fallback (+ mid-sem scripts, see docs/AUDIT.md)
tests/           pytest suite
docs/            AUDIT.md (mid-sem vs repo), DECISIONS.md, RESULTS.md, report material
```

## Key results (eval split; full tables in `docs/RESULTS.md`)

See `docs/RESULTS.md`. Every number there is produced by a script above and stored in `results/final/`.
