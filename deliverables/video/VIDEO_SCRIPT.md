# AAMF: video script and recording plan (CPG 340)

**The video has not been recorded.** Each team member records their own video (TIET guidelines, Section 2.0). This file gives the script, the shot list and the exact commands. The target length is 6–8 minutes.

**Before recording**
- Start the app locally (Section C, steps 1–3), or open https://aamf-cpg340.streamlit.app/ about a minute early. The free tier sleeps and takes about a minute to wake.
- Click **Enable reset → Reset live data** in the sidebar so the counters start at zero.
- Use a 1080p screen recorder (OBS, or the Windows Game Bar / macOS Cmd+Shift+5).

---

## A. Opening title card: on screen for at least 10 seconds (required)

Show a still slide, either slide 1 of `deliverables/presentation/AAMF_CPG340_Presentation.pptx` or a plain card containing:

> **[Your name], [Roll no.]**
> **Project:** Adversarial-Aware Monitoring Framework for Robust Machine Learning Systems (AAMF), CPG No. 340
> **Thapar Institute of Engineering and Technology, Patiala**: Department of CSE, Capstone Project 2026

Narration (about 10 s): *"Hello, I am [name], roll number [roll no.], from Thapar Institute of Engineering and Technology. This video presents our capstone project, the Adversarial-Aware Monitoring Framework, CPG 340."*

## B. What the project does (≈45 s)

Show slide 3 (two failure modes), then slide 8 (architecture).

> *"A deployed classifier can fail silently in two ways. The whole input stream can drift, or a single image can be adversarially perturbed. Under attack the model is confidently wrong, so confidence cannot be the alarm. AAMF wraps a fixed CIFAR-10 ResNet-20. For every input it decides whether that input is suspicious, and for every window of 128 inputs whether the population has drifted. It then responds according to the cause."*

## C. Components, inputs, and how to start and stop (≈90 s)

Show the repository tree in an editor, then a terminal.

**Modules** (show `aamf/` while naming them):
- `model.py`: ResNet-20 and the SmallCNN fallback.
- `detectors.py`: the 9 indicators and clean-only calibration.
- `drift.py`: KS with Benjamini–Hochberg, χ², and PSI.
- `policy.py`: the NORMAL / LOW / MEDIUM / HIGH ladder.
- `pipeline.py`: one forward pass, then decision.
- `db.py`: the SQLite audit log.
- `api/main.py`: the FastAPI service.
- `dashboard/app.py`: the 7-page Streamlit console.

**Inputs:** a 32×32 RGB image, either a PNG/JPG upload or one of the 20 bundled CIFAR-10 samples. The simulator can also generate attacks, drift and mixed streams from the CIFAR-10 test set.

**Start** (show the commands being typed):
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python scripts/fetch_cifar10.py                     # optional: real test data for the stream simulator
PYTHONPATH=. python -m uvicorn api.main:app --port 8000    # terminal 1: API
PYTHONPATH=. streamlit run dashboard/app.py                 # terminal 2: dashboard at http://localhost:8501
```
On Windows PowerShell, use `$env:PYTHONPATH="$PWD"` in place of `PYTHONPATH=.`.

**Stop:** press **Ctrl+C** in each terminal. The event log stays in `data/` and can be cleared from the sidebar with **Enable reset → Reset live data**.

## D. Execution: live demonstration (≈3 min)

| # | On screen | Do | Say / point out |
|---|---|---|---|
| 1 | Overview | Show the empty KPIs and "API connected" in the sidebar | *"The dashboard talks to the real API. Thresholds are set on clean data only."* |
| 2 | Live Inference | Choose `dog_1.png`, input **clean**, then **Run through the monitor** | Prediction *dog*, severity NORMAL or LOW |
| 3 | Live Inference | Input **pgd**, ε = 8, **Run** | Primary says **deer**, severity **HIGH**, action **WITHHOLD_FALLBACK**, client receives **dog**. Point at the indicator bars and the fused score above the HIGH threshold |
| 4 | Simulation Console | Traffic **clean**, 256 samples, **Run stream** | About 15 of 256 clean inputs flagged, consistent with the 5% operating point; drift **STABLE** |
| 5 | Simulation Console | Traffic **drift**, colour, 384 samples, **Run stream** | Drift state **SUSTAINED**; system event *DRIFT_SUSTAINED*; a retraining request is raised |
| 6 | Simulation Console | Traffic **mixed**, 256, PGD, fraction 0.10, **Run stream** | **20 / 20** adversarial inputs flagged MEDIUM/HIGH |
| 7 | Drift | Scroll through the per-window statistics | KS + BH, χ², PSI per window; flagged inputs are excluded from the window |
| 8 | Alerts & Response | Open one HIGH alert; open the **Retraining requests** tab, then **Approve (record only)** | Status becomes **APPROVED_RECORDED**. *"Approval is recorded; no code path retrains automatically, so a human is always in the loop."* |
| 9 | Experiments | Show the figures | *"Every number comes from result files produced by `experiments/run_all.py`."* |

## E. Troubleshooting (≈30 s; say these over the terminal)

- **Sidebar shows "API offline".** Start the API first (terminal 1). Check that port 8000 is free, or set `AAMF_API=http://127.0.0.1:<port>`.
- **Run everything in one process (no separate API).** `AAMF_API=inprocess PYTHONPATH=. streamlit run dashboard/app.py`. This is the mode the hosted demo uses.
- **`ModuleNotFoundError: aamf`.** Run from the repository root with `PYTHONPATH=.` (PowerShell: `$env:PYTHONPATH="$PWD"`).
- **Stream simulator uses only 20 images.** CIFAR-10 has not been fetched; run `python scripts/fetch_cifar10.py`.
- **Hosted app is slow on first open.** The free tier sleeps; wait about a minute.
- **Port 8501 is busy.** Run `streamlit run dashboard/app.py --server.port 8502`.

## F. Final results (≈60 s)

Show slides 12–14.

> *"On 4,000 held-out test images:*
> - *PGD at 8/255 is detected 99.9% of the time, at a realised clean false-positive rate of 5.08%.*
> - *Served accuracy under that attack rises from 0% to 77.8%.*
> - *False drift alarms on short windows fell from 25.8% to 0.5%.*
>
> *We also report the limits:*
> - *FGSM is detected only 23 to 42% of the time, and DeepFool 11.5%.*
> - *Strong contrast drift raises clean flags to 21%.*
> - *A detector-aware attacker evades 99.8% of the time.*
> - *The Docker packaging was not tested.*
>
> *The code, the 51 tests and the hosted demo are all available. Thank you."*

---

**Checklist before upload:** the title card is visible for at least 10 s; the start and stop steps are shown; at least one troubleshooting tip is given; the results slide is shown; the audio is clear.
