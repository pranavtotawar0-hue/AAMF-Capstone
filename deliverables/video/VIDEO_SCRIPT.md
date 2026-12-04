# AAMF: video script and recording plan (CPG 340)

This script follows the December 2026 video guidelines: **7–10 minutes**, eight sections in the order below. The video has not been recorded; the team records it.

**You need to supply:** a mentor photo (Dr. Ashish Bajaj and Dr. Jayendra Barua) and member photos for section 1.

**Before recording:**
- Start the app locally (commands in section 6), or open https://aamf-cpg340.streamlit.app/ a minute early so the free tier wakes up.
- In the sidebar, click **Enable reset → Reset live data**.
- Record the screen in 1080p (OBS, Windows Game Bar, or macOS Cmd+Shift+5).

| # | Section | Time | Running total |
|---|---|---|---|
| 1 | Project and team details | 0:10 | 0:10 |
| 2 | Problem definition | 1:15 | 1:25 |
| 3 | Challenges | 1:00 | 2:25 |
| 4 | Proposed solution | 1:45 | 4:10 |
| 5 | Workflow diagram | 0:40 | 4:50 |
| 6 | Live demo | 2:00 | 6:50 |
| 7 | Results and outcomes | 1:00 | 7:50 |
| 8 | Conclusion | 0:40 | 8:30 |

---

## 1. Project and team details (10 s): still card

Show slide 1 of `deliverables/presentation/AAMF_CPG340_Presentation.pptx`, with the member photos and the mentor photos added. The card must show:
- the title: *Adversarial-Aware Monitoring Framework for Robust Machine Learning Systems* (CPG 340);
- each member's name and roll number;
- the mentors: Dr. Ashish Bajaj and Dr. Jayendra Barua, Assistant Professors, CSED;
- Thapar Institute of Engineering and Technology, Patiala.

> *"We are group CPG 340 from Thapar Institute of Engineering and Technology. Our project is AAMF, the Adversarial-Aware Monitoring Framework, mentored by Dr. Ashish Bajaj and Dr. Jayendra Barua."*

## 2. Problem definition (1:15): slide 3, then Figure 1 of the report

> *"An image classifier can score 92% in testing and still fail silently once it is deployed. This happens in two ways.*
>
> *First, the incoming data drifts: lighting, cameras or the mix of classes change, and accuracy slowly falls.*
>
> *Second, an attacker adds a perturbation too small to see." (Show the dog-to-deer figure.) "No pixel changes by more than 8 out of 255, yet the model now says 'deer', and it is completely confident about it.*
>
> *This affects anyone running ML in production: medical triage, fraud screening, industrial inspection. Today's monitoring tools watch for drift but ignore attacks, and attack detectors run offline. Nothing watches both and responds differently to each. That matters because a model that is confidently wrong looks perfectly healthy."*

## 3. Challenges (1:00): slide 14 or report Section 7.1

> *"Our main technical challenges were these.*
> - *Model confidence is useless as an alarm. Under attack it goes up, not down; we measured an AUROC of 0.035.*
> - *Detection thresholds have to be set on clean data only, without ever seeing an attack.*
> - *Drift statistics behave very differently on small windows of data.*
> - *We had to keep an attack burst from being mistaken for drift.*
>
> *There were practical difficulties too. The official CIFAR-10 server was unreachable, so we recovered the original files and verified them by checksum. Everything had to run on a CPU. And when we audited our mid-semester prototype, we found results that could not be reproduced, so we rebuilt the critical path."*

## 4. Proposed solution (1:45): slides 8, 9 and 11

> *"AAMF wraps a fixed ResNet-20 without changing it.*
>
> *Architecture: five layers. Serving, then instrumentation (one forward pass gives the logits and a 64-number embedding), then analysis, then the decision and response, then storage and the dashboard.*
>
> *Per input: two indicators, feature squeezing and Mahalanobis distance, are combined with Fisher's method. Their thresholds are set on clean data at 20%, 5% and 1% false-positive rates.*
>
> *Per window of 128 inputs: a Kolmogorov–Smirnov test with Benjamini–Hochberg correction, a chi-square test and a population stability index.*
>
> *Response: a HIGH-severity input is held back and a backup model answers instead. Sustained drift asks a human to approve retraining. Drift that comes with an attack blocks retraining.*
>
> *Stack: PyTorch, SciPy, scikit-learn, FastAPI, Streamlit, SQLite and 51 automated tests.*
>
> *What is new: one shared instrumentation pass, clean-only calibration, and a response that depends on the cause."*

## 5. Workflow diagram (0:40): report Figure 12 (procedural workflow) or slide 11

> *"Follow one request. The image is preprocessed, then classified in a single pass. The indicators are scored and turned into one fused value. The policy picks a severity. If it is HIGH, the backup model answers. Inputs that look clean go into the drift window, and every decision is stored, so the dashboard can show exactly why each one was made."*

## 6. Live demo (2:00): the running app

To start it, use two terminals from the repository root:

```bash
PYTHONPATH=. python -m uvicorn api.main:app --port 8000
PYTHONPATH=. streamlit run dashboard/app.py
```

Or run everything in one process:

```bash
AAMF_API=inprocess PYTHONPATH=. streamlit run dashboard/app.py
```

To stop, press Ctrl+C.

1. **Live Inference.** Choose `dog_1.png` with input **clean** and run it: the answer is *dog*, rated NORMAL. Then choose **pgd** with ε = 8 and run it: the primary model says **deer**, the monitor rates it **HIGH**, and the client is served **dog**. Point at the indicator bars.
2. **Simulation Console.**
   - **clean**, 256 samples: about 15 flagged, drift STABLE.
   - **drift**, 384 samples: drift becomes **SUSTAINED**.
   - **mixed**, 256 samples: **20 of 20** attacks flagged.
3. **Alerts & Response.** Open a HIGH alert. Then go to **Retraining requests** and click **Approve (record only)**; the status becomes APPROVED_RECORDED.
4. **Overview.** Show the KPIs and the severity mix.

## 7. Results and outcomes (1:00): slides 12–14

> *"All results are on 4,000 held-out test images.*
> - *PGD at 8/255 is detected 99.9% of the time, at a 5.08% false-positive rate. Our mid-semester detector managed 70.4%.*
> - *The accuracy users actually receive under that attack goes from 0% to 77.8%.*
> - *False drift alarms fell from 25.8% to 0.5%.*
>
> *We also report the limits honestly.*
> - *FGSM is detected only 23–42% of the time, and DeepFool 11.5%.*
> - *Contrast drift raises false flags to 21%.*
> - *An attacker who knows the detector evades it 99.8% of the time.*
>
> *Real-world impact: every decision the system withholds is stored with the evidence behind it, so it can be audited."*

## 8. Conclusion (0:40)

> *"Key takeaways: monitoring has to watch inputs and populations together, and it has to respond according to the cause. Detection results only mean something at a fixed false-positive rate, measured on held-out data.*
>
> *Future scope: detectors that hold up against adaptive attackers, recalibration during drift, and other models and datasets.*
>
> *We thank our mentors, Dr. Ashish Bajaj and Dr. Jayendra Barua, and the CSE Department. The code and the live demo are available. Thank you."*

---

**Checklist before upload:**
- [ ] 7–10 minutes long
- [ ] Title card with mentor photo shown for at least 10 s
- [ ] All eight sections, in order
- [ ] Live demo of the working app
- [ ] Measured results shown
- [ ] Clear audio
