"""Illustrative figures for the report, produced by the real AAMF pipeline (no hand-set values).

fig_attack_example.png : clean sample, PGD perturbation (x10), adversarial image, with the
                         monitor's verdict for each.
fig_drift_examples.png : one image under the drift types used in the experiments, with the
                         primary prediction for each.
Run from the repository root:  PYTHONPATH=. python report/figures/make_illustrations.py
"""
import pathlib
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from aamf import runtime
from aamf.preprocess import to_pixels
from aamf.pipeline import NullSink

OUT = pathlib.Path(__file__).resolve().parent
SAMPLES = pathlib.Path("data/samples")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})

p = runtime.pipeline()
p.sink = NullSink()                      # do not write illustration runs into the live event log

def run(pix, name):
    return p.process(pix, name, source="report-illustration", persist=False)

def show(ax, pix, title, sub, colour="#1B2631"):
    ax.imshow(np.clip(pix[0].permute(1, 2, 0).numpy(), 0, 1), interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xlabel(sub, fontsize=9.5, color=colour)

# ---- attack example
pix = to_pixels((SAMPLES / "dog_1.png").read_bytes())
adv = runtime.make_attack(pix, "pgd", 8 / 255, label=5)
rc, ra = run(pix, "dog_1"), run(adv, "dog_1 [PGD]")
delta = adv - pix
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.9))
show(ax[0], pix, "Clean input", f"primary: {rc['primary_class']}  ·  {rc['severity']}\nfused score {rc['fused_score']:.2f}", "#0F7C8C")
ax[1].imshow(np.clip(0.5 + 10 * delta[0].permute(1, 2, 0).numpy(), 0, 1), interpolation="nearest")
ax[1].set_xticks([]); ax[1].set_yticks([]); ax[1].set_title("Perturbation (×10)", fontsize=11, fontweight="bold")
ax[1].set_xlabel(f"PGD-10, max change {float(delta.abs().max()) * 255:.0f}/255 per pixel", fontsize=9.5)
show(ax[2], adv, "Adversarial input", f"primary: {ra['primary_class']}  ·  {ra['severity']}\nserved ({ra['served_by']}): {ra['class_name']}", "#D9532B")
fig.tight_layout(); fig.savefig(OUT / "fig_attack_example.png", dpi=220); plt.close(fig)
print("attack:", rc["primary_class"], rc["severity"], "->", ra["primary_class"], ra["severity"], ra["served_by"], ra["class_name"], ra["fused_score"])

# ---- drift examples
pix = to_pixels((SAMPLES / "ship_1.png").read_bytes())
variants = [("Reference\n(clean)", pix), ("Colour shift\n(strength 0.7)", runtime.make_drift(pix, "colour", 0.7)),
            ("Contrast\n(severity 3)", runtime.make_drift(pix, "contrast", severity=3)),
            ("Blur\n(severity 3)", runtime.make_drift(pix, "gaussian_blur", severity=3)),
            ("Noise\n(severity 3)", runtime.make_drift(pix, "gaussian_noise", severity=3))]
fig, ax = plt.subplots(1, 5, figsize=(8.6, 2.6))
for a, (t, x) in zip(ax, variants):
    r = run(x, t)
    show(a, x, t, f"primary: {r['primary_class']}\n{r['severity']}")
    print("drift:", t, r["primary_class"], r["severity"])
fig.tight_layout(); fig.savefig(OUT / "fig_drift_examples.png", dpi=220); plt.close(fig)
