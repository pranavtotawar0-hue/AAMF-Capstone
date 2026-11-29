"""Poster charts, drawn at their printed size (inches) with >=18 pt text. Values from docs/RESULTS.md."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 18, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#55606a", "axes.labelcolor": "#1B2631", "xtick.color": "#1B2631", "ytick.color": "#1B2631"})
TEAL, GREY, ORANGE, INK = "#0F7C8C", "#7A8791", "#D9532B", "#1B2631"

def save(fig, name):
    fig.savefig(name, dpi=200, bbox_inches="tight", transparent=False, facecolor="white"); plt.close(fig)

# Fig 1: detection vs epsilon
eps = [1, 2, 4, 8, 16]; x = range(5)
fig, ax = plt.subplots(figsize=(4.4, 3.0))
for vals, lab, c, dy in [([47.3, 75.1, 97.0, 99.9, 100], "PGD final", TEAL, 6), ([0.1, 2.5, 30.2, 70.4, 89.9], "PGD mid-sem", GREY, -8), ([29.5, 29.1, 22.9, 22.9, 42.4], "FGSM final", ORANGE, 0)]:
    ax.plot(x, vals, marker="o", lw=3, ms=9, color=c, label=lab)
    ax.text(4.25, vals[-1] + dy, lab, color=c, fontsize=18, fontweight="bold", va="center")
ax.set_xticks(list(x), [str(e) for e in eps]); ax.set_ylim(0, 105)
ax.set_xlabel("Attack budget ε (/255)"); ax.set_ylabel("Detected at 5% FPR (%)")
ax.grid(axis="y", color="#dde4e8"); ax.set_xlim(-0.2, 4.2)
save(fig, "chart_detection.png")

# Fig 2: served accuracy under PGD 8/255
fig, ax = plt.subplots(figsize=(3.0, 2.85))
b = ax.bar(["Model\nalone", "AAMF"], [0, 77.8], color=[GREY, TEAL], width=0.6)
for r, v in zip(b, [0, 77.8]): ax.text(r.get_x() + r.get_width() / 2, v + 2, f"{v:.1f}%", ha="center", fontsize=20, fontweight="bold", color=INK)
ax.set_ylim(0, 100); ax.set_ylabel("Served acc. (%)"); ax.grid(axis="y", color="#dde4e8"); ax.set_axisbelow(True)
save(fig, "chart_served.png")

# Fig 3: drift false alarms
fig, ax = plt.subplots(figsize=(3.0, 2.85))
b = ax.bar(["Mid-sem", "Final"], [25.8, 0.5], color=[GREY, TEAL], width=0.6)
for r, v in zip(b, [25.8, 0.5]): ax.text(r.get_x() + r.get_width() / 2, v + 0.8, f"{v:.1f}%", ha="center", fontsize=20, fontweight="bold", color=INK)
ax.set_ylim(0, 30); ax.set_ylabel("False alarms (%)"); ax.grid(axis="y", color="#dde4e8"); ax.set_axisbelow(True)
save(fig, "chart_drift.png")

# Fig 4: adaptive evasion
fig, ax = plt.subplots(figsize=(3.6, 2.2))
b = ax.bar(["Standard\nPGD", "Detector-\naware"], [0.6, 99.8], color=[TEAL, ORANGE], width=0.6)
for r, v in zip(b, [0.6, 99.8]): ax.text(r.get_x() + r.get_width() / 2, v + 2, f"{v:.1f}%", ha="center", fontsize=20, fontweight="bold", color=INK)
ax.set_ylim(0, 112); ax.set_ylabel("Evasion at 8/255 (%)"); ax.grid(axis="y", color="#dde4e8"); ax.set_axisbelow(True)
save(fig, "chart_adaptive.png")
