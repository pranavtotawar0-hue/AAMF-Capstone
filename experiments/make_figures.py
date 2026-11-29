#!/usr/bin/env python3
"""Render report figures from results/final/*.csv (no numbers are typed in here).

Style: validated categorical palette (slots in fixed order), thin marks,
recessive grid, one y-axis per panel, legend for >=2 series plus direct labels
on the key series.  Every figure has its CSV next to it (table view).
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from aamf.config import FINAL_RESULTS_DIR  # noqa: E402

R = FINAL_RESULTS_DIR
FIG = R / "figures"
S = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # validated categorical slots 1-4
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight",
    "lines.linewidth": 2, "lines.markersize": 6,
})


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / name)
    plt.close(fig)
    print("wrote", FIG / name)


def fig_detection():
    d = pd.read_csv(R / "detection.csv")
    a = d[d.kind == "attack"]
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for i, atk in enumerate(["FGSM", "PGD-10"]):
        s = a[a.condition == atk].sort_values("magnitude")
        eps = s.magnitude.astype(float)
        ax.plot(eps, s.flag_rate_medium, "-o", color=S[i], label=f"{atk} — AAMF final")
        ax.plot(eps, s.midsem_detector_flag_rate, "--", marker="s", color=S[i], alpha=0.8,
                label=f"{atk} — mid-sem detector")
        ax.annotate(atk, (eps.iloc[-1], s.flag_rate_medium.iloc[-1]), xytext=(6, 0), textcoords="offset points",
                    color=INK, va="center")
    df = a[a.condition == "DeepFool"]
    if len(df):
        ax.axhline(float(df.flag_rate_medium.iloc[0]), color=S[2], lw=2, ls=":",
                   label=f"DeepFool (unseen family, unbounded): {float(df.flag_rate_medium.iloc[0]):.2f}")
    clean = pd.read_json(R / "detection.json", typ="series")["clean"]
    ax.axhline(clean["fpr_medium"], color=INK2, lw=1, ls="-.", label=f"clean FPR {clean['fpr_medium']:.3f}")
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 4, 8, 16], ["1", "2", "4", "8", "16"])
    ax.set_xlabel("L∞ budget ε (/255)")
    ax.set_ylabel("TPR on successful attacks")
    ax.set_ylim(0, 1.02)
    ax.set_title("Detection at the 5% clean-FPR operating point (eval split)", loc="left")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    save(fig, "fig1_detection_vs_eps.png")


def fig_indicators():
    p = pd.read_csv(R / "per_indicator.csv")
    conds = [("FGSM", 8.0), ("PGD-10", 8.0), ("DeepFool", None)]
    inds = ["msp", "entropy", "margin", "energy", "instability", "knn", "maha_global", "maha", "squeeze"]
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.4), sharey=True)
    for ax, (c, e), col in zip(axes, conds, S):
        q = p[(p.condition == c) & ((p.magnitude.astype(str) == str(e)) if e else p.magnitude.isna())]
        q = q.set_index("indicator").reindex(inds)
        ax.barh(inds, q.auroc, color=col, height=0.6)
        ax.axvline(0.5, color=INK2, lw=1)
        for y_, v in enumerate(q.auroc):
            ax.text(min(v + 0.01, 0.97), y_, f"{v:.2f}", va="center", fontsize=7, color=INK)
        ax.set_xlim(0, 1.05)
        ax.set_title(f"{c}" + (f" ε={int(e)}/255" if e else ""), loc="left", fontsize=10)
        ax.set_xlabel("AUROC (clean vs successful attack)")
    fig.suptitle("Individual indicators — AUROC < 0.5 means the signal is inverted", x=0.01, ha="left", y=1.04)
    save(fig, "fig2_indicator_auroc.png")


def fig_fusion():
    f = pd.read_csv(R / "fusion_comparison.csv")
    f = f[(f.magnitude.isna()) | (f.magnitude.astype(float).isin([2.0, 8.0]))].copy()
    f["cond"] = f.condition + f.magnitude.apply(lambda m: "" if pd.isna(m) else f"@{int(m)}")
    sets = f.indicators.unique().tolist()
    conds = ["FGSM@2", "FGSM@8", "PGD-10@2", "PGD-10@8", "DeepFool"]
    fig, axes = plt.subplots(1, len(sets), figsize=(10, 3.2), sharey=True)
    for ax, st in zip(np.atleast_1d(axes), sets):
        q = f[f.indicators == st]
        x = np.arange(len(conds))
        for i, rule in enumerate(["max", "mean", "fisher"]):
            v = [float(q[(q.cond == c) & (q.rule == rule)].tpr_at_5fpr.iloc[0]) if len(q[(q.cond == c) & (q.rule == rule)]) else np.nan
                 for c in conds]
            ax.bar(x + (i - 1) * 0.26, v, 0.24, color=S[i], label=rule)
        ax.set_xticks(x, conds, rotation=30, fontsize=8)
        ax.set_title(st, loc="left", fontsize=9)
        ax.set_ylim(0, 1.05)
    np.atleast_1d(axes)[0].set_ylabel("TPR @ 5% clean FPR")
    np.atleast_1d(axes)[0].legend(title="fusion rule", fontsize=8)
    fig.suptitle("Fusion rules by indicator set (rightmost set = the mid-sem design's indicators)", x=0.01, ha="left", y=1.06)
    save(fig, "fig3_fusion_rules.png")


def fig_drift():
    d = pd.read_csv(R / "drift.csv")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.5, 3.4))
    clean = d[d.regime == "none (clean)"].sort_values("window")
    a1.plot(clean.window, clean.false_alarm_rate, "-o", color=S[0], label="AAMF final (KS-BH + χ² + calibrated PSI)")
    a1.plot(clean.window, clean.legacy_false_alarm_rate, "--s", color=S[1], label="mid-sem mean_psi ≥ 0.10")
    a1.set_xscale("log", base=2)
    a1.set_xlabel("window size (samples)")
    a1.set_ylabel("clean-window false-alarm rate")
    a1.set_ylim(0, 1.02)
    a1.set_title("False alarms on clean traffic", loc="left")
    a1.legend(fontsize=8)
    picks = [("sudden", "colour@0.55"), ("sudden", "brightness@3"), ("gradual", "colour@0.55"),
             ("class_prior", "cat+dog 60%")]
    for i, (reg, sh) in enumerate(picks):
        q = d[(d.regime == reg) & (d["shift"] == sh)].sort_values("window")
        a2.plot(q.window, q.delay_mean, "-o", color=S[i], label=f"{reg}: {sh}")
    a2.set_xscale("log", base=2)
    a2.set_xlabel("window size (samples)")
    a2.set_ylabel("detection delay (samples after onset)")
    a2.set_title("Delay to sustained drift (2 consecutive windows)", loc="left")
    a2.legend(fontsize=8)
    save(fig, "fig4_drift_windows.png")


def fig_mixed():
    q = pd.read_csv(R / "mixed_calibration.csv")
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    x = np.arange(len(q))
    ax.bar(x - 0.27, q.clean_flag_rate, 0.26, color=S[0], label="clean-but-drifted flag rate")
    ax.bar(x, q["PGD-10_tpr"], 0.26, color=S[1], label="PGD-10 ε=8 TPR")
    ax.bar(x + 0.27, q["FGSM_tpr"], 0.26, color=S[2], label="FGSM ε=8 TPR")
    ax.axhline(0.05, color=INK2, lw=1, ls="-.")
    ax.text(len(q) - 0.5, 0.06, "target FPR 0.05", color=INK2, fontsize=8, ha="right")
    ax.set_xticks(x, q.drift, rotation=30, fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("rate")
    ax.set_title("Per-sample detector under drift (thresholds unchanged)", loc="left")
    ax.legend(fontsize=8)
    save(fig, "fig5_detector_under_drift.png")


def fig_adaptive():
    a = pd.read_csv(R / "adaptive.csv")
    objs = [("ce", "cross-entropy objective (PGD-20)"), ("margin", "C&W hinge objective (PGD-50, κ=5)")]
    eps_list = sorted(a.eps_255.unique())
    fig, axes = plt.subplots(2, len(eps_list), figsize=(9, 6), sharey=True, sharex=True)
    for r, (obj, title) in enumerate(objs):
        for c, eps in enumerate(eps_list):
            ax = axes[r, c]
            q = a[(a.objective == obj) & (a.eps_255 == eps)].sort_values("lambda")
            lam = q["lambda"].replace(0, 0.03)
            for i, (col, lab) in enumerate([("attack_success_rate", "attack success"),
                                            ("tpr_medium_on_successful", "detected (of successful)"),
                                            ("evasion_rate", "success AND undetected")]):
                ax.plot(lam, q[col], "-o", color=S[i], label=lab)
            ax.set_xscale("log")
            ax.set_ylim(0, 1.05)
            ax.set_title(f"{title}, ε={int(eps)}/255", loc="left", fontsize=9)
            if r == 1:
                ax.set_xlabel("λ (detector-evasion weight; λ=0 plotted at 0.03)")
        axes[r, 0].set_ylabel("rate")
    axes[0, 0].legend(fontsize=8, loc="center left")
    fig.suptitle("Adaptive white-box attack against the deployed detector (eval, n=500)", x=0.01, ha="left", y=1.01)
    fig.tight_layout()
    save(fig, "fig6_adaptive.png")


def fig_latency_fallback():
    lat = pd.read_csv(R / "latency.csv")
    keep = ["bare_inference", "pipeline_without_squeeze(maha)", "pipeline_deployed(squeeze+maha,fisher)",
            "pipeline_+instability_always(fisher)", "pipeline_max(maha,knn,squeeze)_selective",
            "pipeline_max(maha,knn,squeeze)_always"]
    lat = lat.set_index("config").reindex(keep).dropna(how="all")
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.barh(lat.index, lat.median_ms, color=S[0], height=0.6)
    for y_, (v, xb) in enumerate(zip(lat.median_ms, lat.x_bare)):
        ax.text(v, y_, f"  {v:.2f} ms (×{xb:.1f})", va="center", fontsize=8, color=INK)
    ax.set_xlabel("median latency per image, batch 1, 1 CPU thread (ms)")
    ax.set_title("Monitoring overhead", loc="left")
    ax.set_xlim(0, lat.median_ms.max() * 1.45)
    save(fig, "fig7_latency.png")

    fb = pd.read_csv(R / "fallback.csv")
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    x = np.arange(len(fb))
    ax.bar(x - 0.2, fb.primary, 0.38, color=S[0], label="primary ResNet-20")
    ax.bar(x + 0.2, fb.fallback, 0.38, color=S[1], label="fallback SmallCNN")
    ax.set_xticks(x, fb.condition, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("accuracy")
    ax.set_ylim(0, 1.05)
    ax.set_title("Primary vs fallback (attacks crafted against the primary)", loc="left")
    ax.legend(fontsize=8)
    save(fig, "fig8_fallback.png")


if __name__ == "__main__":
    for f in [fig_detection, fig_indicators, fig_fusion, fig_drift, fig_mixed, fig_adaptive, fig_latency_fallback]:
        try:
            f()
        except FileNotFoundError as e:
            print("skip", f.__name__, "(missing", Path(e.filename).name + ")")
