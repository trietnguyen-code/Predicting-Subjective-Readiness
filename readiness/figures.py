"""Figures 2 and 3 of the paper, drawn from the result files."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

EXCLUDED = {"p03", "p05", "p13"}
RUST, TEAL, INK, BLUE = "#b5482f", "#2a7f70", "#1f2328", "#2f5d8c"
LABELS = {
    "ready_base": ("Readiness baseline", "Subjective wellness"),
    "readiness": ("Prior-day readiness", "Subjective wellness"),
    "mood": ("Perceived mood", "Subjective wellness"),
    "soreness": ("Muscle soreness", "Subjective wellness"),
    "stress": ("Perceived stress", "Subjective wellness"),
    "load": ("Daily training load", "Training workload"),
    "load_28d": ("28-day chronic load", "Training workload"),
    "rhr": ("Resting heart rate", "Wearable telemetry"),
    "sedentary": ("Sedentary duration", "Wearable telemetry"),
    "steps": ("Daily step count", "Wearable telemetry"),
}
STYLES = {"Subjective wellness": (BLUE, ""), "Training workload": ("#d9905f", "////"),
          "Wearable telemetry": ("#9cc7bd", "....")}

plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10", "DejaVu Serif"], "font.size": 9,
                     "axes.formatter.use_mathtext": True, "axes.unicode_minus": False, "pdf.fonttype": 42,
                     "hatch.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False})


def shap_figure(source, target):
    top = pd.read_csv(source / "explain_importance.csv", index_col=0)["TreeSHAP"].nlargest(10)[::-1]
    fig, ax = plt.subplots(figsize=(5.1, 2.0))
    for group, (color, hatch) in STYLES.items():
        rows = [i for i, f in enumerate(top.index) if LABELS[f][1] == group]
        ax.barh(rows, top.iloc[rows], height=0.68, color=color, hatch=hatch, edgecolor="#333333",
                linewidth=0.6, label=group)
    for i, value in enumerate(top):
        ax.text(value + 0.005, i, f"{value:.3f}", va="center", fontsize=8)
    ax.set_yticks(range(len(top)), [LABELS[f][0] for f in top.index])
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 0.48)
    ax.set_xlabel("Mean absolute SHAP value (readiness points)")
    ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=3, frameon=False, fontsize=8.5, columnspacing=1.2, handlelength=1.6,
              handletextpad=0.5)
    fig.savefig(target / "fig_shap.pdf", bbox_inches="tight", pad_inches=0.02)


def lopo_figure(source, target):
    data = pd.read_csv(source / "lopo_per_person.csv", index_col=0).sort_values("Personalized", ascending=False)
    gain = data["Generic"] - data["Personalized"]
    y = range(len(data))
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.7, 2.85), sharey=True,
                                      gridspec_kw={"width_ratios": [1.45, 1], "wspace": 0.06})

    # (a) personalized error as a bar, the participant's own persistence error as a mark
    left.barh(y, data["Personalized"], height=0.7, color=TEAL)
    left.vlines(data["Persistence"], [i - 0.42 for i in y], [i + 0.42 for i in y], color=INK, lw=1.8, zorder=3)
    for i, mae in enumerate(data["Personalized"]):
        inside = mae > 0.3
        left.text(0.03 if inside else mae + 0.03, i - 0.03, f"{mae:.2f}", va="center", fontsize=7.5,
                  color="white" if inside else INK)
    left.set_yticks(list(y), [p + ("*" if p in EXCLUDED else "") for p in data.index])
    left.set_ylim(-0.6, len(data) - 0.4)
    left.set_xlim(-0.05, 2.3)
    left.set_xlabel("MAE (shorter bar is better)")
    left.set_title("(a) Error for each participant", fontsize=9, loc="left", pad=18)
    left.legend(handles=[Patch(color=TEAL, label="Personalized Extra Trees"),
                         Line2D([], [], color=INK, marker="|", ls="", ms=7, mew=1.8, label="Persistence")],
                loc="lower left", bbox_to_anchor=(-0.02, 0.975), ncol=2, frameon=False, fontsize=8,
                handlelength=1.1, handletextpad=0.4, columnspacing=1.2)

    # (b) generic minus personalized error
    right.barh(y, gain, height=0.7, color=[TEAL if g > 0 else RUST for g in gain])
    right.axvline(0, color=INK, lw=0.8)
    for i, g in enumerate(gain):
        side = 1 if g > 0 else -1
        right.text(g + 0.015 * side, i - 0.03, f"{'+' if g > 0 else '$-$'}{abs(g):.2f}", va="center",
                   ha="left" if g > 0 else "right", fontsize=7.5)
    right.set_xlim(-0.52, 0.52)
    right.set_xticks([-0.4, -0.2, 0, 0.2, 0.4], ["$-$0.4", "$-$0.2", "0", "0.2", "0.4"])
    right.tick_params(axis="y", length=0)
    right.spines["left"].set_visible(False)
    right.set_xlabel("MAE reduction")
    right.set_title("(b) Effect of personal baselines", fontsize=9, loc="left", pad=18)
    for x, align, color, label in [(-0.015, "right", RUST, rf"$\leftarrow$ worse ({(gain <= 0).sum()})"),
                                   (0.015, "left", TEAL, rf"better ({(gain > 0).sum()}) $\rightarrow$")]:
        right.text(x, 1.02, label, transform=right.get_xaxis_transform(), ha=align, fontsize=8, color=color)
    fig.savefig(target / "fig_lopo.pdf", bbox_inches="tight", pad_inches=0.03)
