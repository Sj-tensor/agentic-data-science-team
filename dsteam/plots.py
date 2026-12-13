"""Figures for the final result. One question per figure."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, SOFT, GRID, BASE = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": BASE, "axes.labelcolor": SOFT, "text.color": INK,
    "xtick.color": SOFT, "ytick.color": SOFT, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left", "figure.dpi": 150,
    "legend.frameon": False, "savefig.bbox": "tight",
})


def _save(fig, path: Path):
    fig.savefig(path)
    plt.close(fig)


def holdout_vs_baselines(results: dict, out: Path):
    metrics = [("roc_auc", "ROC AUC"), ("pr_auc", "PR AUC"), ("f1", "F1"), ("balanced_accuracy", "Balanced accuracy")]
    models = [("chosen", "Chosen model", BLUE), ("baseline_raw_logistic", "Raw logistic baseline", ORANGE),
              ("baseline_majority", "Majority baseline", AQUA)]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for k, (key, label, color) in enumerate(models):
        b = results["holdout"][key]
        for i, (m, _) in enumerate(metrics):
            v, (lo, hi) = b["metrics"][m], b["ci95"][m]
            y = i + (k - 1) * 0.22
            ax.plot([lo, hi], [y, y], color=color, lw=2, solid_capstyle="round")
            ax.plot(v, y, "o", ms=8, color=color, mec="white", mew=1.5, label=label if i == 0 else None)
            ax.text(max(hi, v) + 0.015, y, f"{v:.3f}", va="center", fontsize=9, color=INK)
    ax.set_yticks(range(len(metrics)), [l for _, l in metrics], color=INK)
    ax.invert_yaxis()
    ax.set_xlim(-0.03, 1.08)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("Hold-out score (line = 95% interval)")
    ax.set_title("Hold-out: chosen model against two baselines", pad=28)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, borderaxespad=0.2, handletextpad=0.3)
    _save(fig, out)


def curves(c: dict, results: dict, out: Path):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))
    for key, label, color in [("chosen", "Chosen model", BLUE), ("baseline_raw_logistic", "Raw logistic", ORANGE)]:
        m = results["holdout"][key]["metrics"]
        axes[0].plot(*c[key]["roc"], color=color, lw=2, label=f"{label} ({m['roc_auc']:.3f})")
        p, r = c[key]["pr"]
        axes[1].plot(r, p, color=color, lw=2, label=f"{label} ({m['pr_auc']:.3f})")
    axes[0].plot([0, 1], [0, 1], color=BASE, lw=1, ls="--")
    cm = results["confusion_matrix"]
    axes[1].axhline((cm["tp"] + cm["fn"]) / sum(cm.values()), color=BASE, lw=1, ls="--")
    for ax, t, x, y in [(axes[0], "ROC curve", "False positive rate", "True positive rate"),
                        (axes[1], "Precision-recall curve", "Recall", "Precision")]:
        ax.set(title=t, xlabel=x, ylabel=y, xlim=(-0.01, 1.01), ylim=(0, 1.02))
        ax.grid(color=GRID, lw=0.8)
        ax.legend(loc="lower right" if ax is axes[0] else "lower left")
    fig.tight_layout()
    _save(fig, out)


def calibration(c: dict, out: Path):
    true, pred = c["calibration"]
    fig, ax = plt.subplots(figsize=(4.8, 4.4))
    ax.plot([0, 1], [0, 1], color=BASE, lw=1, ls="--", label="Perfect")
    ax.plot(pred, true, "o-", color=BLUE, lw=2, ms=7, mec="white", mew=1.2, label="Chosen model")
    ax.set(title="Are the probabilities right?", xlabel="Predicted probability", ylabel="Real share of positives",
           xlim=(-0.02, 1.02), ylim=(-0.02, 1.02))
    ax.grid(color=GRID, lw=0.8)
    ax.legend(loc="upper left")
    _save(fig, out)


def importance(results: dict, out: Path):
    rows = [r for r in results["permutation_importance"]][:10][::-1]
    fig, ax = plt.subplots(figsize=(7, 0.36 * len(rows) + 1.2))
    vals = [r["auc_drop"] for r in rows]
    ax.barh([r["column"] for r in rows], vals, color=BLUE, height=0.6)
    for i, v in enumerate(vals):
        ax.text(max(v, 0) + max(vals) * 0.015, i, f"{v:.3f}", va="center", fontsize=9)
    ax.tick_params(axis="y", labelcolor=INK, length=0)
    ax.set_xlabel("Loss of hold-out ROC AUC when the column is shuffled")
    ax.set_title("Which raw columns does the model need?")
    _save(fig, out)


def slices(results: dict, out: Path):
    rows = [s for s in results["slices"] if "recall" in s]
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(8, 0.5 * len(rows) + 1.5))
    for i, r in enumerate(rows):
        ax.plot([r["false_positive_rate"], r["recall"]], [i, i], color=GRID, lw=3, zorder=1)
        ax.plot(r["recall"], i, "o", ms=9, color=BLUE, mec="white", label="Recall (higher is better)" if i == 0 else None)
        ax.plot(r["false_positive_rate"], i, "s", ms=8, color=ORANGE, mec="white",
                label="False positive rate (lower is better)" if i == 0 else None)
    ax.set_yticks(range(len(rows)), [f"{r['column']} = {r['value']}  (n={r['rows']:,})" for r in rows], color=INK)
    ax.invert_yaxis()
    ax.set_xlim(-0.02, 1.02)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_title("Errors are not the same for each group", pad=28)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, borderaxespad=0.2, handletextpad=0.3)
    _save(fig, out)


def all_figures(results: dict, extra: dict, folder: Path):
    folder.mkdir(parents=True, exist_ok=True)
    holdout_vs_baselines(results, folder / "final_holdout_vs_baselines.png")
    curves(extra["curves"], results, folder / "final_curves.png")
    calibration(extra["curves"], folder / "final_calibration.png")
    importance(results, folder / "final_importance.png")
    slices(results, folder / "final_slices.png")
