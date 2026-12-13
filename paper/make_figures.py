"""Build the paper's generated figures from saved results. Read only."""
import csv
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper" / "figures"
BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"

plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.edgecolor": MUTED,
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
})


def initial_vs_corrected():
    sets = ["Original\ninternal\n(1,400)", "New\nheld-out\n(300)", "Indiana\n(80)",
            "Indiana\n(40)", "NIH\nheld-out\n(600)"]
    initial = [0.985, 0.850, 0.650, 0.600, 0.625]
    corrected = [0.916, 0.897, 0.888, 0.900, 0.677]
    fig, ax = plt.subplots(figsize=(3.5, 2.3), dpi=300)
    x = range(len(sets))
    w = 0.38
    for off, vals, col, name in ((-w / 2 - 0.01, initial, BLUE, "Initial probe"),
                                 (w / 2 + 0.01, corrected, ORANGE, "Corrected probe")):
        bars = ax.bar([i + off for i in x], vals, w, color=col, label=name, zorder=3)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center",
                    va="bottom", fontsize=5.5, color=INK)
    ax.set_xticks(list(x), sets, fontsize=6.5)
    ax.set_ylim(0.5, 1.05)
    ax.set_ylabel("Balanced accuracy")
    ax.yaxis.grid(True, color=GRID, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=7, loc="upper right", ncol=2, bbox_to_anchor=(1.0, 1.12))
    fig.tight_layout()
    fig.savefig(OUT / "initial_vs_corrected.png")
    plt.close(fig)


def nih_external():
    rows = list(csv.DictReader(open(ROOT / "outputs/nih_external_predictions.csv")))
    classes = ["Covid-19", "Normal", "Pneumonia", "Tuberculosis"]
    truths = ["Normal", "Pneumonia"]
    counts = Counter((r["true_class"], r["page_prediction"]) for r in rows)
    grid = [[counts[(t, c)] for c in classes] for t in truths]
    fig, ax = plt.subplots(figsize=(3.4, 1.7), dpi=300)
    ax.imshow(grid, cmap="Blues", vmin=0, vmax=max(max(g) for g in grid))
    for i, row in enumerate(grid):
        for j, v in enumerate(row):
            ax.text(j, i, str(v), ha="center", va="center", fontsize=8,
                    color="white" if v > 50 else INK)
    ax.set_xticks(range(4), ["COVID-19", "Normal", "Pneumonia", "TB"], fontsize=7)
    ax.set_yticks(range(2), truths, fontsize=7)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "nih_external_cm.png")
    plt.close(fig)
    correct = sum(counts[(t, t)] for t in truths)
    print(f"NIH external: n={len(rows)} correct={correct} covid={sum(counts[(t,'Covid-19')] for t in truths)}")


def bangladesh():
    rows = list(csv.DictReader(open(ROOT / "research/08_final_test_bangladesh/final_rules/bangladesh_new_rule.csv")))
    truths = ["Normal", "Pneumonia"]
    cols = ["Normal", "Pneumonia", "Uncertain"]
    counts = Counter((r["truth"], r["new_decision"]) for r in rows)
    grid = [[counts[(t, c)] for c in cols] for t in truths]
    fig, ax = plt.subplots(figsize=(3.2, 1.7), dpi=300)
    ax.imshow(grid, cmap="Blues", vmin=0, vmax=max(max(g) for g in grid))
    for i, row in enumerate(grid):
        for j, v in enumerate(row):
            ax.text(j, i, str(v), ha="center", va="center", fontsize=8,
                    color="white" if v > 50 else INK)
    ax.set_xticks(range(3), ["Normal", "Pneumonia", "Deferred"], fontsize=7)
    ax.set_yticks(range(2), truths, fontsize=7)
    ax.set_xlabel("System output")
    ax.set_ylabel("True class")
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "bangladesh_pipeline_cm.png")
    plt.close(fig)
    print("Bangladesh:", grid)


def learning_curves():
    sig = [r for r in csv.DictReader(open(ROOT / "research/03_medsiglip_model/training_history.csv"))
           if r["probe"] == "multisource"]
    gem = list(csv.DictReader(open(ROOT / "research/04_medgemma_model/epoch_history.csv")))
    fig, (a, b) = plt.subplots(1, 2, figsize=(3.5, 1.95), dpi=300)
    xs = [int(r["round"]) for r in sig]
    tr = [float(r["train_loss"]) for r in sig]
    va = [float(r["val_loss"]) for r in sig]
    a.plot(xs, tr, color=BLUE, lw=1.4, marker="o", ms=2.5, label="Training")
    a.plot(xs, va, color=ORANGE, lw=1.4, marker="o", ms=2.5, label="Validation")
    k = va.index(min(va))
    a.annotate("lowest\nvalidation loss", (xs[k], va[k]), xytext=(xs[k] + 1.2, 0.315),
               fontsize=5.5, color=INK, arrowprops=dict(arrowstyle="-", lw=0.5, color=MUTED))
    a.set_title("(a) MedSigLIP head", fontsize=7)
    a.set_xlabel("Round", fontsize=6.5)
    a.set_ylabel("Loss", fontsize=6.5)
    ge = [int(r["epoch"]) for r in gem]
    b.plot(ge, [float(r["training_loss"]) for r in gem], color=BLUE, lw=1.4, label="Training")
    b.plot(ge, [float(r["validation_loss"]) for r in gem], color=ORANGE, lw=1.4, label="Validation")
    b.axhline(0.6931, color=MUTED, lw=0.7, ls="--")
    b.text(20, 0.6928, "chance level (ln 2)", fontsize=5.5, color=MUTED, ha="right", va="top")
    b.set_title("(b) MedGemma head", fontsize=7)
    b.set_xlabel("Epoch", fontsize=6.5)
    for ax in (a, b):
        ax.tick_params(labelsize=5.5)
        ax.yaxis.grid(True, color=GRID)
        ax.spines[["top", "right"]].set_visible(False)
    fig.legend(*a.get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False,
               fontsize=6, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(w_pad=1.0, rect=(0, 0, 1, 0.9))
    fig.savefig(OUT / "learning_curves.png")
    plt.close(fig)


if __name__ == "__main__":
    initial_vs_corrected()
    nih_external()
    bangladesh()
    learning_curves()
    print("figures written to", OUT)
