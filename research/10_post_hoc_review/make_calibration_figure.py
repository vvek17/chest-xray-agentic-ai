"""Figure for the paper: MedGemma margins and calibration on the Bangladesh test. Read only.

Run from chest-xray-pneumonia/:  python research/10_post_hoc_review/make_calibration_figure.py
Writes paper/figures/bangladesh_calibration.png
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "paper" / "figures" / "bangladesh_calibration.png"
BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({"font.family": "serif", "font.size": 7, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})

records = [json.loads(line) for line in open(ROOT / "research/08_final_test_bangladesh/first_run/bangladesh_pipeline_results.jsonl")]
margin = {"Normal": [], "Pneumonia": []}
points = {"MedSigLIP": [], "MedGemma": []}
for d in records:
    pred = d["pipeline"]["predictions"]
    label = d["reference_label"]
    margin[label].append(pred["MedGemma"]["logits"]["Pneumonia"] - pred["MedGemma"]["logits"]["Normal"])
    for model in points:
        p = pred[model]["calibrated_scores"]["Pneumonia"]
        points[model].append((max(p, 1 - p), (p >= 0.5) == (label == "Pneumonia")))

fig, (a, b) = plt.subplots(1, 2, figsize=(3.5, 1.75), dpi=300)
bins = [i * 0.005 - 0.04 for i in range(20)]
a.hist(margin["Normal"], bins=bins, color=BLUE, alpha=0.75, label="Normal", zorder=3)
a.hist(margin["Pneumonia"], bins=bins, color=ORANGE, alpha=0.75, label="Pneumonia", zorder=3)
a.axvline(0, color=INK, lw=0.6)
a.set_xlabel("MedGemma logit margin")
a.set_ylabel("Images")
a.set_title("(a) Raw margins", fontsize=7)
a.set_ylim(0, 27)
a.legend(frameon=False, fontsize=5.5, loc="upper left", ncol=2, handlelength=1, columnspacing=0.8)
a.yaxis.grid(True, color=GRID, zorder=0)

edges = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0001]
for model, colour in (("MedSigLIP", BLUE), ("MedGemma", ORANGE)):
    xs, ys = [], []
    for lo, hi in zip(edges, edges[1:]):
        cell = [(c, h) for c, h in points[model] if lo <= c < hi]
        if len(cell) >= 5:
            xs.append(sum(c for c, _ in cell) / len(cell))
            ys.append(sum(h for _, h in cell) / len(cell))
    b.plot(xs, ys, marker="o", ms=2.5, lw=1, color=colour, label=model)
b.plot([0.5, 1], [0.5, 1], ls="--", lw=0.6, color=MUTED, label="Perfect")
b.set_xlim(0.5, 1)
b.set_ylim(0.2, 1)
b.set_xlabel("Calibrated confidence")
b.set_ylabel("Accuracy")
b.set_title("(b) Reliability", fontsize=7)
b.legend(frameon=False, fontsize=5.5, loc="upper left")
b.grid(True, color=GRID)
for ax in (a, b):
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(pad=0.3)
fig.savefig(OUT)
print("saved", OUT)
