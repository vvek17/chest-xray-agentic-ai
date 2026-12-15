# ============================================================
# Pictures and score charts for the investigation.
#  1. where the pneumonia scores fall for right and wrong cases
#  2. a grid of example X-rays with their scores
#  3. region maps: hide part of the lung, see what the score does
# ============================================================
import csv, json, os, sys
import numpy as np, torch
from torch import nn
from PIL import Image, ImageDraw, ImageStat
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".."))
DATA = os.path.dirname(ROOT) + "/Chest_X-ray_CheXpert_Unseen"
OUT = ROOT + "/results/normal_misclassification_analysis"
sys.path.insert(0, ROOT)
from backend import config
from transformers import AutoModel, AutoProcessor

rows = [r for r in csv.DictReader(open(OUT + "/normal_images_measured.csv"))]
pneu = [r for r in csv.DictReader(open(ROOT + "/research/06_chexpert_check/chexpert_test/individual_predictions.csv"))
        if r["truth"] == "Pneumonia"]
wrong = sorted([r for r in rows if r["correct"]=="0"], key=lambda r: -float(r["score_pneumonia"]))
right = sorted([r for r in rows if r["correct"]=="1"], key=lambda r: float(r["score_pneumonia"]))

# ---------- 1. score chart ----------
fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
w = [float(r["score_pneumonia"]) for r in wrong]
g = [float(r["score_pneumonia"]) for r in right]
p = [float(r["score_pneumonia"]) for r in pneu]
bins = np.linspace(0, 1, 26)
ax[0].hist(g, bins=bins, alpha=.75, label="healthy, called healthy (30)", color="#2a7fb8")
ax[0].hist(w, bins=bins, alpha=.75, label="healthy, called pneumonia (20)", color="#d1495b")
ax[0].axvline(.5, color="k", ls="--", lw=1.2, label="deciding line 0.5")
ax[0].set_xlabel("pneumonia score"); ax[0].set_ylabel("number of pictures")
ax[0].set_title("The 50 healthy CheXpert X-rays"); ax[0].legend(fontsize=8)
ax[1].hist(g + w, bins=bins, alpha=.75, label="really healthy (50)", color="#2a7fb8")
ax[1].hist(p, bins=bins, alpha=.6, label="really pneumonia (50)", color="#e8903a")
ax[1].axvline(.5, color="k", ls="--", lw=1.2, label="deciding line 0.5")
ax[1].set_xlabel("pneumonia score"); ax[1].set_title("All 100 pictures"); ax[1].legend(fontsize=8)
fig.tight_layout(); fig.savefig(OUT + "/figures/score_distribution.png", dpi=150); plt.close(fig)
print("saved score_distribution.png")

# how many healthy pictures would be saved by moving the line (we are NOT moving it)
whatif = []
for line in [0.5, 0.6, 0.7, 0.8, 0.9]:
    tn = sum(1 for s in g + w if s < line); fp = 50 - tn
    tp = sum(1 for s in p if s >= line); fn = 50 - tp
    whatif.append({"line": line, "healthy_kept": tn, "false_alarms": fp,
                   "pneumonia_found": tp, "pneumonia_missed": fn,
                   "balanced_accuracy": round((tp/50 + tn/50)/2, 4)})
json.dump({"note": "What WOULD happen at other deciding lines. Nothing was changed. "
                   "Choosing a line using this test set would be cheating; it must be "
                   "chosen on separate data.",
           "rows": whatif}, open(OUT + "/threshold_what_if.json", "w"), indent=2)
print("deciding line  healthy kept  false alarms  pneumonia found  balanced accuracy")
for r in whatif:
    print("     %.1f           %2d/50          %2d           %2d/50            %.4f"
          % (r["line"], r["healthy_kept"], r["false_alarms"], r["pneumonia_found"], r["balanced_accuracy"]))

# ---------- 2. example grid ----------
def prepare(path):
    with Image.open(path) as pic: gr = pic.convert("L")
    w_, h_ = gr.size; s = max(w_, h_)
    sq = Image.new("L", (s, s), 0); sq.paste(gr, ((s-w_)//2, (s-h_)//2))
    return sq.resize((512, 512), Image.Resampling.LANCZOS)

fig, axes = plt.subplots(2, 6, figsize=(16, 6))
for j, r in enumerate(wrong[:6]):
    im = prepare(os.path.join(DATA, "Normal", r["filename"]))
    axes[0, j].imshow(im, cmap="gray"); axes[0, j].axis("off")
    axes[0, j].set_title("WRONG  score %.2f\nage %s %s %s" %
        (float(r["score_pneumonia"]), r["age"], r["sex"][:1], r["view"]), fontsize=8, color="#d1495b")
for j, r in enumerate(right[:6]):
    im = prepare(os.path.join(DATA, "Normal", r["filename"]))
    axes[1, j].imshow(im, cmap="gray"); axes[1, j].axis("off")
    axes[1, j].set_title("right  score %.2f\nage %s %s %s" %
        (float(r["score_pneumonia"]), r["age"], r["sex"][:1], r["view"]), fontsize=8, color="#2a7fb8")
fig.suptitle("Healthy CheXpert X-rays: worst mistakes (top) and most confident correct (bottom)", fontsize=11)
fig.tight_layout(); fig.savefig(OUT + "/figures/example_comparison.png", dpi=140); plt.close(fig)
print("saved example_comparison.png")

# ---------- 3. region maps ----------
kind = torch.float32 if config.DEVICE=="cpu" else torch.float16
proc = AutoProcessor.from_pretrained(config.MEDSIGLIP_NAME)
net = AutoModel.from_pretrained(config.MEDSIGLIP_NAME, dtype=kind).to(config.DEVICE)
net.eval().requires_grad_(False)
saved = torch.load(ROOT + "/research/03_medsiglip_model/multisource_probe.pth",
                   map_location="cpu", weights_only=False)
layer = nn.Linear(1152, 2); layer.load_state_dict(saved["weights"]); layer.eval()
idx = {c: i for i, c in enumerate(saved["classes"])}

def score_batch(images):
    inp = proc(images=[im.convert("RGB") for im in images], return_tensors="pt").to(config.DEVICE, kind)
    with torch.no_grad():
        v = net.get_image_features(**inp).pooler_output.float().cpu()
    v = torch.nn.functional.normalize(v, dim=1).numpy()
    x = torch.tensor((v - saved["mean"].numpy())/saved["std"].numpy(), dtype=torch.float32)
    with torch.no_grad(): s = layer(x).softmax(1).numpy()
    return s[:, idx["Pneumonia"]]

def region_map(img):
    base = float(score_batch([img])[0])
    grid, W = 4, img.size[0]
    fill = int(ImageStat.Stat(img).mean[0])
    masked, boxes = [], []
    for a in range(grid):
        for b in range(grid):
            x0, x1 = b*W//grid, (b+1)*W//grid
            y0, y1 = a*W//grid, (a+1)*W//grid
            m = img.copy(); ImageDraw.Draw(m).rectangle((x0, y0, x1-1, y1-1), fill=fill)
            masked.append(m); boxes.append((x0, y0, x1, y1))
    drops = base - score_batch(masked)
    return base, np.array(drops).reshape(grid, grid)

picks = [("worst mistake", wrong[0]), ("2nd worst mistake", wrong[1]),
         ("most confident correct", right[0]), ("2nd most confident", right[1])]
fig, axes = plt.subplots(2, 4, figsize=(15, 7.5))
summary = []
for j, (tag, r) in enumerate(picks):
    img = prepare(os.path.join(DATA, "Normal", r["filename"]))
    base, drops = region_map(img)
    axes[0, j].imshow(img, cmap="gray"); axes[0, j].axis("off")
    axes[0, j].set_title("%s\n%s  score %.2f" % (tag, r["filename"][:18], base), fontsize=8)
    lim = max(abs(drops).max(), 1e-6)
    hm = axes[1, j].imshow(drops, cmap="coolwarm", vmin=-lim, vmax=lim)
    axes[1, j].set_xticks(range(4)); axes[1, j].set_yticks(range(4))
    axes[1, j].set_title("score change when a block is hidden", fontsize=8)
    plt.colorbar(hm, ax=axes[1, j], fraction=.046)
    summary.append({"case": tag, "file": r["filename"], "pneumonia_score": round(base, 4),
                    "biggest_drop_block_row": int(np.unravel_index(drops.argmax(), drops.shape)[0]) + 1,
                    "biggest_drop_block_col": int(np.unravel_index(drops.argmax(), drops.shape)[1]) + 1,
                    "biggest_drop_value": round(float(drops.max()), 4),
                    "grid": [[round(float(v), 4) for v in row] for row in drops]})
fig.suptitle("Hiding one block at a time. Red = hiding it LOWERED the pneumonia score "
             "(that block pushed the score up).", fontsize=10)
fig.tight_layout(); fig.savefig(OUT + "/figures/region_maps.png", dpi=140); plt.close(fig)
json.dump({"warning": "These maps show which areas change the score. They do NOT show a "
                      "medical abnormality and must not be read as one.",
           "cases": summary}, open(OUT + "/region_map_results.json", "w"), indent=2)
print("saved region_maps.png")
for s in summary:
    print("  %-24s score %.2f  biggest effect at row %d col %d (%.3f)"
          % (s["case"], s["pneumonia_score"], s["biggest_drop_block_row"],
             s["biggest_drop_block_col"], s["biggest_drop_value"]))
