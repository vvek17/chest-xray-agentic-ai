# ============================================================
# Why did the model call 20 of 50 healthy CheXpert pictures
# "pneumonia"?  We compare the 20 wrong ones against the 30
# right ones on everything we can measure.
#
# For each measurement we report both group averages and a
# p-value. A small p-value (under 0.05) means the difference is
# unlikely to be luck. With 20 against 30 pictures, only large
# differences will show up.
# ============================================================
import csv, json, os, sys
import numpy as np
from PIL import Image
from scipy.fft import dctn
from scipy.stats import mannwhitneyu, fisher_exact

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".."))
DATA = os.path.dirname(ROOT) + "/Chest_X-ray_CheXpert_Unseen"
OUT = ROOT + "/results/normal_misclassification_analysis"

rows = [r for r in csv.DictReader(open(OUT + "/predictions_with_all_labels.csv"))
        if r["truth"] == "Normal"]
wrong = [r for r in rows if r["correct"] == "0"]
right = [r for r in rows if r["correct"] == "1"]
print("healthy pictures: %d called pneumonia (wrong), %d called normal (right)"
      % (len(wrong), len(right)))

# ---------- measure each picture ----------
def measure_picture(path):
    with Image.open(path) as im:
        grey = im.convert("L")
        w, h = grey.size
    a = np.asarray(grey, dtype=np.float64) / 255.0
    # sharpness: how much detail is in the picture
    small = np.asarray(grey.resize((256, 256), Image.Resampling.LANCZOS), dtype=np.float64)
    lap = (np.roll(small,1,0) + np.roll(small,-1,0) + np.roll(small,1,1)
           + np.roll(small,-1,1) - 4*small)[1:-1, 1:-1]
    return {"width": w, "height": h, "aspect_ratio": w / h, "pixels": w * h,
            "brightness": float(a.mean()), "contrast": float(a.std()),
            "sharpness": float(lap.var()),
            "very_dark_share": float((a < 0.05).mean()),     # black borders
            "very_bright_share": float((a > 0.95).mean()),   # metal, tubes, labels
            "padding_share": float(1 - min(w, h) / max(w, h))}  # black added to make a square

for r in rows:
    r.update(measure_picture(os.path.join(DATA, r["truth"], r["filename"])))

# ---------- how far is each picture from what the model was trained on ----------
feats = np.load(ROOT + "/research/03_medsiglip_model/features.npz", allow_pickle=True)
train_vec = {p: feats["features"][i] for i, p in enumerate(feats["paths"])}
man = list(csv.DictReader(open(ROOT + "/research/03_medsiglip_model/dataset_manifest.csv")))
train_rows = [m for m in man if m["split"] == "train" and m["role"] == "main"]
centre = {}
for label in ("Normal", "Pneumonia"):
    vecs = np.stack([train_vec[m["new_path"]] for m in train_rows if m["label"] == label])
    centre[label] = vecs.mean(axis=0)
    centre[label] /= np.linalg.norm(centre[label])
train_all = np.stack([train_vec[m["new_path"]] for m in train_rows])

# turn the CheXpert pictures into numbers the same way
import torch
sys.path.insert(0, ROOT)
from backend import config
from transformers import AutoModel, AutoProcessor
kind = torch.float32 if config.DEVICE == "cpu" else torch.float16
proc = AutoProcessor.from_pretrained(config.MEDSIGLIP_NAME)
net = AutoModel.from_pretrained(config.MEDSIGLIP_NAME, dtype=kind).to(config.DEVICE)
net.eval().requires_grad_(False)

def prepare(path):
    with Image.open(path) as pic: g = pic.convert("L")
    w, h = g.size; s = max(w, h)
    sq = Image.new("L", (s, s), 0); sq.paste(g, ((s-w)//2, (s-h)//2))
    return sq.resize((512, 512), Image.Resampling.LANCZOS).convert("RGB")

paths = [os.path.join(DATA, r["truth"], r["filename"]) for r in rows]
vecs = []
for s in range(0, len(paths), 16):
    imgs = [prepare(p) for p in paths[s:s+16]]
    inp = proc(images=imgs, return_tensors="pt").to(config.DEVICE, kind)
    with torch.no_grad():
        v = net.get_image_features(**inp).pooler_output.float().cpu()
    vecs.append(torch.nn.functional.normalize(v, dim=1).numpy())
vecs = np.concatenate(vecs)
np.savez_compressed(OUT + "/chexpert_normal_embeddings.npz",
                    features=vecs, files=np.array([r["filename"] for r in rows]))

for i, r in enumerate(rows):
    v = vecs[i]
    r["closeness_to_training_normal"] = float(v @ centre["Normal"])
    r["closeness_to_training_pneumonia"] = float(v @ centre["Pneumonia"])
    r["normal_minus_pneumonia_closeness"] = r["closeness_to_training_normal"] - r["closeness_to_training_pneumonia"]
    r["closeness_to_nearest_training_picture"] = float((train_all @ v).max())

# ---------- compare the two groups ----------
wrong = [r for r in rows if r["correct"] == "0"]
right = [r for r in rows if r["correct"] == "1"]

NUMBERS = ["score_pneumonia", "age", "width", "height", "aspect_ratio", "pixels",
           "brightness", "contrast", "sharpness", "very_dark_share", "very_bright_share",
           "padding_share", "closeness_to_training_normal", "closeness_to_training_pneumonia",
           "normal_minus_pneumonia_closeness", "closeness_to_nearest_training_picture"]

results = []
print()
print("%-38s %12s %12s %10s" % ("measurement", "wrong (20)", "right (30)", "p-value"))
print("-" * 76)
for name in NUMBERS:
    a = np.array([float(r[name]) for r in wrong])
    b = np.array([float(r[name]) for r in right])
    p = float(mannwhitneyu(a, b, alternative="two-sided").pvalue)
    mark = "  <-- different" if p < 0.05 else ""
    print("%-38s %12.4f %12.4f %10.4f%s" % (name, np.median(a), np.median(b), p, mark))
    results.append({"measurement": name, "wrong_median": round(float(np.median(a)), 4),
                    "right_median": round(float(np.median(b)), 4),
                    "wrong_mean": round(float(a.mean()), 4), "right_mean": round(float(b.mean()), 4),
                    "p_value": round(p, 4), "looks_different": p < 0.05})

print()
print("%-38s %12s %12s %10s" % ("yes/no feature", "wrong (20)", "right (30)", "p-value"))
print("-" * 76)
YESNO = [("sex is Male", lambda r: r["sex"] == "Male"),
         ("view is AP", lambda r: r["view"] == "AP"),
         ("has support devices", lambda r: r["chexpert_Support_Devices"] in ("present", "uncertain"))]
for name, test in YESNO:
    wa = sum(1 for r in wrong if test(r)); ra = sum(1 for r in right if test(r))
    table = [[wa, len(wrong) - wa], [ra, len(right) - ra]]
    p = float(fisher_exact(table).pvalue)
    mark = "  <-- different" if p < 0.05 else ""
    print("%-38s %9d/%d %9d/%d %10.4f%s" % (name, wa, len(wrong), ra, len(right), p, mark))
    results.append({"measurement": name, "wrong_median": "%d/%d" % (wa, len(wrong)),
                    "right_median": "%d/%d" % (ra, len(right)), "wrong_mean": "", "right_mean": "",
                    "p_value": round(p, 4), "looks_different": p < 0.05})

with open(OUT + "/group_comparison.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(results[0].keys())); w.writeheader(); w.writerows(results)
with open(OUT + "/normal_images_measured.csv", "w", newline="") as f:
    keys = list(rows[0].keys())
    w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
print()
print("saved group_comparison.csv and normal_images_measured.csv")
