# ============================================================
# Test ONE model on a brand new hospital.
#
# Model : research/03_medsiglip_model/multisource_probe.pth
# Data  : 100 CheXpert pictures (Stanford), 50 Normal + 50 Pneumonia
#
# Nothing is retrained. No prompt method. No mixing with another
# model. No threshold is changed. The picture is prepared exactly
# as in training, then the probe gives its answer.
# ============================================================
import csv, json, os, sys, time
import numpy as np, torch
from torch import nn
from PIL import Image
from sklearn.metrics import roc_auc_score, roc_curve

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".."))
sys.path.insert(0, ROOT)
from backend import config
from transformers import AutoModel, AutoProcessor

DATA, OUT = sys.argv[1], sys.argv[2]
CLASSES = ["Normal", "Pneumonia"]
t0 = time.time()
def step(m): print("[%5.1fs] %s" % (time.time() - t0, m), flush=True)

rows = list(csv.DictReader(open(os.path.join(DATA, "labels.csv"))))
paths = [os.path.join(DATA, r["relative_path"]) for r in rows]
truth = np.array([r["label"] for r in rows])
step("pictures: %d  (%s)" % (len(rows), {c: int((truth==c).sum()) for c in CLASSES}))

# --- prepare each picture the same way as training ---
def prepare(path):
    with Image.open(path) as pic:
        grey = pic.convert("L")
    w, h = grey.size
    side = max(w, h)
    square = Image.new("L", (side, side), 0)
    square.paste(grey, ((side - w) // 2, (side - h) // 2))
    return square.resize((512, 512), Image.Resampling.LANCZOS).convert("RGB")

step("loading frozen MedSigLIP")
kind = torch.float32 if config.DEVICE == "cpu" else torch.float16
proc = AutoProcessor.from_pretrained(config.MEDSIGLIP_NAME)
net = AutoModel.from_pretrained(config.MEDSIGLIP_NAME, dtype=kind).to(config.DEVICE)
net.eval().requires_grad_(False)

numbers = []
for s in range(0, len(paths), 16):
    imgs = [prepare(p) for p in paths[s:s+16]]
    inp = proc(images=imgs, return_tensors="pt").to(config.DEVICE, kind)
    with torch.no_grad():
        v = net.get_image_features(**inp).pooler_output.float().cpu()
    numbers.append(torch.nn.functional.normalize(v, dim=1).numpy())
numbers = np.concatenate(numbers)
step("pictures turned into numbers")

# --- the one probe we are testing ---
ckpt = os.path.join(ROOT, "research/03_medsiglip_model/multisource_probe.pth")
saved = torch.load(ckpt, map_location="cpu", weights_only=False)
layer = nn.Linear(1152, 2); layer.load_state_dict(saved["weights"]); layer.eval()
step("probe loaded: %s trained on %d pictures, best round %d"
     % (saved["trained_on"], saved["n_train"], saved["best_epoch"]))

x = torch.tensor((numbers - saved["mean"].numpy()) / saved["std"].numpy(), dtype=torch.float32)
with torch.no_grad():
    scores = layer(x).softmax(1).numpy()
order = {c: i for i, c in enumerate(saved["classes"])}
p_normal = scores[:, order["Normal"]]
p_pneu = scores[:, order["Pneumonia"]]
guess = np.where(p_pneu > p_normal, "Pneumonia", "Normal")

# --- count ---
tp = int(((truth=="Pneumonia") & (guess=="Pneumonia")).sum())
fn = int(((truth=="Pneumonia") & (guess=="Normal")).sum())
tn = int(((truth=="Normal") & (guess=="Normal")).sum())
fp = int(((truth=="Normal") & (guess=="Pneumonia")).sum())
n = len(truth)
sens = tp/(tp+fn) if tp+fn else 0.0
spec = tn/(tn+fp) if tn+fp else 0.0
prec = tp/(tp+fp) if tp+fp else 0.0
f1 = 2*prec*sens/(prec+sens) if prec+sens else 0.0
auc = float(roc_auc_score((truth=="Pneumonia").astype(int), p_pneu))

# how sure are we of the accuracy? resample the 100 pictures
rng = np.random.default_rng(42)
spread = []
for _ in range(2000):
    pick = rng.integers(0, n, n)
    spread.append(float((guess[pick] == truth[pick]).mean()))
lo, hi = np.percentile(spread, [2.5, 97.5])

metrics = {"n": n, "accuracy": round((tp+tn)/n, 4),
           "balanced_accuracy": round((sens+spec)/2, 4),
           "accuracy_95pct_range": [round(float(lo),4), round(float(hi),4)],
           "precision": round(prec,4), "sensitivity_recall": round(sens,4),
           "specificity": round(spec,4), "f1": round(f1,4), "roc_auc": round(auc,4),
           "true_positive": tp, "false_negative": fn,
           "true_negative": tn, "false_positive": fp,
           "confusion_matrix": {"rows_are_truth": ["Normal","Pneumonia"],
                                "columns_are_guess": ["Normal","Pneumonia"],
                                "values": [[tn, fp],[fn, tp]]},
           "model": os.path.relpath(ckpt, ROOT),
           "model_trained_on": saved["trained_on"], "model_train_size": saved["n_train"],
           "dataset": "CheXpert (Stanford Hospital), 50 Normal + 50 Pneumonia, 100 patients",
           "preprocessing": "grey, centred black square, 512x512 Lanczos, PNG - same as training",
           "what_was_not_done": ["no retraining", "no threshold change",
                                 "no prompt classification", "no mixing with another model"]}
json.dump(metrics, open(os.path.join(OUT, "metrics.json"), "w"), indent=2)

with open(os.path.join(OUT, "individual_predictions.csv"), "w", newline="") as f:
    cols = ["filename","patient_id","age","sex","view","truth","guess","correct",
            "score_normal","score_pneumonia","chexpert_path"]
    w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
    for i, r in enumerate(rows):
        w.writerow({"filename": r["filename"], "patient_id": r["patient_id"], "age": r["age"],
                    "sex": r["sex"], "view": r["view"], "truth": truth[i], "guess": guess[i],
                    "correct": int(guess[i]==truth[i]),
                    "score_normal": round(float(p_normal[i]),4),
                    "score_pneumonia": round(float(p_pneu[i]),4),
                    "chexpert_path": r["chexpert_path"]})

fpr, tpr, _ = roc_curve((truth=="Pneumonia").astype(int), p_pneu)
with open(os.path.join(OUT, "roc_points.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["false_positive_rate","true_positive_rate"])
    for a, b in zip(fpr, tpr): w.writerow([round(float(a),4), round(float(b),4)])

print()
print("accuracy            %.4f   (95%% range %.4f to %.4f)" % (metrics["accuracy"], lo, hi))
print("balanced accuracy   %.4f" % metrics["balanced_accuracy"])
print("precision           %.4f" % prec)
print("sensitivity         %.4f   (%d of %d pneumonia found)" % (sens, tp, tp+fn))
print("specificity         %.4f   (%d of %d healthy kept)" % (spec, tn, tn+fp))
print("F1                  %.4f" % f1)
print("ROC-AUC             %.4f" % auc)
print()
print("                 said Normal   said Pneumonia")
print("really Normal     %6d        %6d" % (tn, fp))
print("really Pneumonia  %6d        %6d" % (fn, tp))
step("saved metrics.json, individual_predictions.csv, roc_points.csv")
