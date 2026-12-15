# ============================================================
# Test three probes on several sets of pictures.
#
#   old probe    : the one already in the project (2-class)
#   control probe: new, trained on Guangzhou only
#   multisource  : new, trained on Guangzhou + NIH
#
# Each probe is given pictures prepared the way it was trained.
# We also run the old probe on tidied pictures, so we can see
# how much is caused by the tidying alone.
# ============================================================
import csv, json, os, sys, io
import numpy as np
import torch
from torch import nn
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".."))
sys.path.insert(0, ROOT)
from backend import config
from backend.clean_image import clean_xray
from transformers import AutoModel, AutoProcessor

OUT_DIR = sys.argv[1]
CLASSES = ["Normal", "Pneumonia"]

# ---------- prepare a picture, the two different ways ----------
def tidy_way(path):
    """Grey, black square, 512x512 - the new way."""
    with Image.open(path) as pic:
        grey = pic.convert("L")
    w, h = grey.size
    side = max(w, h)
    square = Image.new("L", (side, side), 0)
    square.paste(grey, ((side - w) // 2, (side - h) // 2))
    return square.resize((512, 512), Image.Resampling.LANCZOS).convert("RGB")

def original_way(path):
    """The project's existing cleaner - the old way."""
    return clean_xray(path)

# ---------- load MedSigLIP once ----------
print("loading frozen MedSigLIP ...")
kind = torch.float32 if config.DEVICE == "cpu" else torch.float16
processor = AutoProcessor.from_pretrained(config.MEDSIGLIP_NAME)
backbone = AutoModel.from_pretrained(config.MEDSIGLIP_NAME, dtype=kind).to(config.DEVICE)
backbone.eval().requires_grad_(False)

def picture_numbers(paths, how):
    """Turn a list of pictures into rows of 1,152 numbers."""
    out = []
    for start in range(0, len(paths), 16):
        images = [how(p) for p in paths[start:start + 16]]
        inputs = processor(images=images, return_tensors="pt").to(config.DEVICE, kind)
        with torch.no_grad():
            nums = backbone.get_image_features(**inputs).pooler_output.float().cpu()
        out.append(torch.nn.functional.normalize(nums, dim=1).numpy())
    return np.concatenate(out)

# the four short sentences the prompt method compares against
def text_numbers():
    words = [config.CLASS_DESCRIPTIONS[c] for c in config.CLASS_NAMES]
    tokens = processor(text=words, padding="max_length", truncation=True, return_tensors="pt")
    with torch.no_grad():
        feats = backbone.get_text_features(**tokens.to(config.DEVICE)).pooler_output.float().cpu()
    return torch.nn.functional.normalize(feats, dim=1)

TEXT = text_numbers()

# ---------- load the probes ----------
def load_probe(path):
    saved = torch.load(path, map_location="cpu", weights_only=False)
    classes = saved.get("classes", config.CLASS_NAMES)
    layer = nn.Linear(1152, len(classes))
    layer.load_state_dict(saved["weights"])
    layer.eval()
    return {"layer": layer, "classes": list(classes),
            "mean": saved["mean"], "std": saved["std"], "name": os.path.basename(path)}

probes = {
    "old_2class":  load_probe(os.path.join(ROOT, "models/probe_medsiglip-448_2class.pth")),
    "control":     load_probe(os.path.join(OUT_DIR, "guangzhou_control_probe.pth")),
    "multisource": load_probe(os.path.join(OUT_DIR, "multisource_probe.pth")),
}
for k, v in probes.items():
    print("probe %-12s classes=%s" % (k, v["classes"]))

def probe_guesses(probe, numbers):
    """Give each picture a Normal score and a Pneumonia score."""
    scaled = torch.tensor((numbers - probe["mean"].numpy()) / probe["std"].numpy(), dtype=torch.float32)
    with torch.no_grad():
        scores = probe["layer"](scaled).softmax(dim=1).numpy()
    cols = {c: i for i, c in enumerate(probe["classes"])}
    two = np.stack([scores[:, cols["Normal"]], scores[:, cols["Pneumonia"]]], axis=1)
    return two / two.sum(axis=1, keepdims=True)

def prompt_guesses(numbers):
    """The no-training method: which sentence is the picture closest to?"""
    img = torch.tensor(numbers, dtype=torch.float32)
    close = img @ TEXT.T
    scores = (close * backbone.logit_scale.float().exp().cpu()).softmax(dim=1).numpy()
    cols = {c: i for i, c in enumerate(config.CLASS_NAMES)}
    two = np.stack([scores[:, cols["Normal"]], scores[:, cols["Pneumonia"]]], axis=1)
    return two / two.sum(axis=1, keepdims=True)

# ---------- score keeping ----------
def measure(truth, guess):
    tp = int(((truth == "Pneumonia") & (guess == "Pneumonia")).sum())
    fn = int(((truth == "Pneumonia") & (guess == "Normal")).sum())
    tn = int(((truth == "Normal") & (guess == "Normal")).sum())
    fp = int(((truth == "Normal") & (guess == "Pneumonia")).sum())
    n = len(truth)
    recall = tp / (tp + fn) if tp + fn else 0.0
    spec = tn / (tn + fp) if tn + fp else 0.0
    prec = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * prec * recall / (prec + recall) if prec + recall else 0.0
    return {"n": n, "accuracy": round((tp + tn) / n, 4),
            "balanced_accuracy": round((recall + spec) / 2, 4),
            "precision": round(prec, 4), "pneumonia_recall": round(recall, 4),
            "normal_specificity": round(spec, 4), "f1": round(f1, 4),
            "tp": tp, "fn": fn, "tn": tn, "fp": fp}

print("ready")

# ============================================================
# Collect the sets of pictures we will test on.
# Each one is a list of (file path, true label).
# ============================================================
def load_test_sets():
    sets = {}

    # 1. the project's own original test pictures
    original = []
    for label in CLASSES:
        folder = os.path.dirname(ROOT) + "/Chest_X-ray/Testing/" + label
        for name in sorted(os.listdir(folder)):
            if name.lower().endswith((".png", ".jpg", ".jpeg")):
                original.append((os.path.join(folder, name), label))
    sets["original_internal_test"] = original

    # 2. the new held-out test pictures (already tidied on disk)
    rows = list(csv.DictReader(open(os.path.join(OUT_DIR, "dataset_manifest.csv"))))
    sets["new_multisource_test"] = [(r["new_path"], r["label"])
                                    for r in rows if r["split"] == "test" and r["role"] == "main"]

    # 3 and 4. Indiana: the exact 40 used before, and all 80
    iu_folder = os.path.join(ROOT, "data/external/IU_Indiana")
    labels_80 = {r["filename"]: r["label"]
                 for r in csv.DictReader(open(os.path.join(iu_folder, "labels.csv")))}
    def iu_path(name, label):
        return os.path.join(iu_folder, label, name)
    sets["indiana_80"] = [(iu_path(n, l), l) for n, l in sorted(labels_80.items())]
    forty = list(csv.DictReader(open(os.path.join(ROOT, "research/01_old_experiment/indiana_pipeline_test/pipeline_results.csv"))))
    sets["indiana_40"] = [(iu_path(r["filename"], r["ground_truth"]), r["ground_truth"]) for r in forty]

    # 5. the NIH pictures already kept aside for testing
    nih = []
    for r in csv.DictReader(open(os.path.join(ROOT, "data/external/NIH/manifest.csv"))):
        p = os.path.join(ROOT, "data/external/NIH", r["class"], r["image_id"] + ".png")
        if os.path.exists(p):
            nih.append((p, r["class"]))
    for part in ("dev", "validation", "final_test"):
        f = os.path.join(ROOT, "data/external/NIH_development/manifests", part + ".csv")
        if os.path.exists(f):
            for r in csv.DictReader(open(f)):
                if os.path.exists(r["path"]) and r["true_label"] in CLASSES:
                    nih.append((r["path"], r["true_label"]))
    seen, unique = set(), []
    for p, l in nih:
        if p not in seen:
            seen.add(p); unique.append((p, l))
    sets["nih_existing_eval"] = unique

    for name, items in sets.items():
        counts = {c: sum(1 for _, l in items if l == c) for c in CLASSES}
        print("test set %-24s %5d pictures  %s" % (name, len(items), counts))
    return sets


# ============================================================
# Run everything and write the results.
# ============================================================
test_sets = load_test_sets()
results, per_picture = [], []

for set_name, items in test_sets.items():
    paths = [p for p, _ in items]
    truth = np.array([l for _, l in items])

    # The new probes were trained on tidied pictures, so they see tidied ones.
    # The old probe was trained the old way, so it sees the old preparation.
    # We also run the old probe on tidied pictures, to separate the two effects.
    numbers = {}
    for how_name, how in (("tidied", tidy_way), ("original", original_way)):
        print("preparing %s pictures the %s way ..." % (set_name, how_name), flush=True)
        numbers[how_name] = picture_numbers(paths, how)

    jobs = [("old_2class", "original"), ("old_2class", "tidied"),
            ("control", "tidied"), ("multisource", "tidied")]
    for probe_name, how_name in jobs:
        scores = probe_guesses(probes[probe_name], numbers[how_name])
        guess = np.array([CLASSES[i] for i in scores.argmax(axis=1)])
        line = measure(truth, guess)
        line.update({"test_set": set_name, "probe": probe_name, "preparation": how_name,
                     "arm": "probe only"})
        results.append(line)
        for i, (p, t) in enumerate(items):
            per_picture.append({"test_set": set_name, "probe": probe_name,
                                "preparation": how_name, "file": os.path.basename(p),
                                "truth": t, "guess": guess[i],
                                "score_normal": round(float(scores[i, 0]), 4),
                                "score_pneumonia": round(float(scores[i, 1]), 4),
                                "correct": int(guess[i] == t)})

    # The prompt method (no training at all), and probe+prompt mixed 50/50.
    prompt_scores = prompt_guesses(numbers["tidied"])
    prompt_guess = np.array([CLASSES[i] for i in prompt_scores.argmax(axis=1)])
    line = measure(truth, prompt_guess)
    line.update({"test_set": set_name, "probe": "prompt only", "preparation": "tidied",
                 "arm": "prompt only"})
    results.append(line)

    for probe_name in ("old_2class", "control", "multisource"):
        how_name = "original" if probe_name == "old_2class" else "tidied"
        mixed = (probe_guesses(probes[probe_name], numbers[how_name]) + prompt_scores) / 2
        mixed_guess = np.array([CLASSES[i] for i in mixed.argmax(axis=1)])
        line = measure(truth, mixed_guess)
        line.update({"test_set": set_name, "probe": probe_name, "preparation": how_name,
                     "arm": "probe + prompt 50/50"})
        results.append(line)

columns = ["test_set", "probe", "preparation", "arm", "n", "accuracy", "balanced_accuracy",
           "precision", "pneumonia_recall", "normal_specificity", "f1", "tp", "fn", "tn", "fp"]
with open(os.path.join(OUT_DIR, "results.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=columns); w.writeheader()
    for r in results:
        w.writerow({k: r.get(k, "") for k in columns})
with open(os.path.join(OUT_DIR, "individual_predictions.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(per_picture[0].keys()))
    w.writeheader(); w.writerows(per_picture)

print("\n%-24s %-12s %-10s %-22s %5s %8s %8s %8s" %
      ("test set", "probe", "prep", "arm", "n", "acc", "recall", "spec"))
for r in results:
    print("%-24s %-12s %-10s %-22s %5d %8.4f %8.4f %8.4f" %
          (r["test_set"], r["probe"], r["preparation"], r["arm"], r["n"],
           r["accuracy"], r["pneumonia_recall"], r["normal_specificity"]))
print("\nsaved results.csv and individual_predictions.csv in", OUT_DIR)
