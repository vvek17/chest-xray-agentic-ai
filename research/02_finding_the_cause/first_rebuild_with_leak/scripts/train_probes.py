# ============================================================
# Train two small classifiers (called "probes").
#
# MedSigLIP is FROZEN. It never learns anything here.
# All it does is turn each picture into 1,152 numbers.
# Then one small layer learns to read those numbers.
#
# Probe 2 "control"    : trained on Guangzhou pictures only.
# Probe 3 "multisource": trained on Guangzhou AND NIH pictures.
#
# Both get the same amount of training data (1,400 pictures)
# and the same validation pictures, so the comparison is fair.
# The only difference is where the pictures came from.
# ============================================================
import csv, json, os, sys, time
import numpy as np
import torch
from torch import nn
from PIL import Image

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..")))
from backend import config
from transformers import AutoModel, AutoProcessor

MANIFEST = sys.argv[1]
OUT_DIR  = sys.argv[2]
CLASSES  = ["Normal", "Pneumonia"]
SEED     = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

rows = list(csv.DictReader(open(MANIFEST)))
print("pictures available:", len(rows))

# ---------- Step 1: turn every picture into 1,152 numbers ----------
cache_file = os.path.join(OUT_DIR, "features.npz")
if os.path.exists(cache_file):
    saved = np.load(cache_file, allow_pickle=True)
    features = saved["features"]
    paths = list(saved["paths"])
    print("loaded saved numbers for", len(paths), "pictures")
else:
    print("loading frozen MedSigLIP ...")
    kind = torch.float32 if config.DEVICE == "cpu" else torch.float16
    processor = AutoProcessor.from_pretrained(config.MEDSIGLIP_NAME)
    backbone = AutoModel.from_pretrained(config.MEDSIGLIP_NAME, dtype=kind).to(config.DEVICE)
    backbone.eval().requires_grad_(False)          # frozen: never learns

    paths, pieces = [], []
    batch = 16
    started = time.time()
    for start in range(0, len(rows), batch):
        chunk = rows[start:start + batch]
        images = [Image.open(r["new_path"]).convert("RGB") for r in chunk]
        inputs = processor(images=images, return_tensors="pt").to(config.DEVICE, kind)
        with torch.no_grad():
            numbers = backbone.get_image_features(**inputs).pooler_output.float().cpu()
        numbers = torch.nn.functional.normalize(numbers, dim=1)   # same length for all
        pieces.append(numbers.numpy())
        paths += [r["new_path"] for r in chunk]
        for im in images:
            im.close()
        if (start // batch) % 10 == 0:
            done = start + len(chunk)
            print("   %d/%d pictures (%.0fs)" % (done, len(rows), time.time() - started), flush=True)
    features = np.concatenate(pieces)
    np.savez_compressed(cache_file, features=features, paths=np.array(paths))
    print("saved numbers to", cache_file)

where = {p: i for i, p in enumerate(paths)}

# ---------- Step 2: decide which pictures each probe may learn from ----------
def pick(keep):
    chosen = [r for r in rows if keep(r)]
    X = features[[where[r["new_path"]] for r in chosen]]
    y = np.array([CLASSES.index(r["label"]) for r in chosen])
    return X, y, chosen

# the multisource probe: the 1,400 main training pictures (both hospitals)
X_multi, y_multi, rows_multi = pick(lambda r: r["split"] == "train" and r["role"] == "main")
# the control probe: Guangzhou only, same total size
X_ctrl, y_ctrl, rows_ctrl = pick(lambda r: r["split"] == "train" and r["source"] == "Guangzhou")
# both are checked on exactly the same validation pictures
X_val, y_val, rows_val = pick(lambda r: r["split"] == "val" and r["role"] == "main")

for name, rs in (("multisource", rows_multi), ("control", rows_ctrl), ("validation", rows_val)):
    counts = {}
    for r in rs:
        counts[(r["source"], r["label"])] = counts.get((r["source"], r["label"]), 0) + 1
    print("%-12s %4d pictures  %s" % (name, len(rs), counts))


# ---------- Step 3: train one small layer ----------
def train_one(X_train, y_train, name):
    """Train for 10 rounds. Keep the round that did best on validation."""
    # Put the numbers on the same scale, using TRAINING pictures only.
    middle = X_train.mean(axis=0)
    spread = X_train.std(axis=0) + 1e-6

    def scale(X):
        return torch.tensor((X - middle) / spread, dtype=torch.float32)

    train_X, train_y = scale(X_train), torch.tensor(y_train)
    val_X, val_y = scale(X_val), torch.tensor(y_val)

    layer = nn.Linear(1152, 2)
    optimiser = torch.optim.Adam(layer.parameters(), lr=0.001)
    loss_rule = nn.CrossEntropyLoss()

    best_score, best_round, best_weights, history = -1, 0, None, []
    order = np.arange(len(train_y))
    for round_number in range(1, 11):
        layer.train()
        np.random.shuffle(order)
        total_loss = 0.0
        for start in range(0, len(order), 128):
            picked = order[start:start + 128]
            optimiser.zero_grad()
            loss = loss_rule(layer(train_X[picked]), train_y[picked])
            loss.backward()
            optimiser.step()
            total_loss += loss.item() * len(picked)

        layer.eval()
        with torch.no_grad():
            train_right = (layer(train_X).argmax(1) == train_y).float().mean().item()
            val_out = layer(val_X)
            val_right = (val_out.argmax(1) == val_y).float().mean().item()
            val_loss = loss_rule(val_out, val_y).item()

        history.append({"probe": name, "round": round_number,
                        "train_loss": round(total_loss / len(order), 4),
                        "val_loss": round(val_loss, 4),
                        "train_accuracy": round(train_right, 4),
                        "val_accuracy": round(val_right, 4)})
        print("   round %2d  train %.4f  val %.4f" % (round_number, train_right, val_right))
        if val_right > best_score:
            best_score, best_round = val_right, round_number
            best_weights = {k: v.clone() for k, v in layer.state_dict().items()}

    layer.load_state_dict(best_weights)
    print("   best round: %d  (validation %.4f)" % (best_round, best_score))
    saved = {"weights": layer.state_dict(), "classes": CLASSES,
             "mean": torch.tensor(middle, dtype=torch.float32),
             "std": torch.tensor(spread, dtype=torch.float32),
             "activation": "softmax", "best_epoch": best_round,
             "trained_on": name, "n_train": len(y_train), "seed": SEED}
    torch.save(saved, os.path.join(OUT_DIR, name + "_probe.pth"))
    return history, best_round, best_score


print("\n=== training the CONTROL probe (Guangzhou only) ===")
hist_ctrl, round_ctrl, score_ctrl = train_one(X_ctrl, y_ctrl, "guangzhou_control")
print("\n=== training the MULTISOURCE probe (Guangzhou + NIH) ===")
hist_multi, round_multi, score_multi = train_one(X_multi, y_multi, "multisource")

with open(os.path.join(OUT_DIR, "training_history.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(hist_ctrl[0].keys()))
    w.writeheader(); w.writerows(hist_ctrl + hist_multi)
json.dump({"control": {"best_round": round_ctrl, "val_accuracy": round(score_ctrl, 4), "n_train": len(y_ctrl)},
           "multisource": {"best_round": round_multi, "val_accuracy": round(score_multi, 4), "n_train": len(y_multi)}},
          open(os.path.join(OUT_DIR, "training_summary.json"), "w"), indent=2)
print("\nboth probes saved in", OUT_DIR)
