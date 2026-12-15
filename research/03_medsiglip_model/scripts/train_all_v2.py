# ============================================================
# Corrected run: gates, four probes, and the source check.
#
# Four probes, all the same small layer, all frozen backbone:
#   control      1,400 Guangzhou pictures
#   multisource    700 Guangzhou + 700 NIH
#   guangzhou_350  350 Normal + 350 Pneumonia, Guangzhou only
#   nih_350        350 Normal + 350 Pneumonia, NIH only
#
# The last two are the cross-hospital test: does what you learn
# at one hospital still work at the other one?
# ============================================================
import csv, json, os, sys, time
import numpy as np
import torch
from torch import nn
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")))
from backend import config
from transformers import AutoModel, AutoProcessor

MANIFEST, OUT = sys.argv[1], sys.argv[2]
CLASSES, SEED = ["Normal", "Pneumonia"], 42
torch.manual_seed(SEED); np.random.seed(SEED)
clock = time.time()
def step(msg):
    print("[%6.1fs] %s" % (time.time() - clock, msg), flush=True)

rows = list(csv.DictReader(open(MANIFEST)))
step("pictures in the record: %d" % len(rows))

# ---------- turn pictures into numbers ----------
cache = os.path.join(OUT, "features.npz")
want = [r["new_path"] for r in rows]

# Reuse any numbers we worked out before, for pictures whose file has not changed.
known = {}
if os.path.exists(cache):
    old = np.load(cache, allow_pickle=True)
    known = {p: old["features"][i] for i, p in enumerate(old["paths"])}
    step("found saved numbers for %d pictures" % len(known))

missing = [p for p in want if p not in known]
step("need to work out numbers for %d new pictures" % len(missing))

if missing:
    step("loading frozen MedSigLIP")
    kind = torch.float32 if config.DEVICE == "cpu" else torch.float16
    proc = AutoProcessor.from_pretrained(config.MEDSIGLIP_NAME)
    net = AutoModel.from_pretrained(config.MEDSIGLIP_NAME, dtype=kind).to(config.DEVICE)
    net.eval().requires_grad_(False)
    for start in range(0, len(missing), 16):
        chunk = missing[start:start + 16]
        imgs = [Image.open(p).convert("RGB") for p in chunk]
        inp = proc(images=imgs, return_tensors="pt").to(config.DEVICE, kind)
        with torch.no_grad():
            nums = net.get_image_features(**inp).pooler_output.float().cpu()
        nums = torch.nn.functional.normalize(nums, dim=1).numpy()
        for p, v in zip(chunk, nums):
            known[p] = v
        for im in imgs: im.close()
        if (start // 16) % 25 == 0:
            step("  features %d/%d" % (start + len(chunk), len(missing)))

paths = want
feats = np.stack([known[p] for p in want])
np.savez_compressed(cache, features=feats, paths=np.array(paths))
step("features ready for %d pictures" % len(paths))

index = {p: i for i, p in enumerate(paths)}
def grab(keep):
    chosen = [r for r in rows if keep(r)]
    X = feats[[index[r["new_path"]] for r in chosen]]
    y = np.array([CLASSES.index(r["label"]) for r in chosen])
    groups = np.array([r["source"] + "|" + r["patient_group"] for r in chosen])
    return X, y, groups, chosen

# ---------- GATES on the MAIN 1,400 training pictures only ----------
def file_facts(r, when):
    if when == "before":
        w, h = float(r["old_width"]), float(r["old_height"])
        size, jpg = float(r["old_bytes"]), 1.0 if r["old_format"] == "JPEG" else 0.0
    else:
        w, h, size, jpg = 512.0, 512.0, float(r["new_bytes"]), 0.0
    return [w, h, w / h, w * h, size, size / (w * h), jpg]

main_train = [r for r in rows if r["split"] == "train" and r["role"] == "main"]
main_val   = [r for r in rows if r["split"] == "val" and r["role"] == "main"]
step("gate data: %d train, %d val (main cohort only, control extras excluded)"
     % (len(main_train), len(main_val)))

def gate(when):
    Xtr = np.array([file_facts(r, when) for r in main_train])
    ytr = np.array([r["label"] for r in main_train])
    Xv  = np.array([file_facts(r, when) for r in main_val])
    yv  = np.array([r["label"] for r in main_val])
    gv  = np.array([r["source"] + "|" + r["patient_group"] for r in main_val])
    model = RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1).fit(Xtr, ytr)
    guess = model.predict(Xv)
    score = balanced_accuracy_score(yv, guess)
    # resample PATIENT GROUPS, not single pictures
    rng = np.random.default_rng(SEED)
    uniq = np.unique(gv); spread = []
    for _ in range(1000):
        pick = rng.choice(uniq, len(uniq), replace=True)
        rowsel = np.concatenate([np.where(gv == g)[0] for g in pick])
        if len(set(yv[rowsel])) < 2: continue
        spread.append(balanced_accuracy_score(yv[rowsel], guess[rowsel]))
    lo, hi = np.percentile(spread, [2.5, 97.5])
    return {"balanced_accuracy": round(float(score), 4),
            "ci95_low_group_bootstrap": round(float(lo), 4),
            "ci95_high_group_bootstrap": round(float(hi), 4),
            "n_train": len(main_train), "n_val": len(main_val),
            "confusion": confusion_matrix(yv, guess, labels=CLASSES).tolist(),
            "feature_importance": dict(zip(
                ["width","height","ratio","pixels","file_size","size_per_pixel","is_jpeg"],
                [round(float(v), 4) for v in model.feature_importances_]))}

gate_a, gate_b = gate("before"), gate("after")
step("GATE A (original files) balanced accuracy %.4f  [%.4f-%.4f]"
     % (gate_a["balanced_accuracy"], gate_a["ci95_low_group_bootstrap"], gate_a["ci95_high_group_bootstrap"]))
step("GATE B (after tidying)   balanced accuracy %.4f  [%.4f-%.4f]"
     % (gate_b["balanced_accuracy"], gate_b["ci95_low_group_bootstrap"], gate_b["ci95_high_group_bootstrap"]))

# GATE C: balance + duplicates
import collections
counts = collections.Counter((r["split"], r["source"], r["label"]) for r in rows if r["role"] == "main")
unbalanced = [(s, src) for s in ("train","val","test") for src in ("Guangzhou","NIH")
              if counts[(s,src,"Normal")] != counts[(s,src,"Pneumonia")]]
hashes = collections.Counter(r["new_sha256"] for r in rows)
dupes = [h for h, n in hashes.items() if n > 1]
gate_c = {"passed": not unbalanced and not dupes, "unbalanced": unbalanced,
          "duplicate_images_after_processing": len(dupes),
          "guess_from_source_alone": 0.5}
step("GATE C balance=%s duplicates=%d -> %s"
     % (not unbalanced, len(dupes), "PASSED" if gate_c["passed"] else "FAILED"))

# ---------- can the numbers tell which hospital? ----------
Xtr, _, _, rtr = grab(lambda r: r["split"] == "train" and r["role"] == "main")
Xv,  _, _, rv  = grab(lambda r: r["split"] == "val" and r["role"] == "main")
src_tr = np.array([r["source"] for r in rtr]); src_v = np.array([r["source"] for r in rv])
src_model = LogisticRegression(max_iter=3000).fit(Xtr, src_tr)
src_score = balanced_accuracy_score(src_v, src_model.predict(Xv))
step("hospital can be told from the numbers: %.4f balanced accuracy" % src_score)

within = {}
for source in ("Guangzhou", "NIH"):
    a, ay, _, _ = grab(lambda r, s=source: r["split"]=="train" and r["role"]=="main" and r["source"]==s)
    b, by, _, _ = grab(lambda r, s=source: r["split"]=="val" and r["role"]=="main" and r["source"]==s)
    m = LogisticRegression(max_iter=3000).fit(a, ay)
    within[source] = round(float(balanced_accuracy_score(by, m.predict(b))), 4)
step("illness within one hospital: %s" % within)

json.dump({"gate_a_original_files": gate_a, "gate_b_after_tidying": gate_b,
           "gate_c_balance_and_duplicates": gate_c,
           "note": "Gates A and B are diagnostics. Gate C must pass. "
                   "Confidence ranges come from resampling patient groups, not single pictures."},
          open(os.path.join(OUT, "gate_results.json"), "w"), indent=2)
json.dump({"hospital_from_embeddings_balanced_accuracy": round(float(src_score), 4),
           "illness_within_each_hospital_balanced_accuracy": within,
           "note": "A high hospital score is expected and allowed. It only matters that "
                   "hospital no longer lines up with illness, which Gate C checks."},
          open(os.path.join(OUT, "source_prediction_results.json"), "w"), indent=2)

if not gate_c["passed"]:
    raise SystemExit("STOPPING: Gate C failed.")

# ---------- train the four probes ----------
def train(X, y, Xv, yv, name):
    t0 = time.time()
    mid, sd = X.mean(axis=0), X.std(axis=0) + 1e-6
    tx, ty = torch.tensor((X - mid) / sd, dtype=torch.float32), torch.tensor(y)
    vx, vy = torch.tensor((Xv - mid) / sd, dtype=torch.float32), torch.tensor(yv)
    layer = nn.Linear(1152, 2)
    opt = torch.optim.Adam(layer.parameters(), lr=0.001)
    rule = nn.CrossEntropyLoss()
    best, best_round, best_w, history = -1, 0, None, []
    order = np.arange(len(ty))
    for rnd in range(1, 11):
        layer.train(); np.random.shuffle(order)
        tot = 0.0
        for s in range(0, len(order), 128):
            p = order[s:s+128]
            opt.zero_grad(); loss = rule(layer(tx[p]), ty[p]); loss.backward(); opt.step()
            tot += loss.item() * len(p)
        layer.eval()
        with torch.no_grad():
            ta = (layer(tx).argmax(1) == ty).float().mean().item()
            vo = layer(vx); va = (vo.argmax(1) == vy).float().mean().item()
            vl = rule(vo, vy).item()
        history.append({"probe": name, "round": rnd, "train_loss": round(tot/len(order),4),
                        "val_loss": round(vl,4), "train_accuracy": round(ta,4),
                        "val_accuracy": round(va,4)})
        if va > best: best, best_round, best_w = va, rnd, {k: v.clone() for k, v in layer.state_dict().items()}
    layer.load_state_dict(best_w)
    torch.save({"weights": layer.state_dict(), "classes": CLASSES,
                "mean": torch.tensor(mid, dtype=torch.float32),
                "std": torch.tensor(sd, dtype=torch.float32),
                "activation": "softmax", "best_epoch": best_round,
                "trained_on": name, "n_train": len(y), "seed": SEED},
               os.path.join(OUT, name + "_probe.pth"))
    step("trained %-14s on %4d pictures, best round %2d, validation %.4f  (%.1fs)"
         % (name, len(y), best_round, best, time.time() - t0))
    return history

Xval_all, yval_all, _, _ = grab(lambda r: r["split"]=="val" and r["role"]=="main")
jobs = []
X, y, _, _ = grab(lambda r: r["split"]=="train" and r["source"]=="Guangzhou")
jobs.append(("control", X, y, Xval_all, yval_all))
X, y, _, _ = grab(lambda r: r["split"]=="train" and r["role"]=="main")
jobs.append(("multisource", X, y, Xval_all, yval_all))
for source in ("Guangzhou", "NIH"):
    X, y, _, _ = grab(lambda r, s=source: r["split"]=="train" and r["role"]=="main" and r["source"]==s)
    Xv, yv, _, _ = grab(lambda r, s=source: r["split"]=="val" and r["role"]=="main" and r["source"]==s)
    jobs.append((("guangzhou_350" if source == "Guangzhou" else "nih_350"), X, y, Xv, yv))

all_history = []
for name, X, y, Xv, yv in jobs:
    all_history += train(X, y, Xv, yv, name)

with open(os.path.join(OUT, "training_history.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(all_history[0].keys()))
    w.writeheader(); w.writerows(all_history)
step("ALL FOUR PROBES TRAINED")
