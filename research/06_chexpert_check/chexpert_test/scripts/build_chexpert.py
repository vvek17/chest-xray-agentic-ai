# ============================================================
# Build a brand new test set from CheXpert (Stanford Hospital).
# 50 Normal + 50 Pneumonia, one picture per patient.
#
# CheXpert labels are words turned into numbers:
#   0 = not mentioned, 1 = unsure, 2 = absent, 3 = present
# So:
#   Pneumonia  = the report says pneumonia is PRESENT
#   Normal     = the report says "No Finding" is PRESENT,
#                and pneumonia is not present
#
# We also check every picture against all the X-rays we have
# used before, so nothing is reused by accident.
# ============================================================
import csv, hashlib, io, os, random, re, sys, collections
import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from scipy.fft import dctn

SHARD = sys.argv[1]
TARGET = sys.argv[2]
PROJECT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".."))
WANT_EACH, SEED = 50, 42

PRESENT, FRONTAL = 3, 0

# ---------- everything we have used before ----------
old_sha, old_phash = set(), []
with open(PROJECT + "/research/02_finding_the_cause/original_pool_audit/image_inventory.csv") as f:
    for r in csv.DictReader(f):
        if r["sha256"]: old_sha.add(r["sha256"])
        if r["phash64"]: old_phash.append(int(r["phash64"], 16))
def add_folder(folder):
    for here, _, files in os.walk(folder):
        for n in files:
            if n.lower().endswith((".png", ".jpg", ".jpeg")):
                p = os.path.join(here, n)
                try: old_sha.add(hashlib.sha256(open(p, "rb").read()).hexdigest())
                except Exception: pass
for folder in ["data/external/NIH", "data/external/NIH_development", "data/external/IU_Indiana"]:
    add_folder(PROJECT + "/" + folder)
old_phash = np.array(old_phash, dtype=np.uint64)
print("pictures we have used before: %d by exact bytes, %d by look-alike code"
      % (len(old_sha), len(old_phash)))

def phash_of(img):
    g = img.convert("L").resize((32, 32), Image.Resampling.LANCZOS)
    v = dctn(np.asarray(g, dtype=np.float64), type=2)[:8, :8]
    b = v > np.median(v)
    return int("".join("1" if x else "0" for x in b.flat), 2)

def popcount(a):
    a = a.copy(); out = np.zeros_like(a)
    while a.any(): out += (a & 1).astype(a.dtype); a >>= 1
    return out

# ---------- read the shard and pick ----------
table = pq.read_table(SHARD)
cols = {c: table.column(c).to_pylist() for c in
        ["Path", "Sex", "Age", "Frontal/Lateral", "AP/PA", "No Finding", "Pneumonia"]}
images = table.column("image").to_pylist()
print("rows in this shard:", len(cols["Path"]))

candidates = collections.defaultdict(list)
for i in range(len(cols["Path"])):
    if cols["Frontal/Lateral"][i] != FRONTAL:
        continue                                   # front view only
    is_pneu = cols["Pneumonia"][i] == PRESENT
    is_norm = cols["No Finding"][i] == PRESENT and not is_pneu
    if not (is_pneu or is_norm):
        continue
    patient = re.search(r"(patient\d+)", cols["Path"][i])
    if not patient:
        continue
    candidates["Pneumonia" if is_pneu else "Normal"].append((patient.group(1), i))

for k, v in candidates.items():
    print("%-10s candidates %5d from %5d patients" % (k, len(v), len({p for p, _ in v})))

rows, rejected = [], []
for label in ("Normal", "Pneumonia"):
    folder = os.path.join(TARGET, label)
    os.makedirs(folder, exist_ok=True)
    byp = collections.defaultdict(list)
    for patient, i in candidates[label]:
        byp[patient].append(i)
    patients = sorted(byp)
    random.Random(SEED).shuffle(patients)

    kept = 0
    for patient in patients:
        if kept >= WANT_EACH:
            break
        i = sorted(byp[patient])[0]               # one picture per patient
        blob = images[i]["bytes"] if isinstance(images[i], dict) else images[i]
        sha = hashlib.sha256(blob).hexdigest()
        if sha in old_sha:
            rejected.append((label, patient, "exact copy of a picture we already used")); continue
        img = Image.open(io.BytesIO(blob))
        ph = phash_of(img)
        dist = int(popcount(np.bitwise_xor(old_phash, np.uint64(ph))).min())
        if dist <= 3:
            rejected.append((label, patient, "look-alike code distance %d to an old picture" % dist))
            continue
        name = "%s_%s.png" % (patient, label[:4].lower())
        path = os.path.join(folder, name)
        img.convert("L").save(path, format="PNG")
        kept += 1
        rows.append({"filename": name, "label": label, "relative_path": "%s/%s" % (label, name),
                     "patient_id": patient, "chexpert_path": cols["Path"][i],
                     "age": cols["Age"][i], "sex": ["Male","Female"][cols["Sex"][i]] if cols["Sex"][i] in (0,1) else "",
                     "view": ["AP","PA",""][cols["AP/PA"][i]] if cols["AP/PA"][i] in (0,1,2) else "",
                     "label_source": "CheXpert report labeller: Pneumonia=present" if label=="Pneumonia"
                                     else "CheXpert report labeller: No Finding=present, Pneumonia not present",
                     "sha256": sha, "phash64": "%016x" % ph,
                     "min_lookalike_distance_to_old_data": dist,
                     "width": img.size[0], "height": img.size[1],
                     "dataset_source": "CheXpert (Stanford Hospital)",
                     "obtained_from": "huggingface danjacobellis/chexpert, file train-00000-of-00023.parquet"})
    print("%-10s kept %d, rejected %d" % (label, kept, len([r for r in rejected if r[0]==label])))

with open(os.path.join(TARGET, "labels.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
with open(os.path.join(TARGET, "rejected.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["label","patient","reason"]); w.writerows(rejected)

print()
print("total kept:", len(rows))
print("unique patients:", len({r["patient_id"] for r in rows}))
print("exact copies of old pictures found:", sum(1 for r in rejected if "exact copy" in r[2]))
print("ages available:", sum(1 for r in rows if r["age"]), "of", len(rows))
sizes = {(r["width"], r["height"]) for r in rows}
print("picture sizes:", list(sizes)[:4], "..." if len(sizes) > 4 else "")
