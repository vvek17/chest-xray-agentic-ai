# ============================================================
# The control probe is trained on Guangzhou pictures ONLY.
# It needs 700 Normal + 700 Pneumonia for training.
#
# Our main cohort already gives it 350 + 350 (the Guangzhou
# training part). So here we pick 350 + 350 MORE Guangzhou
# pictures to top it up.
#
# Rule: these extra pictures must come from patients that are
# not already used anywhere, so nothing leaks into validation
# or testing.
# ============================================================
import csv, os, random, re, collections

PROJECT  = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".."))
ORIGINAL = os.path.dirname(PROJECT) + "/Chest_X-ray"
RESULTS  = PROJECT + "/results/multisource_rebuild"
CAP, EXTRA_WANTED, SEED = 3, 350, 42

cohort = list(csv.DictReader(open(RESULTS + "/cohort_selection.csv")))

# Which Guangzhou patients are already spoken for?
already_used = {(r["label"], r["group"]) for r in cohort if r["source"] == "Guangzhou"}
print("Guangzhou patient groups already used:", len(already_used))


def all_guangzhou_patients(label):
    """Find every Guangzhou picture of this illness, grouped by patient."""
    patients = collections.defaultdict(list)
    for split in ("Training", "Validation", "Testing"):
        folder = os.path.join(ORIGINAL, split, label)
        if not os.path.isdir(folder):
            continue
        for name in sorted(os.listdir(folder)):
            if label == "Pneumonia":
                found = re.match(r"(person\d+)_(bacteria|virus)_", name)
                key = found.group(1) if found else None
            else:
                found = re.match(r"NORMAL2-IM-(\d+)", name) or re.match(r"^IM-(\d+)-", name)
                key = "G" + found.group(1) if found else None
            if key:
                patients[key].append(os.path.join(folder, name))
    return patients


extra_rows = []
for label in ("Normal", "Pneumonia"):
    patients = all_guangzhou_patients(label)
    free = [k for k in sorted(patients) if (label, k) not in already_used]
    random.Random(SEED).shuffle(free)

    picked = []
    for key in free:
        if len(picked) >= EXTRA_WANTED:
            break
        for path in sorted(patients[key])[:CAP]:          # at most 3 per patient
            if len(picked) >= EXTRA_WANTED:
                break
            picked.append((key, path))

    print("%-10s free patients %4d -> picked %3d extra pictures" % (label, len(free), len(picked)))
    for key, path in picked:
        extra_rows.append({"source": "Guangzhou", "label": label, "group": key,
                           "split": "train", "ref": path, "role": "control_extra"})

# Save: the main cohort gets role "main", the top-up gets role "control_extra".
everything = [dict(r, role="main") for r in cohort] + extra_rows
with open(RESULTS + "/cohort_selection.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["source", "label", "group", "split", "ref", "role"])
    writer.writeheader()
    writer.writerows(everything)

print("\ntotal pictures now listed:", len(everything))

# Safety check: no patient may appear in two different splits.
where = collections.defaultdict(set)
for r in everything:
    where[(r["source"], r["label"], r["group"])].add(r["split"])
crossing = [k for k, v in where.items() if len(v) > 1]
print("patients appearing in more than one split:", len(crossing))
if crossing:
    raise SystemExit("STOPPING: that would leak patients between splits.")
