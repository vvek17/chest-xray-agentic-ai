# ============================================================
# Choose which pictures the experiment will use.
#
# THE PROBLEM we are trying to fix:
#   All our Pneumonia pictures come from one hospital in
#   Guangzhou. So the model can win by learning "this hospital"
#   instead of learning "this illness".
#
# THE IDEA:
#   Take Normal AND Pneumonia from BOTH hospitals. Then knowing
#   the hospital tells you nothing about the illness.
#
#       Guangzhou : 500 Normal + 500 Pneumonia
#       NIH       : 500 Normal + 500 Pneumonia
#                   -------------------------
#                   2,000 pictures in total
#
# TWO RULES we must not break:
#   1. One patient can never be in two different groups
#      (training / validation / testing). Otherwise the model
#      sees the same person twice and the test is worthless.
#   2. At most 3 pictures from any one patient, so a few
#      patients with many X-rays cannot dominate.
# ============================================================
import csv, json, os, random, re, collections

PROJECT  = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".."))
ORIGINAL = os.path.dirname(PROJECT) + "/Chest_X-ray"
RESULTS  = PROJECT + "/results/multisource_rebuild"

SEED = 42                 # same number every time, so the choice can be repeated
MAX_PER_PATIENT = 3
WANT_PER_GROUP = 500      # per hospital, per illness
SPLIT_SIZES = [("train", 350), ("val", 75), ("test", 75)]

# ------------------------------------------------------------
# Part 1: the NIH pictures
# ------------------------------------------------------------
nih_index = list(csv.DictReader(
    open(PROJECT + "/data/external/NIH_development/source/Data_Entry_2017_v2020.csv")))
picture_to_row = {row["Image Index"]: row for row in nih_index}

# Some NIH pictures are already used as a test set. We must not
# train on those patients, or the old test becomes meaningless.
patients_to_avoid = set()
for folder in ["data/external/NIH", "data/external/NIH_development"]:
    for here, _, files in os.walk(PROJECT + "/" + folder):
        for name in files:
            if name.lower().endswith(".png") and name in picture_to_row:
                patients_to_avoid.add(picture_to_row[name]["Patient ID"])
print("NIH patients we must avoid (already used for testing):", len(patients_to_avoid))


def collect_nih(is_wanted):
    """Group the allowed NIH pictures by patient."""
    patients = collections.defaultdict(list)
    for row in nih_index:
        if row["Patient ID"] in patients_to_avoid:
            continue
        if is_wanted(row):
            patients[row["Patient ID"]].append(row["Image Index"])
    return patients


nih = {
    "Pneumonia": collect_nih(lambda row: "Pneumonia" in row["Finding Labels"].split("|")),
    "Normal":    collect_nih(lambda row: row["Finding Labels"] == "No Finding"),
}

# A patient can have one X-ray labelled Pneumonia and another labelled
# No Finding. That person would then be in BOTH classes, which is not
# allowed. Pneumonia is the rarer class, so we keep them there.
in_both = set(nih["Pneumonia"]) & set(nih["Normal"])
for patient in in_both:
    del nih["Normal"][patient]
print("NIH patients found in both classes, removed from Normal:", len(in_both))

# ------------------------------------------------------------
# Part 2: the Guangzhou pictures
# ------------------------------------------------------------
def collect_guangzhou(illness):
    """Group the Guangzhou pictures by patient, using the file name."""
    patients = collections.defaultdict(list)
    for part in ("Training", "Validation", "Testing"):
        folder = os.path.join(ORIGINAL, part, illness)
        if not os.path.isdir(folder):
            continue
        for name in sorted(os.listdir(folder)):
            if illness == "Pneumonia":
                # file names look like  person123_bacteria_456.jpeg
                found = re.match(r"(person\d+)_(bacteria|virus)_", name)
                patient = found.group(1) if found else None
            else:
                # file names look like  NORMAL2-IM-0425-0001.jpeg  or  IM-0001-0001.jpeg
                found = re.match(r"NORMAL2-IM-(\d+)", name) or re.match(r"^IM-(\d+)-", name)
                patient = "G" + found.group(1) if found else None
            if patient:
                patients[patient].append(os.path.join(folder, name))
    return patients


guangzhou = {illness: collect_guangzhou(illness) for illness in ("Pneumonia", "Normal")}

for hospital, groups in (("NIH", nih), ("Guangzhou", guangzhou)):
    for illness, patients in groups.items():
        total = sum(len(v) for v in patients.values())
        print("%-10s %-10s %5d patients, %6d pictures" % (hospital, illness, len(patients), total))

# ------------------------------------------------------------
# Part 3: pick the pictures, then share patients between groups
# ------------------------------------------------------------
def pick_patients(patients, how_many):
    """Pick patients at random until we have enough pictures (max 3 each)."""
    names = sorted(patients)
    random.Random(SEED).shuffle(names)
    picked = []
    count = 0
    for name in names:
        if count >= how_many:
            break
        some = sorted(patients[name])[:MAX_PER_PATIENT]
        some = some[: how_many - count]
        if some:
            picked.append((name, some))
            count += len(some)
    return picked


chosen = []
for hospital, groups in (("Guangzhou", guangzhou), ("NIH", nih)):
    for illness in ("Normal", "Pneumonia"):
        patients = pick_patients(groups[illness], WANT_PER_GROUP)

        # Give each PATIENT (never half a patient) to one group only.
        # Biggest patients first, each to whichever group still needs most.
        target = dict(SPLIT_SIZES)
        so_far = {name: 0 for name, _ in SPLIT_SIZES}
        for patient, pictures in sorted(patients, key=lambda p: -len(p[1])):
            group = max(target, key=lambda g: (target[g] - so_far[g], g))
            if target[group] - so_far[group] <= 0:
                continue                      # every group is full, skip the rest
            for path in pictures:
                chosen.append({"source": hospital, "label": illness, "group": patient,
                               "split": group, "ref": path, "role": "main"})
            so_far[group] += len(pictures)
        print("  %-10s %-10s -> %s" % (hospital, illness, so_far))

# ------------------------------------------------------------
# Part 4: check the two rules really held
# ------------------------------------------------------------
groups_of_patient = collections.defaultdict(set)
classes_of_patient = collections.defaultdict(set)
for row in chosen:
    key = (row["source"], row["group"])
    groups_of_patient[key].add(row["split"])
    classes_of_patient[key].add(row["label"])

crossing_groups = [k for k, v in groups_of_patient.items() if len(v) > 1]
crossing_classes = [k for k, v in classes_of_patient.items() if len(v) > 1]
print("\npictures chosen:", len(chosen))
print("patients in more than one group :", len(crossing_groups))
print("patients in more than one class :", len(crossing_classes))
if crossing_groups or crossing_classes:
    raise SystemExit("STOPPING: that would leak patients. Fix the choosing step first.")

os.makedirs(RESULTS, exist_ok=True)
with open(RESULTS + "/cohort_selection.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["source", "label", "group", "split", "ref", "role"])
    writer.writeheader()
    writer.writerows(chosen)

nih_files = sorted({r["ref"] for r in chosen if r["source"] == "NIH"})
json.dump(nih_files, open(RESULTS + "/nih_needed_files.json", "w"))
print("NIH pictures we must download:", len(nih_files))
