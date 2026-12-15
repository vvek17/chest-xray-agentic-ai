# ============================================================
# CORRECTED picture choosing.
#
# WHAT WENT WRONG LAST TIME:
#   The old script took Guangzhou pictures from Training,
#   Validation AND Testing folders. So 114 pictures from the
#   ORIGINAL TEST SET ended up in the new training data
#   (239 for the control probe). That made the "original test"
#   score meaningless, because the probe had already seen
#   some of those pictures.
#
# THE FIX:
#   Find every Guangzhou patient that appears in the original
#   Testing folder, and never use that patient again - not for
#   training, not for validation, not even for the new test
#   split. The original test set stays completely untouched.
#
# Everything else stays the same:
#   - at most 3 pictures per patient
#   - one patient belongs to one split only
#   - each hospital gives the same number of Normal and Pneumonia
# ============================================================
import csv, hashlib, json, os, random, re, collections

PROJECT  = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
ORIGINAL = os.path.dirname(PROJECT) + "/Chest_X-ray"
RESULTS  = PROJECT + "/research/03_medsiglip_model"

SEED, MAX_PER_PATIENT = 42, 3
MAIN_PER_GROUP  = 500       # per hospital, per illness, for the main experiment
EXTRA_FOR_CONTROL = 350     # extra Guangzhou pictures the control probe needs
SPLIT_SIZES = [("train", 350), ("val", 75), ("test", 75)]

report = {}

# Some pictures in the original dataset are stored twice under different
# names. Their bytes are identical. Taking both would count one patient's
# X-ray twice, so we keep the first and skip the rest.
seen_bytes = set()
skipped_duplicates = []

def is_new_picture(path):
    digest = hashlib.sha256(open(path, "rb").read()).hexdigest()
    if digest in seen_bytes:
        skipped_duplicates.append(path)
        return False
    seen_bytes.add(digest)
    return True


# ------------------------------------------------------------
# Guangzhou: find the patients, and find which ones to ban
# ------------------------------------------------------------
def patient_of(filename, illness):
    if illness == "Pneumonia":
        found = re.match(r"(person\d+)_(bacteria|virus)_", filename)
        return found.group(1) if found else None
    found = re.match(r"NORMAL2-IM-(\d+)", filename) or re.match(r"^IM-(\d+)-", filename)
    return "G" + found.group(1) if found else None


def guangzhou_patients(illness):
    """Return {patient: [paths]} and the set of patients seen in the Testing folder."""
    patients = collections.defaultdict(list)
    banned = set()
    for part in ("Training", "Validation", "Testing"):
        folder = os.path.join(ORIGINAL, part, illness)
        if not os.path.isdir(folder):
            continue
        for name in sorted(os.listdir(folder)):
            patient = patient_of(name, illness)
            if not patient:
                continue
            if part == "Testing":
                banned.add(patient)          # this patient is in the original test set
            else:
                patients[patient].append(os.path.join(folder, name))
    allowed = {p: v for p, v in patients.items() if p not in banned}
    return allowed, banned


guangzhou, banned_guangzhou = {}, {}
for illness in ("Normal", "Pneumonia"):
    guangzhou[illness], banned_guangzhou[illness] = guangzhou_patients(illness)
    print("Guangzhou %-10s usable patients %5d, usable pictures %5d  (banned for being in the original test: %d)"
          % (illness, len(guangzhou[illness]),
             sum(len(v) for v in guangzhou[illness].values()), len(banned_guangzhou[illness])))
report["guangzhou_patients_banned_because_in_original_test"] = {
    k: len(v) for k, v in banned_guangzhou.items()}

# ------------------------------------------------------------
# NIH: same as before. These never came from our original folders,
# so the only thing to avoid is the 600 already kept for testing.
# ------------------------------------------------------------
nih_index = list(csv.DictReader(
    open(PROJECT + "/data/external/NIH_development/source/Data_Entry_2017_v2020.csv")))
by_name = {r["Image Index"]: r for r in nih_index}

banned_nih = set()
for folder in ["data/external/NIH", "data/external/NIH_development"]:
    for here, _, files in os.walk(PROJECT + "/" + folder):
        for name in files:
            if name.lower().endswith(".png") and name in by_name:
                banned_nih.add(by_name[name]["Patient ID"])
print("NIH patients banned (already used for testing):", len(banned_nih))
report["nih_patients_banned_because_already_used_for_testing"] = len(banned_nih)


def nih_patients(is_wanted):
    patients = collections.defaultdict(list)
    for row in nih_index:
        if row["Patient ID"] in banned_nih:
            continue
        if is_wanted(row):
            patients[row["Patient ID"]].append(row["Image Index"])
    return patients


nih = {"Pneumonia": nih_patients(lambda r: "Pneumonia" in r["Finding Labels"].split("|")),
       "Normal":    nih_patients(lambda r: r["Finding Labels"] == "No Finding")}

in_both = set(nih["Pneumonia"]) & set(nih["Normal"])
for patient in in_both:
    del nih["Normal"][patient]
print("NIH patients in both classes, kept only as Pneumonia:", len(in_both))
report["nih_patients_in_both_classes_removed_from_normal"] = len(in_both)

# ------------------------------------------------------------
# Pick patients, then give whole patients to one split
# ------------------------------------------------------------
def take_patients(patients, how_many, skip=()):
    names = [n for n in sorted(patients) if n not in skip]
    random.Random(SEED).shuffle(names)
    picked, total = [], 0
    for name in names:
        if total >= how_many:
            break
        candidates = [p for p in sorted(patients[name])[:MAX_PER_PATIENT]
                      if os.path.isabs(p) is False or is_new_picture(p)]
        some = candidates[: how_many - total]
        if some:
            picked.append((name, some))
            total += len(some)
    return picked


chosen = []
used_guangzhou = {"Normal": set(), "Pneumonia": set()}

for hospital, pool in (("Guangzhou", guangzhou), ("NIH", nih)):
    for illness in ("Normal", "Pneumonia"):
        picked = take_patients(pool[illness], MAIN_PER_GROUP)
        target = dict(SPLIT_SIZES)
        filled = {name: 0 for name, _ in SPLIT_SIZES}
        for patient, pictures in sorted(picked, key=lambda p: -len(p[1])):
            split = max(target, key=lambda s: (target[s] - filled[s], s))
            if target[split] - filled[split] <= 0:
                continue
            for path in pictures:
                chosen.append({"source": hospital, "label": illness, "group": patient,
                               "split": split, "ref": path, "role": "main"})
            filled[split] += len(pictures)
            if hospital == "Guangzhou":
                used_guangzhou[illness].add(patient)
        print("  %-10s %-10s %s" % (hospital, illness, filled))

# extra Guangzhou pictures so the control probe also trains on 1,400
for illness in ("Normal", "Pneumonia"):
    extra = take_patients(guangzhou[illness], EXTRA_FOR_CONTROL, skip=used_guangzhou[illness])
    count = 0
    for patient, pictures in extra:
        for path in pictures:
            chosen.append({"source": "Guangzhou", "label": illness, "group": patient,
                           "split": "train", "ref": path, "role": "control_extra"})
        count += len(pictures)
    print("  control extra %-10s %d pictures" % (illness, count))

# ------------------------------------------------------------
# Checks that must pass
# ------------------------------------------------------------
splits_of = collections.defaultdict(set)
classes_of = collections.defaultdict(set)
for row in chosen:
    splits_of[(row["source"], row["group"])].add(row["split"])
    classes_of[(row["source"], row["group"])].add(row["label"])

crossing_splits = [k for k, v in splits_of.items() if len(v) > 1]
crossing_classes = [k for k, v in classes_of.items() if len(v) > 1]

# no picture may come from the original Testing folder
from_original_test = [r for r in chosen if "/Chest_X-ray/Testing/" in r["ref"]]
# no duplicate picture paths
duplicates = [p for p, n in collections.Counter(r["ref"] for r in chosen).items() if n > 1]

print("\nexact duplicate pictures skipped:", len(skipped_duplicates))
print("pictures chosen:", len(chosen))
print("patients in more than one split :", len(crossing_splits))
print("patients in more than one class :", len(crossing_classes))
print("pictures taken from the ORIGINAL TESTING folder:", len(from_original_test), "(must be 0)")
print("duplicate picture paths:", len(duplicates), "(must be 0)")

report.update({"exact_duplicate_pictures_skipped": len(skipped_duplicates),
               "pictures_chosen": len(chosen),
               "patients_in_more_than_one_split": len(crossing_splits),
               "patients_in_more_than_one_class": len(crossing_classes),
               "pictures_from_original_testing_folder": len(from_original_test),
               "duplicate_picture_paths": len(duplicates)})

os.makedirs(RESULTS, exist_ok=True)
json.dump(report, open(RESULTS + "/patient_overlap_report.json", "w"), indent=2)

if crossing_splits or crossing_classes or from_original_test or duplicates:
    raise SystemExit("STOPPING: a check failed. See patient_overlap_report.json")

with open(RESULTS + "/cohort_selection.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["source", "label", "group", "split", "ref", "role"])
    writer.writeheader(); writer.writerows(chosen)

need = sorted({r["ref"] for r in chosen if r["source"] == "NIH"})
json.dump(need, open(RESULTS + "/nih_needed_files.json", "w"))
print("NIH pictures needed:", len(need))
