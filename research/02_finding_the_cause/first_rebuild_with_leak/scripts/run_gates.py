# ============================================================
# Three checks we run BEFORE training anything.
#
# Gate A: can file facts (size, width, height...) guess the illness,
#         using the ORIGINAL files?   We expect YES. Just a report.
# Gate B: same question, but AFTER we tidied the pictures.
#         Also just a report.
# Gate C: is each hospital giving the same number of Normal and
#         Pneumonia pictures?  This one MUST pass, or we stop.
# ============================================================
import csv, json, sys, collections
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, confusion_matrix

MANIFEST = sys.argv[1]
OUT_DIR  = sys.argv[2]
rows = list(csv.DictReader(open(MANIFEST)))
print("pictures in the record:", len(rows))


def file_facts(row, when):
    """Turn one picture's file details into a list of numbers."""
    if when == "before":
        width, height = float(row["old_width"]), float(row["old_height"])
        size, is_jpeg = float(row["old_bytes"]), 1.0 if row["old_format"] == "JPEG" else 0.0
    else:
        width, height = float(row["new_width"]), float(row["new_height"])
        size, is_jpeg = float(row["new_bytes"]), 0.0
    area = width * height
    return [width, height, width / height, area, size, size / area, is_jpeg]

FACT_NAMES = ["width", "height", "shape ratio", "pixels", "file size", "size per pixel", "is JPEG"]


def guess_illness_from_file_facts(when):
    """Train on the training pictures, then test on the validation pictures."""
    train = [r for r in rows if r["split"] == "train"]
    check = [r for r in rows if r["split"] == "val"]
    X_train = np.array([file_facts(r, when) for r in train])
    y_train = np.array([r["label"] for r in train])
    X_check = np.array([file_facts(r, when) for r in check])
    y_check = np.array([r["label"] for r in check])

    model = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    guesses = model.predict(X_check)
    score = balanced_accuracy_score(y_check, guesses)

    # How sure are we of that score? Shuffle the test set 1000 times and look at the spread.
    rng = np.random.default_rng(42)
    spread = []
    for _ in range(1000):
        pick = rng.integers(0, len(y_check), len(y_check))
        if len(set(y_check[pick])) < 2:
            continue
        spread.append(balanced_accuracy_score(y_check[pick], guesses[pick]))
    low, high = np.percentile(spread, [2.5, 97.5])

    table = confusion_matrix(y_check, guesses, labels=["Normal", "Pneumonia"])
    important = sorted(zip(FACT_NAMES, model.feature_importances_), key=lambda x: -x[1])
    return {"when": when, "n_train": len(train), "n_check": len(check),
            "balanced_accuracy": round(float(score), 4),
            "ci95_low": round(float(low), 4), "ci95_high": round(float(high), 4),
            "confusion_rows_truth": [["", "said Normal", "said Pneumonia"],
                                     ["really Normal"] + [int(v) for v in table[0]],
                                     ["really Pneumonia"] + [int(v) for v in table[1]]],
            "most_useful_facts": [[n, round(float(v), 4)] for n, v in important]}


print("\n--- GATE A: original files (expected to FAIL, report only) ---")
gate_a = guess_illness_from_file_facts("before")
print("   balanced accuracy %.4f   (95%% range %.4f to %.4f)"
      % (gate_a["balanced_accuracy"], gate_a["ci95_low"], gate_a["ci95_high"]))
print("   most useful file facts:", gate_a["most_useful_facts"][:3])

print("\n--- GATE B: after tidying (report only) ---")
gate_b = guess_illness_from_file_facts("after")
print("   balanced accuracy %.4f   (95%% range %.4f to %.4f)"
      % (gate_b["balanced_accuracy"], gate_b["ci95_low"], gate_b["ci95_high"]))
print("   most useful file facts:", gate_b["most_useful_facts"][:3])

print("\n--- GATE C: is each hospital balanced? (MUST PASS) ---")
counts = collections.Counter((r["split"], r["source"], r["label"]) for r in rows)
problems = []
for split in ("train", "val", "test"):
    for source in ("Guangzhou", "NIH"):
        n_normal = counts[(split, source, "Normal")]
        n_pneu   = counts[(split, source, "Pneumonia")]
        print("   %-6s %-10s Normal %4d   Pneumonia %4d   %s"
              % (split, source, n_normal, n_pneu,
                 "ok" if n_normal == n_pneu else "NOT BALANCED"))
        if n_normal != n_pneu:
            problems.append((split, source, n_normal, n_pneu))

# If you only knew the hospital, how well could you guess the illness?
best = 0.0
for source in ("Guangzhou", "NIH"):
    here = [r for r in rows if r["source"] == source]
    if here:
        share = max(collections.Counter(r["label"] for r in here).values()) / len(here)
        best = max(best, share)
print("   best possible guess from hospital alone: %.4f  (0.5 means no help)" % best)

gate_c_passed = (not problems) and best <= 0.55
print("   GATE C:", "PASSED" if gate_c_passed else "FAILED")

json.dump({"gate_a_original_files": gate_a,
           "gate_b_after_tidying": gate_b,
           "gate_c_source_balance": {"passed": gate_c_passed,
                                     "unbalanced_cells": problems,
                                     "best_guess_from_source_alone": round(best, 4)},
           "note": "Gates A and B are reports only. Gate C must pass before training."},
          open(OUT_DIR + "/gate_results.json", "w"), indent=2)
print("\nsaved:", OUT_DIR + "/gate_results.json")
if not gate_c_passed:
    raise SystemExit("STOPPING: Gate C failed. Do not train.")
