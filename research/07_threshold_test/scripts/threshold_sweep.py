"""Test the 0.7 deciding line on every test set we have.

Read only. Nothing is trained, no checkpoint is touched, no threshold is changed
anywhere in the project. This script re-scores saved per-image predictions at
different deciding lines and writes the comparison out.

The question it answers: the CheXpert investigation
(research/06_chexpert_check/normal_misclassification_analysis/findings.md) showed that a
deciding line of 0.7 would raise balanced accuracy on CheXpert from 0.750 to
0.820. That findings file says choosing it from that table would be cheating,
because the line would be picked using the very pictures being scored. So here
the same line is measured on seven other test sets it was NOT chosen from.

Run from the project root:
    python research/07_threshold_test/scripts/threshold_sweep.py
"""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parents[1]

MULTISOURCE = ROOT / "research/03_medsiglip_model/individual_predictions.csv"
CHEXPERT = ROOT / "research/06_chexpert_check/chexpert_test/individual_predictions.csv"

# The head the live hybrid actually loads.
LIVE_PROBE = "multisource"
CUTS = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90]

# Some test sets sit inside others, so adding every set up would count images
# twice. Verified by file name: new_test_guangzhou and new_test_nih together
# make up new_test_all, and indiana_40 sits inside indiana_80. These four sets
# do not overlap each other and cover all 2,380 distinct images.
INDEPENDENT = ("original_internal_test", "nih_existing_eval", "new_test_all", "indiana_80")


def score_at(rows, cut):
    """Confusion counts and rates when 'pneumonia' means score >= cut."""
    tp = fp = fn = tn = 0
    for truth, score in rows:
        guess_pneumonia = score >= cut
        if truth == 1:
            if guess_pneumonia:
                tp += 1
            else:
                fn += 1
        else:
            if guess_pneumonia:
                fp += 1
            else:
                tn += 1
    sensitivity = tp / (tp + fn) if tp + fn else None
    specificity = tn / (tn + fp) if tn + fp else None
    balanced = (sensitivity + specificity) / 2 if None not in (sensitivity, specificity) else None
    return {
        "n": len(rows), "cut": cut,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "accuracy": (tp + tn) / len(rows) if rows else None,
        "sensitivity": sensitivity, "specificity": specificity,
        "balanced_accuracy": balanced,
        "false_alarms": fp, "missed_pneumonia": fn,
    }


def load_multisource():
    """One list of (truth, pneumonia score) per test set, live probe only."""
    sets = {}
    with MULTISOURCE.open() as handle:
        for row in csv.DictReader(handle):
            if row["probe"] != LIVE_PROBE:
                continue
            truth = 1 if row["truth"] == "Pneumonia" else 0
            sets.setdefault(row["test_set"], []).append((truth, float(row["probe_score_pneumonia"])))
    return sets


def load_chexpert():
    with CHEXPERT.open() as handle:
        rows = [(1 if row["truth"] == "Pneumonia" else 0, float(row["score_pneumonia"]))
                for row in csv.DictReader(handle)]
    return {"chexpert_unseen": rows}


def main():
    datasets = {**load_chexpert(), **load_multisource()}

    sweep = []
    for name, rows in datasets.items():
        for cut in CUTS:
            sweep.append({"test_set": name, **score_at(rows, cut)})

    sweep_path = OUT / "threshold_sweep.csv"
    with sweep_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(sweep[0]))
        writer.writeheader()
        writer.writerows(sweep)

    # The one comparison that decides the question: 0.5 against 0.7.
    verdict = []
    for name, rows in datasets.items():
        low, high = score_at(rows, 0.50), score_at(rows, 0.70)
        verdict.append({
            "test_set": name, "n": len(rows),
            "balanced_at_0.5": low["balanced_accuracy"],
            "balanced_at_0.7": high["balanced_accuracy"],
            "change": high["balanced_accuracy"] - low["balanced_accuracy"],
            "false_alarms_0.5": low["false_alarms"], "false_alarms_0.7": high["false_alarms"],
            "missed_pneumonia_0.5": low["missed_pneumonia"], "missed_pneumonia_0.7": high["missed_pneumonia"],
            "zero_seven_is_better": high["balanced_accuracy"] > low["balanced_accuracy"],
        })
    verdict.sort(key=lambda item: item["change"], reverse=True)

    verdict_path = OUT / "zero_five_against_zero_seven.csv"
    with verdict_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(verdict[0]))
        writer.writeheader()
        writer.writerows(verdict)

    better = [item["test_set"] for item in verdict if item["zero_seven_is_better"]]
    counted = [item for item in verdict if item["test_set"] in INDEPENDENT]
    summary = {
        "question": "Should the deciding line move from 0.5 to 0.7?",
        "answer": "No. 0.7 is better only on the dataset it was chosen from.",
        "probe": LIVE_PROBE,
        "nothing_changed": True,
        "test_sets_measured": len(verdict),
        "test_sets_where_0.7_is_better": better,
        "test_sets_where_0.7_is_worse": [item["test_set"] for item in verdict if not item["zero_seven_is_better"]],
        "totals_counted_over": list(INDEPENDENT),
        "distinct_images_counted": sum(item["n"] for item in counted),
        "extra_pneumonia_missed_at_0.7": sum(
            item["missed_pneumonia_0.7"] - item["missed_pneumonia_0.5"] for item in counted),
        "false_alarms_removed_at_0.7": sum(
            item["false_alarms_0.5"] - item["false_alarms_0.7"] for item in counted),
        "decision": "Keep 0.5. Recorded as a tested and rejected idea.",
        "files": [sweep_path.name, verdict_path.name],
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    print(f"{'test set':24} {'n':>5} {'bal 0.5':>8} {'bal 0.7':>8} {'change':>8} {'alarms':>12} {'missed':>12}")
    for item in verdict:
        print(f"{item['test_set']:24} {item['n']:>5} {item['balanced_at_0.5']:>8.4f} "
              f"{item['balanced_at_0.7']:>8.4f} {item['change']:>+8.4f} "
              f"{item['false_alarms_0.5']:>5} -> {item['false_alarms_0.7']:<4} "
              f"{item['missed_pneumonia_0.5']:>5} -> {item['missed_pneumonia_0.7']:<4}")
    print()
    print("0.7 better on:", better or "nothing")


if __name__ == "__main__":
    main()
