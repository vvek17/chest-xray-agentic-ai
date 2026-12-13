"""Re-test the 200 Bangladesh X-rays with the updated hybrid decision rules.

Why this is a replay and not a new run
--------------------------------------
The new rules changed only the decision, not the models. For every one of the 200
images the first run already saved:

  - each model's two raw numbers (logits),
  - each model's calibrated score,
  - the free text MedGemma wrote for every disagreement.

So the new decision can be worked out from the saved numbers. This script feeds
those saved numbers back into the real, updated run_review function. Nothing is
re-predicted and no model is loaded, so the answer is exact rather than an
approximation. Three checks below prove the replay matches the first run.

The first run is never changed. Everything new is written next to this file.
"""

import csv
import json
from pathlib import Path
import sys

from PIL import Image

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
sys.path.insert(0, str(PROJECT))

from backend import conditional_review as review   # noqa: E402
from training.train_medgemma import file_sha256     # noqa: E402

FIRST_RUN = PROJECT / "research/08_final_test_bangladesh/first_run"
RAW = FIRST_RUN / "bangladesh_pipeline_results.jsonl"
EVAL = review.EVALUATION
LABELS = ("Normal", "Pneumonia")


# ============================================================
# Step 1. Prove we are using the same policy and the same images
# ============================================================
# The first run saved each file under the folder it had then. The folders were
# renamed later to follow the paper, so a new path is turned back into the old
# one before its fingerprint is compared. The files themselves did not change.
OLD_FOLDERS = {
    "research/05_hybrid_model/": "results/hybrid_evaluation/",
    "research/03_medsiglip_model/": "results/multisource_corrected/",
    "research/04_medgemma_model/": "results/medgemma_multisource_15_35_60/",
    "research/08_final_test_bangladesh/first_run/": "results/hybrid_tested/",
}


def recorded_path(path):
    """The path this file had when the first run saved its fingerprint."""
    text = str(path)
    for new, old in OLD_FOLDERS.items():
        text = text.replace(new, old)
    return text


def check_inputs(rows):
    """The policy, the weights and the images must be the ones the first run used."""
    saved = json.loads((FIRST_RUN / "bangladesh_run_identity.json").read_text())
    same = {
        EVAL / "controller_validation_policy.json",
        EVAL / "independent_validation_metrics.json",
        FIRST_RUN / "bangladesh_selected_manifest.csv",
        *review.CHECKPOINTS.values(),
    }
    for path in same:
        if file_sha256(path) != saved[recorded_path(path)]:
            raise ValueError(f"This file changed since the first run: {path}")
    # The one file that is meant to differ is the decision code itself.
    rule_file = Path(review.__file__)
    changed_rules = file_sha256(rule_file) != saved[recorded_path(rule_file)]
    for row in rows:
        if file_sha256(Path(row["path"])) != row["sha256"]:
            raise ValueError(f"Image changed: {row['path']}")
    return changed_rules


# ============================================================
# Step 2. Replay one image through the updated rules
# ============================================================
def replay(row, policy, validation):
    """Give run_review the saved numbers and the saved text, nothing else."""
    saved = row["pipeline"]
    logits = {
        name: [entry["logits"]["Normal"], entry["logits"]["Pneumonia"]]
        for name, entry in saved["predictions"].items()
    }
    calls = {"generate": 0}

    def generate(_image):
        calls["generate"] += 1
        if saved["additional_analysis_status"] != "finished":
            raise AssertionError("The first run has no saved text for this image.")
        return saved["additional_analysis"]

    with Image.open(row["path"]) as handle:
        original = handle.convert("RGB")
    result = review.run_review(
        original,
        {name: (lambda _image, name=name: logits[name]) for name in review.MODELS},
        policy, validation, None, generate,
    )

    # ---- The three checks that prove the replay is faithful ----
    for name, entry in result["predictions"].items():
        old = saved["predictions"][name]
        if entry["label"] != old["label"]:
            raise ValueError(f"{row['file']}: {name} label changed in the replay.")
        for label in LABELS:
            if abs(entry["calibrated_scores"][label] - old["calibrated_scores"][label]) > 1e-9:
                raise ValueError(f"{row['file']}: {name} calibrated score changed in the replay.")
    if "reliability_check" in result:
        gap = abs(result["reliability_check"]["image_contrast"] - saved["reliability_check"]["image_contrast"])
        if gap > 1e-9:
            raise ValueError(f"{row['file']}: the image contrast changed in the replay.")
    expected_calls = 1 if saved["additional_analysis_status"] == "finished" else 0
    if calls["generate"] != expected_calls:
        raise ValueError(f"{row['file']}: the extra analysis ran {calls['generate']} times, expected {expected_calls}.")
    return result


# ============================================================
# Step 3. Count what changed
# ============================================================
def counts(records):
    answered = [r for r in records if r["new_status"] == "accepted"]
    correct = [r for r in answered if r["new_decision"] == r["truth"]]
    normals = [r for r in answered if r["truth"] == "Normal"]
    sick = [r for r in answered if r["truth"] == "Pneumonia"]
    return {
        "images": len(records),
        "answered": len(answered),
        "sent_to_human_review": len(records) - len(answered),
        "coverage": len(answered) / len(records),
        "correct_among_answered": len(correct),
        "incorrect_among_answered": len(answered) - len(correct),
        "accuracy_among_answered": len(correct) / len(answered) if answered else None,
        "correct_out_of_all_200": len(correct) / len(records),
        "pneumonia_found_among_answered": (
            sum(r["new_decision"] == "Pneumonia" for r in sick) / len(sick) if sick else None
        ),
        "normal_kept_among_answered": (
            sum(r["new_decision"] == "Normal" for r in normals) / len(normals) if normals else None
        ),
        "answered_normal_images": len(normals),
        "answered_pneumonia_images": len(sick),
    }


def one_model(rows, name, only=None):
    """How one model alone did, on all 200 or on a chosen subset."""
    chosen = [r for r in rows if only is None or r["file"] in only]
    right = sum(r["pipeline"]["predictions"][name]["label"] == r["reference_label"] for r in chosen)
    found = sum(r["pipeline"]["predictions"][name]["label"] == "Pneumonia" and r["reference_label"] == "Pneumonia"
                for r in chosen)
    kept = sum(r["pipeline"]["predictions"][name]["label"] == "Normal" and r["reference_label"] == "Normal"
               for r in chosen)
    sick = sum(r["reference_label"] == "Pneumonia" for r in chosen)
    well = sum(r["reference_label"] == "Normal" for r in chosen)
    return {
        "images": len(chosen), "correct": right, "accuracy": right / len(chosen) if chosen else None,
        "pneumonia_found": f"{found}/{sick}", "normal_kept": f"{kept}/{well}",
    }


def compare(records, rows):
    """The honest comparison: the hybrid answers fewer images, so compare on the same ones."""
    answered = {r["file"] for r in records if r["new_status"] == "accepted"}
    correct = sum(r["new_decision"] == r["truth"] for r in records if r["new_status"] == "accepted")
    return {
        "note": "The hybrid answers 175 of 200. The two single-model columns are shown twice: "
                "on all 200, and on only the 175 the hybrid answered.",
        "all_200": {
            "medsiglip_alone": one_model(rows, "MedSigLIP"),
            "medgemma_alone": one_model(rows, "MedGemma"),
            "updated_hybrid": {
                "images": 200, "correct": correct, "accuracy": correct / 200,
                "note": "25 images have no answer, so they count as not correct here.",
            },
        },
        "only_the_175_the_hybrid_answered": {
            "medsiglip_alone": one_model(rows, "MedSigLIP", answered),
            "medgemma_alone": one_model(rows, "MedGemma", answered),
            "updated_hybrid": {
                "images": len(answered), "correct": correct, "accuracy": correct / len(answered),
            },
        },
    }


def main():
    rows = [json.loads(line) for line in RAW.read_text().splitlines()]
    assert len(rows) == 200 and len({r["group_id"] for r in rows}) == 200
    changed_rules = check_inputs(rows)
    policy = json.loads((EVAL / "controller_validation_policy.json").read_text())
    validation = json.loads((EVAL / "independent_validation_metrics.json").read_text())

    records = []
    for index, row in enumerate(rows, 1):
        saved, result = row["pipeline"], replay(row, policy, validation)
        resolution = result.get("disagreement_resolution") or {}
        scores = resolution.get("weighted_scores") or {}
        winner = max(scores, key=scores.get) if scores else None
        records.append({
            "number": index,
            "file": row["file"],
            "truth": row["reference_label"],
            "medsiglip": saved["predictions"]["MedSigLIP"]["label"],
            "medgemma": saved["predictions"]["MedGemma"]["label"],
            "models_agree": saved["predictions"]["MedSigLIP"]["label"] == saved["predictions"]["MedGemma"]["label"],
            "extra_analysis": result["additional_analysis_status"],
            "combined_winner": winner or "",
            "combined_score": round(scores[winner], 6) if winner else "",
            "above_70": ("yes" if scores[winner] > 0.70 else "no") if winner else "",
            "analysis_reading": resolution.get("analysis_label") or ("none stated" if winner else ""),
            "analysis_opposes": "yes" if resolution.get("analysis_conflicts") else ("no" if winner else ""),
            "new_decision": result["decision"],
            "new_status": result["status"],
            "new_correct": "yes" if result["decision"] == row["reference_label"] else
                           ("no" if result["status"] == "accepted" else ""),
            "first_run_decision": saved["decision"],
            "first_run_status": saved["status"],
            "new_reasons": " | ".join(result["reasons"]),
        })

    with (HERE / "bangladesh_new_rule.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    agreed = [r for r in records if r["models_agree"]]
    differed = [r for r in records if not r["models_agree"]]
    summary = {
        "what_this_is": "The 200 audited Bangladesh X-rays re-decided with the updated hybrid rules. "
                        "The model numbers and the extra-analysis text are the saved ones from the first run.",
        "decision_code_changed_since_first_run": changed_rules,
        "first_run": {
            "answered": sum(r["first_run_status"] == "accepted" for r in records),
            "sent_to_human_review": sum(r["first_run_status"] == "needs_review" for r in records),
            "note": "The first run also ran the old four-class scope gate, which rejected 171 of the 200 "
                    "images on its own. That gate is not part of the updated rules.",
        },
        "new_rules_all_200": counts(records),
        "new_rules_when_models_agreed": counts(agreed),
        "new_rules_when_models_disagreed": counts(differed),
        "route_counts": {
            "models_agreed_accepted_at_once": len(agreed),
            "models_disagreed_extra_analysis_ran": len(differed),
            "disagreements_resolved_above_70": sum(r["new_status"] == "accepted" for r in differed),
            "disagreements_still_human_review": sum(r["new_status"] == "needs_review" for r in differed),
        },
        "disagreement_detail": {
            "below_or_at_70_percent": sum(r["above_70"] == "no" for r in differed),
            "above_70_percent": sum(r["above_70"] == "yes" for r in differed),
            "above_70_but_text_opposed": sum(r["above_70"] == "yes" and r["analysis_opposes"] == "yes" for r in differed),
            "text_stated_a_class": sum(r["analysis_reading"] not in ("none stated", "") for r in differed),
            "text_stated_nothing": sum(r["analysis_reading"] == "none stated" for r in differed),
        },
        "compared_with_one_model_alone": compare(records, rows),
        "answered_confusion_matrix": {
            f"truth_{truth}_called_{called}": sum(
                r["truth"] == truth and r["new_decision"] == called
                for r in records if r["new_status"] == "accepted"
            )
            for truth in LABELS for called in LABELS
        },
        "caveat": "These are model scores on one external hospital. They are not clinically validated "
                  "probabilities and this is not a diagnosis.",
    }
    (HERE / "bangladesh_new_rule_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
