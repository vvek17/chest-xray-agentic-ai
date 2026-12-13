"""Run the CURRENT Analyze X-ray workflow, not the old five-prompt experiment.

python -m prompt_engineering.check_dashboard_workflow --prepare-only
python -m prompt_engineering.check_dashboard_workflow

Writes five checking files under logs/dashboard_workflow_checks. Model functions,
policy, calibration, thresholds, and the user-review database are not changed.
"""

import argparse
from collections import Counter
import csv
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import random
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend import conditional_review as review
from backend.xray_check import load_checker
from frontend import agent_review, prompt_classifiers

ROOT = review.ROOT
OUT = ROOT / "logs/dashboard_workflow_checks"
LABELS = ("Normal", "Pneumonia")


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def cohorts(seed=42):
    siglip = read_csv(ROOT / "results/multisource_corrected/dataset_manifest.csv")
    gemma = read_csv(ROOT / "results/medgemma_multisource_15_35_60/dataset_splits.csv")
    controller = read_csv(review.EVALUATION / "dataset_splits.csv")
    group = lambda row: (row["source"], row["patient_group"])
    training_groups = {group(row) for row in siglip if row["split"] == "train"}
    training_groups |= {group(row) for row in gemma if row["split"] == "Training"}
    development_groups = {group(row) for row in gemma if row["split"] == "Validation"}
    development_groups |= {group(row) for row in controller if row["phase"] == "validation"}
    training_hashes = {row[key] for row in siglip if row["split"] == "train" for key in ("old_sha256", "new_sha256")}
    training_hashes |= {row[key] for row in gemma if row["split"] == "Training" for key in ("sha256", "source_image_sha256")}
    rng = random.Random(seed)
    result = {}
    for phase, partition, quotas in (("exploration", "train", {"Guangzhou": 3, "NIH": 2}),
                                    ("validation", "val", {"Guangzhou": 10, "NIH": 10})):
        selected, used = [], set()
        for label in LABELS:
            for source, count in quotas.items():
                pool = sorted([row for row in siglip if row["split"] == partition and row["role"] == "main"
                               and row["label"] == label and row["source"] == source], key=lambda row: row["new_path"])
                rng.shuffle(pool)
                cell = []
                for row in pool:
                    patient = group(row)
                    if patient in used:
                        continue
                    if phase == "validation" and (patient in training_groups | development_groups
                            or {row["old_sha256"], row["new_sha256"]} & training_hashes):
                        continue
                    path = Path(row["new_path"])
                    if digest(path) != row["new_sha256"]:
                        raise ValueError(f"Image hash mismatch: {path}")
                    used.add(patient)
                    cell.append({"path": str(path), "label": label, "source": source,
                                 "patient_id": "|".join(patient), "sha256": row["new_sha256"],
                                 "source_sha256": row["old_sha256"]})
                    if len(cell) == count:
                        break
                if len(cell) != count:
                    raise ValueError(f"Insufficient eligible {phase} {source}/{label} patients.")
                selected += cell
        result[phase] = sorted(selected, key=lambda row: row["path"])
    train, val = result.values()
    assert not {row["patient_id"] for row in train} & {row["patient_id"] for row in val}
    assert not {row["sha256"] for row in train} & {row["sha256"] for row in val}
    return {"seed": seed, "workflow": "frontend.agent_review.analyze_case", "cohorts": result,
            "cohort_sources": {phase: dict(Counter(row["source"] + "/" + row["label"] for row in rows)) for phase, rows in result.items()},
            "validation_training_group_overlap": 0,
            "validation_prior_gemma_validation_or_controller_calibration_group_overlap": 0,
            "test_images_read": False,
            "limitations": ["Validation uses the existing MedSigLIP validation partition; it is not a pristine final test.",
                            "Patient groups come from the existing audited manifests, not independently verified clinical IDs.",
                            "Guangzhou age/source differences and public-data pretraining overlap remain limitations."]}


def metrics(rows, model=None):
    correct = incorrect = answered = 0
    for row in rows:
        result = row["result"]
        if model:
            label = result.get("predictions", {}).get(model, {}).get("label")
        else:
            label = result.get("decision") if result.get("status") == "accepted" else None
        if label in LABELS:
            answered += 1
            correct += int(label == row["actual_label"])
            incorrect += int(label != row["actual_label"])
    n = len(rows)
    return {"n": n, "answered": answered, "correct": correct, "incorrect": incorrect,
            "needs_review_or_failed": n - answered,
            "coverage": answered / n if n else None,
            "correct_fraction_all": correct / n if n else None,
            "accuracy_among_answered": correct / answered if answered else None}


def summarize(rows):
    individual = {name: metrics(rows, name) for name in review.MODELS}
    final = metrics(rows)
    extra = Counter(row["result"].get("additional_analysis_status", "unknown") for row in rows)
    per_source = {source: metrics([row for row in rows if row["source"] == source]) for source in sorted({row["source"] for row in rows})}
    return {"individual_models": individual, "current_dashboard_workflow": final,
            "additional_analysis_routes": dict(extra), "per_source": per_source,
            "failures": sum("error" in row or len(row["result"].get("predictions", {})) != 2
                            or row["result"].get("additional_analysis_status") == "failed" for row in rows),
            "interpretation": "Matches to dataset labels, not verified diagnoses. Reviewed cases are not counted as correct."}


@lru_cache(maxsize=1)
def get_siglip():
    return load_checker()


@lru_cache(maxsize=1)
def get_gemma():
    return prompt_classifiers.load_medgemma_classifier()


def run_case(case):
    tick = perf_counter()
    row = {"image_path": case["path"], "actual_label": case["label"], "source": case["source"], "patient_id": case["patient_id"]}
    try:
        if digest(case["path"]) != case["sha256"]:
            raise ValueError("Selected image changed after cohort freezing.")
        original = agent_review.decode_upload(Path(case["path"]).read_bytes())
        # Exact UI entry point and the same loader factories, without saving a user case.
        row["result"] = agent_review.analyze_case(original, get_siglip, get_gemma)
    except Exception as error:
        row["error"] = f"{type(error).__name__}: {error}"
        row["result"] = {"status": "needs_review", "decision": "Uncertain", "predictions": {},
                         "additional_analysis_status": "failed", "reasons": [row["error"]]}
    row["time_s"] = perf_counter() - tick
    return row


def write_other_checks(folder, manifest, fingerprints):
    known_tests = folder / "regression_tests.json"
    tests = json.loads(known_tests.read_text()) if known_tests.exists() else {"status": "not yet recorded"}
    save(folder / "checking3.json", {"checking": 3, "title": "Current dashboard failure and route regression checks", "tests": tests,
        "rules": {"agreement": "Accept matching labels regardless of initial score.",
                  "disagreement": "Run the existing three additional analysis steps.",
                  "resolution": "Combined score must exceed 0.70 and extra analysis must not contradict the candidate.",
                  "error": "Return human review when classifier or generation fails.",
                  "scope": "Legacy scope checker is intentionally not part of this workflow."}})
    save(folder / "checking4.json", {"checking": 4, "title": "Current model dataset separation", "manifest": manifest,
        "checkpoint_sha256": {name: digest(path) for name, path in review.CHECKPOINTS.items()},
        "policy_sha256": digest(review.EVALUATION / "controller_validation_policy.json"), "final_test_performed": False})
    phases = {}
    for number, phase in ((1, "exploration"), (2, "validation")):
        path = folder / f"checking{number}.json"
        if path.exists():
            data = json.loads(path.read_text())
            phases[phase] = {"complete": data["complete"], "summary": data["summary"]}
    unchanged = all(digest(ROOT / name) == value for name, value in fingerprints.items())
    save(folder / "checking5.json", {"checking": 5, "title": "Ensure results represent the current dashboard workflow",
        "entry_point": "frontend.agent_review.analyze_case", "results": phases,
        "independent_analysis_prompt": review.ANALYSIS_PROMPT,
        "disagreement_cutoff": review.DISAGREEMENT_CUTOFF,
        "old_five_prompt_experiments_used": False, "core_files_unchanged": unchanged,
        "core_files_sha256": fingerprints, "database_written": False,
        "definitions": {"coverage": "Answered cases / all cases.", "correct_fraction_all": "Correct final answers / all cases; reviewed cases are not correct answers.",
                        "accuracy_among_answered": "Correct final answers / answered cases only.",
                        "calibrated_scores": "Existing validation-calibrated research scores, not clinical probabilities."}})
    assert unchanged


def run(folder=OUT, prepare_only=False):
    folder.mkdir(parents=True, exist_ok=True)
    manifest = cohorts()
    manifest_file = folder / "manifest.json"
    if manifest_file.exists() and json.loads(manifest_file.read_text()) != manifest:
        raise ValueError("Frozen cohort differs; choose another output folder.")
    save(manifest_file, manifest)
    names = ("frontend/agent_review.py", "frontend/app.py", "frontend/prompt_classifiers.py", "backend/conditional_review.py", "backend/xray_check.py", "backend/config.py")
    fingerprints = {name: digest(ROOT / name) for name in names}
    write_other_checks(folder, manifest, fingerprints)
    if prepare_only:
        return
    # Preflight cached weights and policy once. Generation remains lazy, as in the UI.
    agent_review.get_reference_and_heads()
    get_siglip()
    get_gemma()
    for number, phase in ((1, "exploration"), (2, "validation")):
        rows = []
        path = folder / f"checking{number}.json"
        for i, case in enumerate(manifest["cohorts"][phase], 1):
            row = run_case(case)
            rows.append(row)
            save(path, {"checking": number, "title": f"Current dashboard {phase} results", "phase": phase,
                        "workflow": "frontend.agent_review.analyze_case", "complete": len(rows) == len(manifest["cohorts"][phase]),
                        "summary": summarize(rows), "results": rows})
            print(f"{phase} [{i}/{len(manifest['cohorts'][phase])}] {row['result']['decision']} ({row['time_s']:.1f}s)", flush=True)
        write_other_checks(folder, manifest, fingerprints)
    lines = ["CURRENT Analyze X-ray workflow results", "", "Phase | Model/workflow | Correct | Answered | Total | Human review/missing"]
    for number, phase in ((1, "exploration"), (2, "validation")):
        data = json.loads((folder / f"checking{number}.json").read_text())
        for name, item in (data["summary"]["individual_models"] | {"Dashboard workflow": data["summary"]["current_dashboard_workflow"]}).items():
            lines.append(f"{phase} | {name} | {item['correct']} | {item['answered']} | {item['n']} | {item['needs_review_or_failed']}")
    lines += ["", "No old prompt experiments are included. The dashboard's extra-analysis prompt and rules are unchanged.",
              "Reviewed cases are not counted as correct. Accuracy among answered cases must be read alongside coverage.",
              "Both sources and both labels are represented in validation. This is a validation replay, not an independent final test.",
              "No test images were evaluated, and no user-review database records were created."]
    (folder / "results.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=OUT)
    args = parser.parse_args()
    run(args.output_dir, args.prepare_only)
