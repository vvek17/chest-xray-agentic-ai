"""Compare five unchanged prompts; separate exploration from validation.

python -m prompt_engineering.run_prompt_logs --phase exploration
python -m prompt_engineering.run_prompt_logs --phase validation

Only original Training and Validation images are eligible. Testing is never
read. Offline mode generates answers despite a failed scope check; the gated
counterfactual is reported separately. This is not the current dashboard's
conditional-review policy, and ten exploration images cannot select a winner.
"""

import argparse
import hashlib
import json
import math
import random
import re
import sys
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PIL import Image
from backend import config
from backend.clean_image import clean_xray
from backend.medgemma import ask_medgemma, load_medgemma, read_answer
from backend.predict import predict
from backend.xray_check import ACCEPTED, check_xray, load_checker
from prompt_engineering.photos import IMAGE_TYPES, get_examples
from prompt_engineering.prompts import PROMPTS

PROMPT_NAMES = ("2c_v1", "2c_fs1", "label_only", "with_score", "double_check")
BINARY_CLASSES = ["Normal", "Pneumonia"]
PROMPT_LABELS = dict(zip(PROMPT_NAMES, ("No hint", "No hint + 2 examples", "Hint only", "Hint + score", "Double-check")))
SCORE_KEYS = {"Normal": "normal", "Pneumonia": "pneumonia"}


def identity(path):
    """Filename-derived patient groups; unknown identities remain unverified."""
    stem = path.stem
    match = re.match(r"person(\d+)_", stem, re.I)
    if match:
        return "guangzhou:person" + match[1], "guangzhou_paediatric"
    for prefix, source in (("CHNCXR_", "shenzhen"), ("MCUCXR_", "montgomery"),
                           ("NORMAL", "guangzhou_paediatric"), ("IM-", "guangzhou_paediatric"),
                           ("Normal-", "tb_database")):
        if stem.startswith(prefix):
            return source + ":" + stem, source
    return "unknown:" + stem, "unknown"


def pool(folder):
    return [(path.resolve(), label) for label in BINARY_CLASSES
            for path in sorted((folder / label).rglob("*"))
            if path.is_file() and path.suffix.lower() in IMAGE_TYPES]


def sample_cases(items, per_class, seed, excluded=()):
    rng, chosen, used = random.Random(seed), [], set(excluded)
    for label in BINARY_CLASSES:
        paths = sorted(path for path, disease in items if disease == label)
        rng.shuffle(paths)
        group = []
        for path in paths:
            patient, source = identity(path)
            if patient in used:
                continue
            used.add(patient)
            group.append({"path": str(path), "true_label": label,
                          "patient_id": patient, "source": source})
            if len(group) == per_class:
                break
        if len(group) != per_class:
            raise ValueError(f"Need {per_class} distinct eligible {label} patients; found {len(group)}.")
        chosen.extend(group)
    return sorted(chosen, key=lambda case: case["path"])


def protocol(phase, per_class, seed, image_dir=None):
    """Use original partitions, exclude example patients and known training patients."""
    training = pool(config.TRAIN_DIR)
    validation = pool(config.VAL_DIR)
    train_ids = {identity(path)[0] for path, _ in training}
    val_ids = {identity(path)[0] for path, _ in validation}
    # Context examples must come from original Training, never a pooled test split.
    example_pool = [(path, label) for path, label in training if identity(path)[0] not in val_ids]
    selected = get_examples(BINARY_CLASSES, 1, photos=example_pool)
    example_ids = {identity(path)[0] for path, _ in selected}
    examples = [{"path": str(path), "label": label, "patient_id": identity(path)[0]}
                for path, label in selected]
    items = pool(image_dir) if image_dir is not None else (training if phase == "exploration" else validation)
    if image_dir is not None and phase != "exploration":
        raise ValueError("Custom image folders are exploration-only; validation uses original Validation.")
    excluded = example_ids | (val_ids if phase == "exploration" else train_ids)
    cases = sample_cases(items, per_class, seed, excluded)
    # File content duplicates are screened as well as inferred patient identities.
    hashes = set()
    example_hashes = {hashlib.sha256(Path(item["path"]).read_bytes()).hexdigest() for item in examples}
    for case in cases:
        digest = hashlib.sha256(Path(case["path"]).read_bytes()).hexdigest()
        if digest in hashes or digest in example_hashes:
            raise ValueError("Duplicate target or context image content in the selected cohort.")
        hashes.add(digest)
        case["sha256"] = digest
    if phase == "validation":
        selected_hashes = {case["sha256"] for case in cases}
        for path, _ in training:
            if hashlib.sha256(path.read_bytes()).hexdigest() in selected_hashes:
                raise ValueError("A validation image is byte-identical to a training image.")
    return {"phase": phase, "seed": seed, "per_class": per_class,
            "purpose": "debugging only" if phase == "exploration" else "preliminary prompt selection; not a final test",
            "mode": "offline_all_prompts", "cases": cases, "examples": examples,
            "original_train_val_patient_overlap": len(train_ids & val_ids),
            "selected_training_patient_overlap": len({case["patient_id"] for case in cases} & train_ids) if phase == "validation" else None,
            "test_set": "not read or evaluated",
            "limitations": ["Patient IDs inferred from filenames; independence is not established for all sources.",
                            "Pneumonia source and age are confounded with class.",
                            "Source/pretraining overlap is unverified.",
                            "Offline generations are not current-dashboard evaluations."]}


def choose_images(folder, seed):
    return [Path(case["path"]) for case in sample_cases(pool(folder), 5, seed)]


def binary_hint(scores):
    for label in config.CLASS_NAMES:
        if label not in scores or not math.isfinite(scores[label]) or not 0 <= scores[label] <= 1:
            raise ValueError("Invalid classifier sigmoid score: " + label)
    total = scores["Normal"] + scores["Pneumonia"]
    if total <= 0:
        raise ValueError("Both binary scores are zero.")
    label = max(BINARY_CLASSES, key=scores.get)
    return {"label": label, "score": scores[label] / total}


def build_prompt(definition, scores):
    """Restore legacy formatting without depending on removed frontend helpers."""
    prompt = dict(definition)
    if "{label}" in prompt["user"] or "{conf" in prompt["user"]:
        hint = binary_hint(scores)
        prompt["user"] = prompt["user"].format(label=hint["label"], conf=hint["score"])
    return prompt


def recognized_answer(raw):
    return read_answer(raw.strip(), BINARY_CLASSES) if raw.strip() in BINARY_CLASSES else "Other"


class Models:
    def __init__(self):
        self.checker = None
        self.medgemma = None

    def classifier(self):
        if self.checker is None:
            self.checker = load_checker()
        return ({key: self.checker[key] for key in ("processor", "model", "number_type")}
                | self.checker["four"] | {"activation": "sigmoid"})

    def generator(self):
        if self.medgemma is None:
            self.medgemma = load_medgemma()
        return self.medgemma


def save_log(path, log):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(log, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def infer_case(case, definition, models, example_cases, mode="offline_all_prompts"):
    start = perf_counter()
    row = {"image_path": case["path"], "actual_label": case["true_label"],
           "patient_id": case["patient_id"], "source": case["source"],
           "input": None, "output": {"scores": None, "medgemma_raw": None},
           "final_output": "Needs review", "time_s": {}}
    stage = "clean"

    def timed(name, action):
        nonlocal stage
        stage = name
        tick = perf_counter()
        try:
            return action()
        finally:
            row["time_s"][name] = perf_counter() - tick

    try:
        image = timed("clean", lambda: clean_xray(case["path"]))
        scope = timed("scope_check", lambda: check_xray(models.checker, image))
        row["scope_check"] = {key: scope[key] for key in ("status", "reason") if key in scope}
        if mode == "scope_gated" and scope["status"] != ACCEPTED:
            row["skipped"] = "Scope gate failed; classifier, comparison and generation skipped."
            return row
        scores = timed("classifier", lambda: predict(models.classifier(), image))
        hint = binary_hint(scores)
        row["output"]["scores"] = {key: scores[label] for label, key in SCORE_KEYS.items()}
        prompt = build_prompt(definition, scores)
        row["input"] = prompt["user"]
        examples = []
        if definition.get("examples_per_class", 0):
            for item in example_cases:
                example = clean_xray(item["path"])
                if example.size == image.size and example.tobytes() == image.tobytes():
                    raise ValueError("Target is a solved example.")
                examples.append((example, item["label"]))
            row["examples"] = example_cases
        raw = timed("medgemma", lambda: ask_medgemma(models.generator(), image, prompt, examples))
        row["output"]["medgemma_raw"] = raw
        label = recognized_answer(raw)
        if scope["status"] == ACCEPTED and label == hint["label"]:
            row["final_output"] = label
    except Exception as error:
        row["error"] = {"stage": stage, "message": f"{type(error).__name__}: {error}"}
    finally:
        row["time_s"]["total"] = perf_counter() - start
    return row


def wilson(correct, count):
    if not count:
        return None
    z = 1.959963984540054
    p, denominator = correct / count, 1 + z * z / count
    center = (p + z * z / (2 * count)) / denominator
    margin = z * math.sqrt(p * (1 - p) / count + z * z / (4 * count * count)) / denominator
    return [max(0, center - margin), min(1, center + margin)]


def summarize(rows):
    matrix = [[0] * 3 for _ in BINARY_CLASSES]
    for row in rows:
        true = BINARY_CLASSES.index(row["actual_label"])
        predicted = recognized_answer(row["output"].get("medgemma_raw") or "")
        column = (BINARY_CLASSES + ["Other"]).index(predicted)
        matrix[true][column] += 1
    count = len(rows)
    correct = sum(matrix[i][i] for i in range(2))
    recalls, f1s = [], []
    for i in range(2):
        tp = matrix[i][i]
        support = sum(matrix[i])
        predicted_count = sum(matrix[j][i] for j in range(2))
        recall = tp / support if support else None
        precision = tp / predicted_count if predicted_count else 0
        recalls.append(recall)
        f1s.append(2 * precision * recall / (precision + recall) if recall is not None and precision + recall else 0)
    scope_accepted = [row for row in rows if row.get("scope_check", {}).get("status") == ACCEPTED]
    answered = [row for row in rows if row["final_output"] in BINARY_CLASSES]
    answered_correct = sum(row["final_output"] == row["actual_label"] for row in answered)
    sources = []
    for source in sorted({row.get("source", "unknown") for row in rows}):
        for label in BINARY_CLASSES:
            group = [row for row in rows if row.get("source", "unknown") == source and row["actual_label"] == label]
            if group:
                hits = sum(recognized_answer(row["output"].get("medgemma_raw") or "") == label for row in group)
                sources.append({"source": source, "class": label, "n": len(group), "correct": hits, "accuracy": hits / len(group)})
    return {"n": count, "raw_correct": correct, "per_source": sources, "raw_accuracy": correct / count if count else None,
            "accuracy_wilson_95": wilson(correct, count),
            "balanced_accuracy": sum(recalls) / 2 if None not in recalls else None,
            "macro_f1": sum(f1s) / 2,
            "confusion_matrix": matrix, "confusion_labels": BINARY_CLASSES + ["Other"],
            "invalid_or_missing_answers": sum(row[2] for row in matrix),
            "errors": sum("error" in row for row in rows), "scope_accepted": len(scope_accepted),
            "controller_answered": len(answered), "controller_correct": answered_correct,
            "coverage": len(answered) / count if count else None,
            "accuracy_among_answered": answered_correct / len(answered) if answered else None,
            "scope_gated_counterfactual": {"generation_calls": len(scope_accepted),
                                            "skipped_by_scope": count - len(scope_accepted)},
            "controller_note": "Scope+agreement legacy rule; not the current dashboard's conditional review."}


def write_comparison(folder):
    logs = [json.loads((folder / f"{name}.json").read_text()) for name in PROMPT_NAMES
            if (folder / f"{name}.json").exists()]
    if not logs:
        return
    cohorts = [[row["image_path"] for row in log["results"]] for log in logs]
    same_cohort = all(cohort == cohorts[0] for cohort in cohorts)
    manifest = json.loads((folder / "manifest.json").read_text())
    expected = [case["path"] for case in manifest["cases"]]
    complete = len(logs) == len(PROMPT_NAMES) and all(cohort == expected for cohort in cohorts)
    lines = ["Preliminary prompt comparison", "", f"Same ordered images across logs: {same_cohort}", f"All five logs complete: {complete}",
             "Raw accuracy includes scope failures and is NOT dashboard accuracy.",
             "Prompt | N | Correct | Raw accuracy | Wilson 95% | Coverage | Errors"]
    summaries = []
    for log in logs:
        metrics = summarize(log["results"])
        summaries.append({"prompt": log["prompt_name"], **metrics})
        interval = metrics["accuracy_wilson_95"]
        lines.append(f"{log['prompt_name']} | {metrics['n']} | {metrics['raw_correct']} | "
                     f"{metrics['raw_accuracy']:.1%} | [{interval[0]:.1%}, {interval[1]:.1%}] | "
                     f"{metrics['coverage']:.1%} | {metrics['errors']}")
    ranked = sorted(summaries, key=lambda item: item["raw_accuracy"], reverse=True)
    if complete and len(ranked) > 1:
        a, b = [item["accuracy_wilson_95"] for item in ranked[:2]]
        overlap = max(a[0], b[0]) <= min(a[1], b[1])
        lines += ["", f"Top two Wilson intervals overlap: {overlap}.",
                  "These small, paired cohorts do not establish a winning prompt. No default was changed."]
    paired = []
    if complete:
        baseline = next(log for log in logs if log["prompt_name"] == "2c_v1")
        for log in logs:
            fixed, broken = 0, 0
            for base_row, candidate in zip(baseline["results"], log["results"]):
                true = base_row["actual_label"]
                before = recognized_answer(base_row["output"].get("medgemma_raw") or "") == true
                after = recognized_answer(candidate["output"].get("medgemma_raw") or "") == true
                fixed += int(after and not before)
                broken += int(before and not after)
            paired.append({"prompt": log["prompt_name"], "baseline": "2c_v1",
                           "baseline_errors_fixed": fixed, "correct_baseline_answers_broken": broken})
    save_log(folder / "comparison.json", {"same_cohort": same_cohort, "complete": complete,
             "phase": manifest["phase"], "prompts": summaries, "paired_vs_no_hint": paired})
    (folder / "comparison.txt").write_text("\n".join(lines) + "\n")


def run(image_dir, output_dir, seed=config.SEED, phase="exploration", per_class=5, prepare_only=False, models=None):
    experiment = protocol(phase, per_class, seed, image_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = output_dir / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != experiment:
        raise ValueError("Existing manifest differs; choose a new output directory.")
    save_log(manifest, experiment)
    if prepare_only:
        return experiment
    models = models or Models()
    # Preflight once: do not manufacture five logs full of repeated model-load errors.
    models.classifier()
    models.generator()
    for name in PROMPT_NAMES:
        started = perf_counter()
        definition = PROMPTS[name]
        log = {"prompt_name": name, "prompt_content": definition["system"] + "\n\n" + definition["user"],
               "phase": phase, "mode": experiment["mode"], "seed": seed, "examples": experiment["examples"] if definition.get("examples_per_class") else [],
               "total_time_s": 0, "results": []}
        destination = output_dir / f"{name}.json"
        for index, case in enumerate(experiment["cases"], 1):
            row = infer_case(case, definition, models, experiment["examples"])
            log["results"].append(row)
            log["total_time_s"] = perf_counter() - started
            save_log(destination, log)
            print(f"{phase} {name} [{index}/{len(experiment['cases'])}]: {row['final_output']}", flush=True)
        write_comparison(output_dir)
    return experiment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("exploration", "validation"), default="exploration")
    parser.add_argument("--image-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--seed", type=int, default=config.SEED)
    parser.add_argument("--per-class", type=int)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    per_class = args.per_class if args.per_class is not None else (5 if args.phase == "exploration" else 20)
    if per_class < 1:
        parser.error("--per-class must be positive")
    folder = args.output_dir or config.PROJECT_ROOT / "logs/prompt_runs" / args.phase
    try:
        run(args.image_dir, folder, args.seed, args.phase, per_class, args.prepare_only)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Prompt experiment stopped: {error}\n")


if __name__ == "__main__":
    main()
