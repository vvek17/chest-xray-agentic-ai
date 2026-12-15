"""Evaluate a feature-guided MedGemma prompt on the existing experiment splits."""

import argparse
import csv
import fcntl
import json
import re
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
from sklearn.metrics import classification_report, roc_curve, ConfusionMatrixDisplay
import torch

from training import train_medgemma as baseline

# Edit the wording here. Both versions ask for the same features.
FEATURE_GUIDED_PROMPT = """Review this chest X-ray for a research classification.
Examine both lung fields for clarity, symmetry, and visible abnormalities.
Look for ground-glass-like haziness, bilateral and peripheral opacities,
patchy consolidation, lower-lung involvement, and abnormal lung markings.
Consider the visible findings before choosing Normal or COVID-19.
Do not guess patient history or invent findings. If a feature cannot be
judged on this X-ray, say so. These features alone cannot identify the virus.
Report Low, Medium, or High uncertainty about the forced choice.
Use exactly two short lines, with at most 18 words of explanation:
Findings: <brief explanation based on the image>
Uncertainty: <Low, Medium, or High>
After those lines, you will choose a class in a separate field.
Class codes: A = Normal, B = COVID-19."""

# A refinement candidate that makes the evidence rule more explicit.
REFINEMENT = (
    "If you see no convincing lung opacity or other visible abnormality, favor Normal. "
    "Favor COVID-19 only when visible findings support that pattern over Normal. "
    "Use High uncertainty when the findings are unclear or nonspecific."
)
PROMPTS = {
    "feature_guided": FEATURE_GUIDED_PROMPT,
    "explicit_evidence_rule": FEATURE_GUIDED_PROMPT.replace(
        "Use exactly two short lines", REFINEMENT + "\nUse exactly two short lines"
    ),
}
LABEL_FIELD = "\nLabel:"
MAX_FINDINGS_TOKENS = 48
OUTPUT = baseline.ROOT / "outputs" / "medgemma_prompt"
SPLIT_FILE = baseline.ROOT / "research" / "01_old_experiment" / "medgemma_first_head" / "dataset_splits.csv"


def load_split_file():
    """Read the existing roster and verify its counts and distinct groups."""
    with SPLIT_FILE.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    splits = {}
    for split, count in baseline.COUNTS.items():
        cases = [row for row in rows if row["split"] == split]
        if len(cases) != count * len(baseline.CLASSES) or any(
            sum(row["label"] == label and int(row["label_id"]) == number for row in cases) != count
            for number, label in enumerate(baseline.CLASSES)
        ):
            raise ValueError(f"Unexpected class counts in {split}.")
        splits[split] = cases
    if sum(map(len, splits.values())) != len(rows):
        raise ValueError("Unexpected split in the saved roster.")
    for field in ("sha256", "group_id", "patient_id"):
        values = [row[field] for row in rows if row[field]]
        if len(values) != len(set(values)):
            raise ValueError(f"The saved splits share a {field}.")
    return splits


def parse_findings(response):
    uncertainty = re.search(r"^Uncertainty:\s*(Low|Medium|High)\b", response, re.I | re.M)
    explanation = re.split(r"^Uncertainty:", response, maxsplit=1, flags=re.I | re.M)[0]
    explanation = re.sub(r"^Findings:\s*", "", explanation.strip(), flags=re.I)
    return explanation.strip(), uncertainty.group(1).title() if uncertainty else ""


def load_model(device):
    from transformers import AutoProcessor, Gemma3ForConditionalGeneration

    options = {"revision": baseline.MODEL_REVISION, "local_files_only": True}
    processor = AutoProcessor.from_pretrained(baseline.MODEL_ID, **options)
    model = Gemma3ForConditionalGeneration.from_pretrained(
        baseline.MODEL_ID, dtype=torch.bfloat16, attn_implementation="sdpa", **options
    )
    return processor, model.to(device).eval().requires_grad_(False)


@torch.inference_mode()
def predict(processor, model, image, prompt):
    """Generate findings first, then score the two class codes from the same model."""
    messages = [{"role": "user", "content": [
        {"type": "image", "image": image}, {"type": "text", "text": prompt},
    ]}]
    inputs = processor.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
    ).to(model.device, dtype=model.dtype)
    vision_seconds = 0.0

    def begin_vision(_module, _args):
        nonlocal vision_seconds
        baseline.synchronize(model.device)
        vision_seconds = perf_counter()

    def end_vision(_module, _args, _result):
        nonlocal vision_seconds
        baseline.synchronize(model.device)
        vision_seconds = perf_counter() - vision_seconds

    vision = model.model.vision_tower
    before = vision.register_forward_pre_hook(begin_vision)
    after = vision.register_forward_hook(end_vision)
    try:
        generated = model.generate(
            **inputs, do_sample=False, max_new_tokens=MAX_FINDINGS_TOKENS,
            use_cache=True, return_dict_in_generate=True,
        )
    finally:
        before.remove()
        after.remove()
    first = inputs["input_ids"].shape[1]
    tokens = generated.sequences[:, first:]
    response = processor.decode(tokens[0], skip_special_tokens=True).strip()

    # Remove any closing token so the label field continues the assistant's reply.
    tokenizer = processor.tokenizer
    ids = generated.sequences
    if ids.shape[1] > first and ids[0, -1].item() in tokenizer.all_special_ids:
        ids = ids[:, :-1]
    label_prefix = tokenizer.encode(LABEL_FIELD, add_special_tokens=False)
    codes = [tokenizer.encode(f" {letter}", add_special_tokens=False) for letter in ("A", "B")]
    if any(len(code) != 1 for code in codes) or codes[0] == codes[1]:
        raise ValueError("The class codes must be two different single tokens.")
    field = torch.tensor([label_prefix], dtype=ids.dtype, device=model.device)

    # Generation returns a cache through the second-to-last token.
    cache = generated.past_key_values
    if cache.get_seq_length() > ids.shape[1]:
        raise RuntimeError("The cached reply is longer than its retained text.")
    end = torch.cat((ids, field), dim=1)
    continued = model.generate(
        input_ids=end, attention_mask=torch.ones_like(end), past_key_values=cache,
        max_new_tokens=1, do_sample=False, use_cache=True,
        return_dict_in_generate=True, output_logits=True,
    )
    logits = continued.logits[0][0, [code[0] for code in codes]].float()
    scores = logits.softmax(dim=0).cpu().tolist()
    explanation, uncertainty = parse_findings(response)
    return {
        "predicted_label": baseline.CLASSES[int(np.argmax(scores))],
        "score_normal": scores[0], "score_covid19": scores[1],
        "explanation": explanation, "uncertainty": uncertainty, "raw_response": response,
        "feature_extraction_seconds": vision_seconds,
    }


def run_images(directory, name, prompt, cases, processor, model, device):
    """Save each prediction immediately so a stopped run can resume."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.jsonl"
    identity = directory / f"{name}_protocol.json"
    definition = {
        "prompt": prompt, "label_field": LABEL_FIELD, "max_findings_tokens": MAX_FINDINGS_TOKENS,
        "weights": baseline.MODEL_REVISION, "split_sha256": baseline.file_sha256(SPLIT_FILE),
        "scorer_sha256": baseline.file_sha256(Path(__file__)),
        "device": str(device), "torch": str(torch.__version__),
        "paths": [row["relative_path"] for row in cases],
    }
    if identity.exists():
        if json.loads(identity.read_text()) != definition:
            raise ValueError(f"Clear or archive {name} before changing its saved protocol.")
    elif path.exists():
        raise ValueError("Saved predictions are missing their protocol.")
    else:
        identity.write_text(json.dumps(definition, indent=2) + "\n")
    rows = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    if [row["relative_path"] for row in rows] != definition["paths"][:len(rows)]:
        raise ValueError(f"Saved {name} predictions are out of order.")
    with path.open("a", encoding="utf-8") as handle:
        for case in cases[len(rows):]:
            image_path = (baseline.ROOT / case["path"]).resolve()
            if baseline.file_sha256(image_path) != case["sha256"]:
                raise ValueError(f"Image changed: {image_path}")
            start = perf_counter()
            with Image.open(image_path) as image:
                result = predict(processor, model, image.convert("RGB"), prompt)
            row = {
                "split": case["split"], "relative_path": case["relative_path"],
                "actual_label": case["label"], **result, "inference_seconds": perf_counter() - start,
            }
            handle.write(json.dumps(row, allow_nan=False) + "\n")
            handle.flush()
            rows.append(row)
            print(f"{name}: {len(rows)}/{len(cases)} ({row['inference_seconds']:.1f}s)", flush=True)
    return rows


def metric_inputs(rows):
    truth = np.array([baseline.CLASSES.index(row["actual_label"]) for row in rows])
    predicted = np.array([baseline.CLASSES.index(row["predicted_label"]) for row in rows])
    scores = np.array([[row["score_normal"], row["score_covid19"]] for row in rows])
    # This is log loss for the restricted two-choice scores, not uncertainty.
    loss = float(-np.log(np.clip(scores[np.arange(len(rows)), truth], 1e-15, 1)).mean())
    return {"truth": truth, "predicted": predicted, "probabilities": scores, "loss": loss}


def save_test_report(directory, chosen, validation, training, testing):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = {"Training": training, "Validation": validation, "Testing": testing}
    summary = {split: baseline.summarize_scores(metric_inputs(part)) for split, part in rows.items()}
    for split, part in rows.items():
        elapsed = sum(row["inference_seconds"] for row in part)
        summary[split].update(
            inference_seconds=elapsed, average_inference_seconds_per_image=elapsed / len(part),
            missing_uncertainty=sum(not row["uncertainty"] for row in part),
            missing_explanation=sum(not row["explanation"] for row in part),
        )
    baseline.write_csv(directory / "predictions.csv", [row for part in rows.values() for row in part])
    result = {
        "prompt_name": chosen, "prompt": PROMPTS[chosen], "revision": baseline.MODEL_REVISION,
        "training_time_seconds": 0,
        "validation_time_seconds": sum(
            row["inference_seconds"]
            for name in PROMPTS
            for row in map(json.loads, (directory / f"validation_{name}.jsonl").read_text().splitlines())
        ),
        "testing_time_seconds": summary["Testing"]["inference_seconds"],
        "feature_extraction_seconds": sum(
            row["feature_extraction_seconds"] for part in rows.values() for row in part
        ),
        "timing_note": "Feature extraction measures the vision encoder for the selected prompt. "
                       "Validation time includes both candidate prompts.",
        "uncertainty_note": "Self-reported uncertainty is a text label, not a calibrated probability.",
        "score_note": "Softmax over the two label token scores. These are uncalibrated ranking scores.",
        "image_only_limit": "X-rays cannot confirm COVID-19 infection.",
        "metrics": summary,
    }
    (directory / "evaluation_metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    scored = metric_inputs(testing)
    report = classification_report(scored["truth"], scored["predicted"], target_names=baseline.CLASSES,
                                   labels=[0, 1], zero_division=0)
    (directory / "classification_report.txt").write_text(report)
    figure, axis = plt.subplots()
    ConfusionMatrixDisplay.from_predictions(scored["truth"], scored["predicted"], labels=[0, 1],
                                           display_labels=baseline.CLASSES, ax=axis)
    figure.savefig(directory / "confusion_matrix.png", dpi=160, bbox_inches="tight")
    plt.close(figure)
    figure, axis = plt.subplots()
    for i, label in enumerate(baseline.CLASSES):
        x, y, _ = roc_curve(scored["truth"] == i, scored["probabilities"][:, i])
        axis.plot(x, y, label=label)
    axis.plot([0, 1], [0, 1], "--", color="gray")
    axis.set(xlabel="False positive rate", ylabel="True positive rate", title="Test ROC")
    axis.legend()
    figure.savefig(directory / "roc_curve.png", dpi=160, bbox_inches="tight")
    plt.close(figure)


def main():
    if baseline.CLASSES != ("Normal", "COVID-19"):
        raise SystemExit("The old COVID-19 prompt experiment is archived. Run training.train_medgemma for the active classifier.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("validate", "test", "all"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    directory = args.output
    directory.mkdir(parents=True, exist_ok=True)
    splits = load_split_file()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 6))
    frozen = directory / "selected_prompt.json"
    with (directory / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.stage == "test" and not frozen.is_file():
            parser.error("Run validation before testing.")
        print(f"Loading official MedGemma on {device}.", flush=True)
        processor, model = load_model(device)
        if args.stage in ("validate", "all") and not frozen.exists():
            comparisons = {}
            for name, prompt in PROMPTS.items():
                rows = run_images(directory, f"validation_{name}", prompt, splits["Validation"],
                                  processor, model, device)
                baseline.write_csv(directory / f"validation_{name}.csv", rows)
                comparisons[name] = baseline.summarize_scores(metric_inputs(rows))
            chosen = max(comparisons, key=lambda name: (
                comparisons[name]["macro_average"]["f1_score"], -comparisons[name]["loss"],
            ))
            record = {
                "name": chosen, "prompt": PROMPTS[chosen],
                "rule": "Highest validation macro F1; lower validation loss breaks ties.",
                "validation_metrics": comparisons, "split_sha256": baseline.file_sha256(SPLIT_FILE),
                "scorer_sha256": baseline.file_sha256(Path(__file__)),
                "validation_sha256": baseline.file_sha256(directory / f"validation_{chosen}.jsonl"),
            }
            temporary = frozen.with_suffix(".tmp")
            temporary.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
            temporary.replace(frozen)
            print(f"Frozen prompt: {chosen}", flush=True)
        if args.stage in ("test", "all"):
            selection = json.loads(frozen.read_text())
            chosen = selection["name"]
            validation_file = directory / f"validation_{chosen}.jsonl"
            if (selection["prompt"] != PROMPTS[chosen]
                    or selection["split_sha256"] != baseline.file_sha256(SPLIT_FILE)
                    or selection["scorer_sha256"] != baseline.file_sha256(Path(__file__))
                    or selection["validation_sha256"] != baseline.file_sha256(validation_file)):
                raise ValueError("Frozen prompt, split, scorer, or validation results changed.")
            validation = run_images(directory, f"validation_{chosen}", selection["prompt"],
                                    splits["Validation"], processor, model, device)
            training = run_images(directory, "training", selection["prompt"], splits["Training"],
                                  processor, model, device)
            testing = run_images(directory, "testing", selection["prompt"], splits["Testing"],
                                 processor, model, device)
            save_test_report(directory, chosen, validation, training, testing)


if __name__ == "__main__":
    main()
