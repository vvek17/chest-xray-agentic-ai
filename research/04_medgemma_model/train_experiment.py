"""Run one frozen MedGemma experiment on the corrected multisource manifest."""

import argparse
from collections import Counter, defaultdict
import csv
import fcntl
import json
from pathlib import Path
import random
from time import perf_counter

import torch

from training import train_medgemma as base

OUT = Path(__file__).resolve().parent
DATASET = base.ROOT.parent / "Chest_X-ray_Multisource_v2"
MANIFEST = base.ROOT / "research/03_medsiglip_model/dataset_manifest.csv"
PREVIOUS = base.ROOT / "research/01_old_experiment/medgemma_first_head/evaluation_metrics.json"
QUOTAS = {
    "Training": ("train", {"Guangzhou": 7, "NIH": 8}),
    "Validation": ("val", {"Guangzhou": 18, "NIH": 17}),
    "Testing": ("test", {"Guangzhou": 30, "NIH": 30}),
}
EMBEDDING_SIZE = 1152


def select_images():
    """Pick one image per source-qualified patient group and check the actual bytes."""
    root = DATASET.resolve(strict=True)
    pools = defaultdict(lambda: defaultdict(list))
    group_locations = defaultdict(set)
    with MANIFEST.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if row["role"] != "main":
                continue
            split, label, source = (row[key] for key in ("split", "label", "source"))
            group = (source, row["patient_group"])
            group_locations[group].add((split, label))
            pools[split, label, source][group].append(row)

    rng = random.Random(base.SEED)
    splits = {}
    for split, (directory, source_counts) in QUOTAS.items():
        splits[split] = []
        for label_id, label in enumerate(base.CLASSES):
            for source, count in source_counts.items():
                pool = pools[directory, label, source]
                eligible = sorted(group for group in pool if group[1] and group_locations[group] == {(directory, label)})
                if len(eligible) < count:
                    raise ValueError(f"{directory}/{label}/{source} needs {count} groups, found {len(eligible)}")
                for group in rng.sample(eligible, count):
                    row = rng.choice(sorted(pool[group], key=lambda item: item["new_path"]))
                    path = Path(row["new_path"]).resolve(strict=True)
                    if path.parent != root / directory / label:
                        raise ValueError(f"Manifest path is outside its expected dataset split: {path}")
                    if base.file_sha256(path) != row["new_sha256"]:
                        raise ValueError(f"Image does not match the corrected manifest: {path}")
                    splits[split].append({
                        "split": split, "source_split": directory, "label": label, "label_id": label_id,
                        "source": source, "patient_group": group[1], "group_id": "|".join(group),
                        "role": row["role"], "filename": path.name, "path": str(path),
                        "relative_path": path.relative_to(root).as_posix(),
                        "sha256": row["new_sha256"], "source_image_sha256": row["old_sha256"],
                    })

    selected = [row for rows in splits.values() for row in rows]
    for key in ("group_id", "path", "sha256", "source_image_sha256"):
        values = [row[key] for row in selected]
        if not all(values) or len(set(values)) != len(selected):
            raise ValueError(f"Selected images repeat or lack {key}.")
    return splits


def prior_settings():
    """Confirm that the saved 20/40/70 run used the imported training recipe."""
    previous = json.loads(PREVIOUS.read_text(encoding="utf-8"))
    expected = {
        "model": base.MODEL_ID, "revision": base.MODEL_REVISION, "epochs": base.EPOCHS,
        "learning_rate": base.LEARNING_RATE, "seed": base.SEED, "class_order": list(base.CLASSES),
        "selection": "lowest validation cross-entropy; earliest tie",
        "split_counts": {split: dict.fromkeys(base.CLASSES, count) for split, count in base.COUNTS.items()},
    }
    for key, value in expected.items():
        if previous.get(key) != value:
            raise ValueError(f"The prior 20/40/70 run differs from the current implementation in {key}.")
    return previous


def summarize(scored):
    summary = base.summarize_scores(scored)
    correct = int((scored["truth"] == scored["predicted"]).sum())
    return {
        **summary, "balanced_accuracy": summary["macro_average"]["recall_sensitivity"],
        "correct": correct, "incorrect": summary["image_count"] - correct,
    }


def save_results(splits, data, evaluated, fit, device, previous):
    """Save overall and source-specific test measures from the single fixed head."""
    probe, history, best_epoch, training_seconds = fit
    results = {split: summarize(scored) for split, scored in evaluated.items()}
    by_source = {}
    for source in QUOTAS["Testing"][1]:
        indices = [index for index, row in enumerate(splits["Testing"]) if row["source"] == source]
        subset = {key: data["Testing"][key][indices] for key in ("features", "labels", "logits")}
        by_source[source] = summarize(base.evaluate_probe(probe, subset))

    rows = []
    for split, scored in evaluated.items():
        for image, prediction, scores in zip(splits[split], scored["predicted"], scored["probabilities"], strict=True):
            prediction = int(prediction)
            rows.append({
                **image, "actual_label": image["label"], "predicted_label": base.CLASSES[prediction],
                "correct": prediction == image["label_id"], "score_normal": float(scores[0]),
                "score_pneumonia": float(scores[1]), "predicted_score": float(scores[prediction]),
            })
    base.write_csv(OUT / "predictions.csv", rows)
    base.write_csv(OUT / "epoch_history.csv", history)
    counts = {
        split: {label: dict(Counter(row["source"] for row in images if row["label"] == label))
                for label in base.CLASSES}
        for split, images in splits.items()
    }
    payload = {
        "model": base.MODEL_ID, "revision": base.MODEL_REVISION, "device": str(device), "backbone_frozen": True,
        "embedding_dimensions": probe.in_features, "embedding": "mean of final vision tokens, then L2 normalization",
        "architecture": "nn.Linear(1152, 2) with bias", "class_order": list(base.CLASSES),
        "optimizer": "Adam, one full-batch step per epoch", "learning_rate": base.LEARNING_RATE,
        "loss_function": "cross-entropy", "epochs": base.EPOCHS, "seed": base.SEED, "best_epoch": best_epoch,
        "checkpoint_selection": previous["selection"], "counts_by_source_and_class": counts,
        "source_manifest": str(MANIFEST.relative_to(base.ROOT)),
        "source_manifest_sha256": base.file_sha256(MANIFEST),
        "selected_manifest_sha256": base.file_sha256(OUT / "dataset_splits.csv"),
        "grouping_check": "220 distinct source-qualified groups, file paths, processed hashes, and source hashes",
        "training_seconds": training_seconds,
        "feature_extraction_seconds": {split: entry["extraction_seconds"] for split, entry in data.items()},
        "metrics": results, "test_by_source": by_source,
    }
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for filename, figure in base.make_figures(history, evaluated["Testing"]).items():
        figure.savefig(OUT / filename, dpi=160)
        plt.close(figure)
    (OUT / "evaluation_metrics.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run(splits, previous, device):
    if (OUT / "evaluation_metrics.json").exists():
        raise FileExistsError("This experiment already finished. The existing results are preserved.")
    cache = OUT / "embeddings"
    cache.mkdir(exist_ok=True)
    backbone = base.load_medgemma(device)
    encoder = backbone[0]
    if any(parameter.requires_grad for parameter in encoder.parameters()):
        raise RuntimeError("The vision backbone must be frozen.")

    data = {}
    for stage in ("Training", "Validation"):
        data[stage] = base.extract_features(backbone, splits[stage], cache_path=cache / f"{stage.lower()}.pt")
        if data[stage]["features"].shape != (len(splits[stage]), EMBEDDING_SIZE):
            raise ValueError(f"Unexpected MedGemma embedding shape for {stage}.")
    fit = base.fit_or_resume(OUT, data, device, splits)

    # The validation-selected head is fixed before the test images are encoded.
    evaluated = {stage: base.evaluate_probe(fit[0], data[stage]) for stage in data}
    started = perf_counter()
    data["Testing"] = base.extract_features(backbone, splits["Testing"], fit[0], cache / "testing.pt")
    if data["Testing"]["features"].shape != (len(splits["Testing"]), EMBEDDING_SIZE):
        raise ValueError("Unexpected MedGemma embedding shape for Testing.")
    evaluated["Testing"] = base.evaluate_probe(fit[0], data["Testing"])
    print(f"Final testing took {perf_counter() - started:.1f} s.", flush=True)
    save_results(splits, data, evaluated, fit, device, previous)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Extract embeddings and run the single experiment.")
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    args = parser.parse_args()
    previous = prior_settings()
    splits = select_images()
    for stage, rows in splits.items():
        print(stage, len(rows), dict(Counter((row["label"], row["source"]) for row in rows)), flush=True)
    if not args.run:
        print("Verified the selection without running the model.")
        return
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS is unavailable to this process.")
    with (OUT / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        base.prepare_output(OUT, splits)
        run(splits, previous, torch.device(args.device))


if __name__ == "__main__":
    main()
