"""One manual Normal vs Pneumonia experiment using frozen MedGemma vision features."""

import argparse
from collections import Counter
import csv
import fcntl
import hashlib
import json
from pathlib import Path
import random
from time import perf_counter

import numpy as np
from PIL import Image
from sklearn import metrics
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = "google/medgemma-1.5-4b-it"
MODEL_REVISION = "91850547d9f0b2fdd21aa7c5f4f3d1a8a52c243b"
EMBEDDING_VERSION = 1
CLASSES = ("Normal", "Pneumonia")
FOLDERS = CLASSES
COUNTS = {"Training": 20, "Validation": 40, "Testing": 70}
SEED = 42
EPOCHS = 20
LEARNING_RATE = 0.001


def file_sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def write_csv(destination, rows):
    with destination.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_dataset(dataset, manifest):
    """Read audited group IDs and resolve original paths on the current machine."""
    dataset = Path(dataset).resolve()
    manifest = Path(manifest)
    with manifest.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        required = {"image_id", "group_id", "true_label", "original_split", "sha256", "filename_group_id"}
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError("Use the project's data/new_distribution/manifests/all_images.csv.")
        rows = []
        for row in reader:
            relative = Path(row["image_id"])
            if (relative.is_absolute() or ".." in relative.parts or len(relative.parts) < 3
                    or relative.parts[:2] != (row["original_split"], row["true_label"])
                    or not row["group_id"] or len(row["sha256"]) != 64):
                raise ValueError(f"Invalid audited entry: {row['image_id']}")
            rows.append({
                "split": row["original_split"], "folder": row["true_label"], "filename": relative.name,
                "relative_path": relative.as_posix(), "path": str(dataset / relative),
                "sha256": row["sha256"], "group_id": row["group_id"],
                "patient_id": row["filename_group_id"],
            })

    for split in COUNTS:
        for folder in FOLDERS:
            if not (dataset / split / folder).is_dir():
                raise FileNotFoundError(dataset / split / folder)
    # Check the manifest's guarantees even when it has been copied between machines.
    if len({row["sha256"] for row in rows}) != len(rows):
        raise ValueError("Audit manifest contains repeated file hashes.")
    patients = {}
    for row in rows:
        patient = row["patient_id"]
        if patient and patients.setdefault(patient, row["group_id"]) != row["group_id"]:
            raise ValueError(f"Patient ID belongs to multiple audit groups: {patient}")
    return rows


def select_splits(rows):
    """Sample one image per audit group from each original split and class."""
    rng = random.Random(SEED)
    pools = {(split, folder): {} for split in COUNTS for folder in FOLDERS}
    locations = {}
    for row in sorted(rows, key=lambda entry: entry["relative_path"]):
        key = (row["split"], row["folder"])
        group = row["group_id"]
        locations.setdefault(group, set()).add(key)
        if key in pools:
            pools[key].setdefault(group, []).append(row)

    selected = {split: [] for split in COUNTS}
    for (split, folder), groups in pools.items():
        # Exclude groups that span original splits or class folders.
        eligible = sorted(group for group in groups if locations[group] == {(split, folder)})
        quota = COUNTS[split]
        if len(eligible) < quota:
            raise ValueError(f"{split}/{folder} needs {quota} exclusive groups, found {len(eligible)}.")
        label_id = FOLDERS.index(folder)
        for group in rng.sample(eligible, quota):
            row = rng.choice(groups[group])
            selected[split].append({**row, "label": CLASSES[label_id], "label_id": label_id})

    chosen = [row for part in selected.values() for row in part]
    for field in ("group_id", "sha256", "patient_id"):
        ids = [row[field] for row in chosen if row[field]]
        if len(ids) != len(set(ids)):
            raise ValueError(f"Selected images share a {field}.")

    # Verify selected files against the original audit without opening them for inference.
    for row in chosen:
        path = Path(row["path"])
        if file_sha256(path) != row["sha256"]:
            raise ValueError(f"Selected image differs from the audited original: {path}")
    return selected


def prepare_output(output, splits):
    """Record fixed split membership and allow interrupted runs to resume."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    path = output / "dataset_splits.csv"
    rows = [row for part in splits.values() for row in part]
    if path.exists():
        with path.open(newline="", encoding="utf-8") as file:
            saved = list(csv.DictReader(file))
        if saved != [{key: str(value) for key, value in row.items()} for row in rows]:
            raise ValueError("This output folder belongs to a different image selection.")
    else:
        temporary = path.with_suffix(".tmp")
        write_csv(temporary, rows)
        temporary.replace(path)
    return output


def load_medgemma(device):
    """Fetch the official vision weights and keep the language model out of RAM."""
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open
    from transformers import Gemma3Config, Gemma3ImageProcessor, SiglipVisionModel

    def download(filename):
        return hf_hub_download(MODEL_ID, filename, revision=MODEL_REVISION)

    device = torch.device(device)
    config = Gemma3Config.from_json_file(download("config.json"))
    config.vision_config._attn_implementation = "sdpa"
    processor = Gemma3ImageProcessor.from_json_file(download("preprocessor_config.json"))
    index = json.loads(Path(download("model.safetensors.index.json")).read_text())["weight_map"]
    # Initialize on meta to avoid allocating a second copy of the vision weights.
    with torch.device("meta"):
        encoder = SiglipVisionModel(config.vision_config)
    vision = getattr(encoder, "vision_model", encoder)
    # Transformers 5 flattens the SigLIP wrapper used by the original checkpoint.
    prefix = "vision_tower." if vision is not encoder else "vision_tower.vision_model."
    expected = encoder.state_dict()
    if {prefix + name for name in expected} != {name for name in index if name.startswith("vision_tower.")}:
        raise RuntimeError("MedGemma vision weights do not match the pinned vision configuration.")
    weights = {}
    for shard in sorted({index[prefix + name] for name in expected}):
        with safe_open(download(shard), framework="pt", device="cpu") as source:
            for name in expected:
                if index[prefix + name] == shard:
                    weights[name] = source.get_tensor(prefix + name).to(dtype=torch.float32)
    encoder.load_state_dict(weights, strict=True, assign=True)
    # SigLIP uses a nonpersistent position buffer, so it is absent from the weights.
    embeddings = vision.embeddings
    embeddings.position_ids = torch.arange(embeddings.num_patches).unsqueeze(0)
    encoder = encoder.to(device).eval().requires_grad_(False)
    return encoder, processor, MODEL_REVISION, device


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def save_tensor_file(path, value):
    temporary = path.with_suffix(".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def cache_identity(rows, device):
    import transformers

    return {
        "model": MODEL_ID, "revision": MODEL_REVISION, "embedding_version": EMBEDDING_VERSION,
        "device": str(device), "torch": str(torch.__version__), "transformers": transformers.__version__,
        "images": [[row["relative_path"], row["sha256"], row["label_id"]] for row in rows],
    }


@torch.no_grad()
def extract_features(backbone, rows, probe=None, cache_path=None):
    """Encode one image at a time and reuse completed, matching split caches."""
    encoder, processor, _, device = backbone
    identity = cache_identity(rows, device) if cache_path is not None else None
    labels = torch.tensor([row["label_id"] for row in rows])
    cached = cache_path is not None and cache_path.exists()
    if cached:
        saved = torch.load(cache_path, map_location="cpu", weights_only=True)
        if saved["identity"] != identity:
            raise ValueError(f"Embedding cache does not match this run: {cache_path}")
        features = saved["features"]
        if features.ndim != 2 or len(features) != len(rows) or not torch.isfinite(features).all():
            raise ValueError(f"Invalid cached embeddings: {cache_path}")
        original_extraction_seconds = saved["extraction_seconds"]
        print(f"Reused {len(rows)} embeddings from {cache_path.name}", flush=True)
    else:
        vectors = []
        start = perf_counter()
        for number, row in enumerate(rows, 1):
            with Image.open(row["path"]) as image:
                pixels = processor(images=image.convert("RGB"), do_pan_and_scan=False,
                                   return_tensors="pt")["pixel_values"]
            hidden = encoder(pixel_values=pixels.to(device)).last_hidden_state
            # Pool the last vision patch tokens into one normalized vector per image.
            vector = nn.functional.normalize(hidden.float().mean(dim=1), dim=1).cpu()
            if not torch.isfinite(vector).all():
                raise ValueError(f"Non-finite image embedding: {row['relative_path']}")
            vectors.append(vector)
            if number % 10 == 0 or number == len(rows):
                print(f"{row['split']}: {number}/{len(rows)} embeddings", flush=True)
        synchronize(device)
        features = torch.cat(vectors)
        original_extraction_seconds = perf_counter() - start
        if cache_path is not None:
            save_tensor_file(cache_path, {
                "identity": identity, "features": features, "extraction_seconds": original_extraction_seconds,
            })

    # Time the fixed head separately so cache hits retain the original encoder cost.
    head_seconds, logits = 0.0, None
    if probe is not None:
        start = perf_counter()
        logits = torch.cat([probe(vector.unsqueeze(0)) for vector in features])
        head_seconds = perf_counter() - start
    return {
        "features": features, "labels": labels, "cache_hit": cached,
        "extraction_seconds": original_extraction_seconds,
        "inference_seconds": None if probe is None else original_extraction_seconds + head_seconds,
        "logits": logits,
    }


@torch.no_grad()
def evaluate_probe(probe, data):
    logits = data["logits"]
    if logits is None:
        logits = probe(data["features"])
    truth = data["labels"]
    return {
        "truth": truth.numpy(), "probabilities": logits.softmax(dim=1).numpy(),
        "predicted": logits.argmax(dim=1).numpy(),
        "loss": nn.functional.cross_entropy(logits, truth).item(),
        "accuracy": (logits.argmax(dim=1) == truth).float().mean().item(),
    }


def train_probe(train, validation):
    """Fit one CPU linear layer. Select lowest validation loss, with earliest ties."""
    torch.manual_seed(SEED)
    probe = nn.Linear(train["features"].shape[1], len(CLASSES))
    optimizer = torch.optim.Adam(probe.parameters(), lr=LEARNING_RATE)
    best_loss, best_epoch, best_weights = float("inf"), None, None
    history = []
    training_seconds = 0.0
    for epoch in range(1, EPOCHS + 1):
        start = perf_counter()
        optimizer.zero_grad()
        loss = nn.functional.cross_entropy(probe(train["features"]), train["labels"])
        loss.backward()
        optimizer.step()

        trained = evaluate_probe(probe, train)
        training_seconds += perf_counter() - start
        start = perf_counter()
        validated = evaluate_probe(probe, validation)
        validation_seconds = perf_counter() - start
        history.append({
            "epoch": epoch, "validation_seconds": validation_seconds,
            "training_accuracy": trained["accuracy"], "validation_accuracy": validated["accuracy"],
            "training_loss": trained["loss"], "validation_loss": validated["loss"],
        })
        if validated["loss"] < best_loss:
            best_loss, best_epoch = validated["loss"], epoch
            best_weights = {key: value.detach().clone() for key, value in probe.state_dict().items()}
        print(f"Epoch {epoch:02d}/{EPOCHS}: train loss {trained['loss']:.4f}, "
              f"validation loss {validated['loss']:.4f}")
    if best_weights is None:
        raise RuntimeError("Training did not produce a finite validation loss.")
    probe.load_state_dict(best_weights)
    return probe.eval().requires_grad_(False), history, best_epoch, training_seconds


def summarize_scores(scored):
    """One-vs-rest class metrics and support-weighted averages for this split."""
    truth, predicted = scored["truth"], scored["predicted"]
    probabilities = scored["probabilities"]
    matrix = metrics.confusion_matrix(truth, predicted, labels=[0, 1])
    report = metrics.classification_report(
        truth, predicted, labels=[0, 1], target_names=CLASSES, output_dict=True, zero_division=0
    )
    per_class = {}
    for i, name in enumerate(CLASSES):
        tp = int(matrix[i, i])
        fn = int(matrix[i, :].sum()) - tp
        fp = int(matrix[:, i].sum()) - tp
        tn = int(matrix.sum()) - tp - fn - fp
        per_class[name] = {
            "precision": report[name]["precision"], "recall_sensitivity": report[name]["recall"],
            "specificity": tn / (tn + fp), "f1_score": report[name]["f1-score"],
            "roc_auc": metrics.roc_auc_score(truth == i, probabilities[:, i]),
            "support": int(report[name]["support"]), "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        }
    averages = {}
    for name, weights in (
        ("macro_average", None),
        ("weighted_average", [row["support"] for row in per_class.values()]),
    ):
        averages[name] = {
            metric: float(np.average([row[metric] for row in per_class.values()], weights=weights))
            for metric in ("precision", "recall_sensitivity", "specificity", "f1_score", "roc_auc")
        }
    return {
        "accuracy": metrics.accuracy_score(truth, predicted), "loss": scored["loss"],
        "image_count": len(truth), "confusion_matrix": matrix.tolist(),
        "per_class": per_class, **averages, "classification_report": report,
    }


def make_figures(history, testing):
    """Prepare four figures from saved epoch history and final test predictions."""
    import matplotlib.pyplot as plt

    figures = {}
    epochs = [row["epoch"] for row in history]
    for name in ("accuracy", "loss"):
        figure, axis = plt.subplots(layout="constrained")
        for split in ("training", "validation"):
            axis.plot(epochs, [row[f"{split}_{name}"] for row in history], label=split.capitalize())
        axis.set(xlabel="Epoch", ylabel=name.capitalize(), title=f"Training and validation {name}")
        axis.legend()
        figures[f"{name}.png"] = figure

    figure, axis = plt.subplots(layout="constrained")
    metrics.ConfusionMatrixDisplay.from_predictions(
        testing["truth"], testing["predicted"], labels=[0, 1],
        display_labels=CLASSES, cmap="Blues", colorbar=False, ax=axis,
    )
    axis.set_title("Test confusion matrix")
    figures["confusion_matrix.png"] = figure

    figure, axis = plt.subplots(layout="constrained")
    for label, name in enumerate(CLASSES):
        truth = testing["truth"] == label
        probability = testing["probabilities"][:, label]
        metrics.RocCurveDisplay.from_predictions(truth, probability, name=name, ax=axis)
    axis.plot([0, 1], [0, 1], "--", color="gray", label="Chance")
    axis.set_title("Test ROC curves")
    axis.legend()
    figures["roc_curve.png"] = figure
    return figures


def save_results(output, splits, evaluations, summaries, extracted, fit, backbone, manifest, figures,
                 validation_seconds=0.0, testing_seconds=None):
    """Save metrics, report, predictions, figures, and only the trained linear weights."""
    probe, history, best_epoch, training_seconds = fit
    _, _, revision, device = backbone
    extraction_times = {split: data["extraction_seconds"] for split, data in extracted.items()}
    test = extracted["Testing"]
    counts = {split: dict(Counter(row["label"] for row in rows)) for split, rows in splits.items()}
    payload = {
        "model": MODEL_ID, "revision": revision, "device": str(device),
        "class_order": list(CLASSES), "seed": SEED, "epochs": EPOCHS, "learning_rate": LEARNING_RATE,
        "best_epoch": best_epoch, "selection": "lowest validation cross-entropy; earliest tie",
        "audit_manifest_sha256": file_sha256(Path(manifest)), "split_counts": counts,
        "grouping": "One image per audit group; groups spanning original splits or classes are excluded.",
        "patient_identity_limit": "Patient IDs unavailable for some images.",
        "training_time_seconds": training_seconds,
        "validation_time_seconds": sum(row["validation_seconds"] for row in history) + validation_seconds,
        "testing_time_seconds": testing_seconds,
        "embedding_cache_hits": {split: data["cache_hit"] for split, data in extracted.items()},
        "feature_extraction_seconds_this_run": sum(
            data["extraction_seconds"] for data in extracted.values() if not data["cache_hit"]
        ),
        "feature_extraction_seconds_by_split": extraction_times,
        "total_feature_extraction_seconds": sum(extraction_times.values()),
        "average_test_inference_seconds_per_image": test["inference_seconds"] / len(splits["Testing"]),
        "timing_scope": "Training and validation use cached features and are timed separately. "
                        "Testing time is the final stage wall clock. Average test inference adds "
                        "the original extraction time (including image I/O and preprocessing) "
                        "and linear prediction time, even if test embeddings were reused.",
        "metrics": summaries, "epoch_history": history,
    }
    predictions = []
    for split, scored in evaluations.items():
        for row, prediction, scores in zip(splits[split], scored["predicted"], scored["probabilities"]):
            predictions.append({
                "split": split, "filename": row["filename"], "path": row["path"],
                "actual_label": row["label"], "predicted_label": CLASSES[prediction],
                "confidence": float(scores[prediction]), "probability_normal": float(scores[0]),
                "probability_pneumonia": float(scores[1]),
            })
    write_csv(output / "predictions.csv", predictions)
    write_csv(output / "epoch_history.csv", history)
    for filename, figure in figures.items():
        figure.savefig(output / filename, dpi=160)
    if not (output / "linear_probe.pt").exists():
        save_probe(output, fit, revision)

    sections = []
    for split, scored in evaluations.items():
        text = metrics.classification_report(
            scored["truth"], scored["predicted"], labels=[0, 1], target_names=CLASSES, zero_division=0
        )
        sections.append(f"{split}\n{text}\nConfusion matrix (Normal, Pneumonia): "
                        f"{summaries[split]['confusion_matrix']}")
    (output / "classification_report.txt").write_text("\n\n".join(sections) + "\n", encoding="utf-8")
    report = output / "evaluation_metrics.json"
    temporary = report.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(report)


def save_probe(output, fit, revision, identity=None):
    probe, history, best_epoch, training_seconds = fit
    save_tensor_file(output / "linear_probe.pt", {
        "state_dict": probe.state_dict(), "in_features": probe.in_features, "class_order": list(CLASSES),
        "model": MODEL_ID, "revision": revision, "best_epoch": best_epoch,
        "embedding": "mean of final vision patch tokens, L2 normalized",
        "identity": identity, "history": history, "training_seconds": training_seconds,
    })


def fit_or_resume(output, extracted, device, splits):
    """Keep the validation-selected weights fixed across interrupted runs."""
    identity = {
        "train": cache_identity(splits["Training"], device),
        "validation": cache_identity(splits["Validation"], device),
        "seed": SEED, "epochs": EPOCHS, "learning_rate": LEARNING_RATE,
    }
    checkpoint = output / "linear_probe.pt"
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if saved["identity"] != identity:
            raise ValueError("Existing linear checkpoint does not match the experiment.")
        probe = nn.Linear(saved["in_features"], len(CLASSES))
        probe.load_state_dict(saved["state_dict"])
        return probe.eval().requires_grad_(False), saved["history"], saved["best_epoch"], saved["training_seconds"]
    fit = train_probe(extracted["Training"], extracted["Validation"])
    save_probe(output, fit, MODEL_REVISION, identity)
    return fit


def run_experiment(args, device):
    if (args.output / "evaluation_metrics.json").exists():
        raise FileExistsError(f"Experiment already completed: {args.output}")
    splits = select_splits(load_dataset(args.dataset, args.manifest))
    output = prepare_output(args.output, splits)
    cache_dir = output / "embeddings"
    cache_dir.mkdir(exist_ok=True)
    if all((cache_dir / f"{split.lower()}.pt").is_file() for split in COUNTS):
        backbone = (None, None, MODEL_REVISION, torch.device(device))
    else:
        backbone = load_medgemma(device)

    extracted = {
        split: extract_features(backbone, splits[split], cache_path=cache_dir / f"{split.lower()}.pt")
        for split in ("Training", "Validation")
    }
    fit = fit_or_resume(output, extracted, backbone[3], splits)
    probe = fit[0]
    evaluations = {"Training": evaluate_probe(probe, extracted["Training"])}
    start = perf_counter()
    evaluations["Validation"] = evaluate_probe(probe, extracted["Validation"])
    validation = summarize_scores(evaluations["Validation"])
    validation_seconds = perf_counter() - start

    # Test embeddings and predictions are read only after the best head is fixed.
    start = perf_counter()
    extracted["Testing"] = extract_features(backbone, splits["Testing"], probe, cache_dir / "testing.pt")
    evaluations["Testing"] = evaluate_probe(probe, extracted["Testing"])
    testing = summarize_scores(evaluations["Testing"])
    testing_seconds = perf_counter() - start

    import matplotlib
    matplotlib.use("Agg")
    figures = make_figures(fit[1], evaluations["Testing"])
    summaries = {"Training": summarize_scores(evaluations["Training"]), "Validation": validation, "Testing": testing}
    save_results(output, splits, evaluations, summaries, extracted, fit, backbone, args.manifest, figures,
                 validation_seconds, testing_seconds)
    print(f"Saved experiment results in {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Explicitly start the experiment.")
    parser.add_argument("--dataset", type=Path, default=ROOT.parent / "Chest_X-ray")
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/new_distribution/manifests/all_images.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "research/01_old_experiment/medgemma_first_head")
    parser.add_argument("--device", choices=("auto", "mps", "cpu"), default="auto")
    args = parser.parse_args()
    if not args.run:
        parser.exit(message="Use --run when you are ready to start this experiment.\n")
    if args.output.resolve().is_relative_to(args.dataset.resolve()):
        parser.error("Keep the output folder outside the original dataset.")
    available = torch.backends.mps.is_available()
    if args.device == "mps" and not available:
        parser.error("MPS is unavailable in this process. Use --device cpu.")
    device = ("mps" if available else "cpu") if args.device == "auto" else args.device
    print(f"Using {device} for MedGemma feature extraction.", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f"Another process is already using {args.output}")
        run_experiment(args, device)


if __name__ == "__main__":
    main()
