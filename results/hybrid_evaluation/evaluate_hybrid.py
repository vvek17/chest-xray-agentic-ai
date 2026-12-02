"""Evaluate two fixed classifiers and four controller configurations, offline."""

import argparse
from collections import Counter, defaultdict
import csv
import fcntl
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image
from scipy.special import expit
from sklearn.metrics import brier_score_loss
import torch
from torch import nn

from backend.predict import MEDSIGLIP_NAME, load_classifier
from controller import (
    LABELS, agreement_metrics, calibrate, changes, decisions, fit_policy, metrics_for, ratio,
)
from training import train_medgemma as medgemma

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
DATA = ROOT.parent / "Chest_X-ray_Multisource_v2"
SIGLIP_EXPERIMENT = ROOT / "results/multisource_corrected"
GEMMA_EXPERIMENT = ROOT / "results/medgemma_multisource_15_35_60"
CHECKPOINTS = (SIGLIP_EXPERIMENT / "multisource_probe.pth", GEMMA_EXPERIMENT / "linear_probe.pt")
SEED = 42
QUOTAS = {"Guangzhou": 12, "NIH": 20}  # Per class, in each controller phase.


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def save_json(name, value):
    target = OUT / name
    temporary = target.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(target)


def select_cohorts():
    """Use the shared holdout pool and exclude every group in the prior MedGemma run."""
    prior = read_csv(GEMMA_EXPERIMENT / "dataset_splits.csv")
    excluded_groups = {(r["source"], r["patient_group"]) for r in prior}
    excluded_hashes = {r[k] for r in prior for k in ("sha256", "source_image_sha256")}
    pools = defaultdict(lambda: defaultdict(list))
    development_groups = set()
    for row in read_csv(SIGLIP_EXPERIMENT / "dataset_manifest.csv"):
        group = row["source"], row["patient_group"]
        if row["split"] in ("train", "val"):
            development_groups.add(group)
        if (row["role"] == "main" and row["split"] == "test" and group not in excluded_groups
                and row["patient_group"] and not {row["old_sha256"], row["new_sha256"]} & excluded_hashes):
            pools[(row["source"], row["label"])][group].append(row)

    root = DATA.resolve(strict=True)
    rng = random.Random(SEED)
    selected = {"validation": [], "test": []}
    for source, count in QUOTAS.items():
        for label_id, label in enumerate(LABELS[:2]):
            pool = pools[source, label]
            available = sorted(set(pool) - development_groups)
            if len(available) < 2 * count:
                raise ValueError(f"{source}/{label} needs {2 * count} held-out groups, found {len(available)}.")
            groups = rng.sample(available, 2 * count)
            for phase, part in zip(selected, (groups[:count], groups[count:]), strict=True):
                for group in part:
                    row = rng.choice(sorted(pool[group], key=lambda item: item["new_path"]))
                    path = Path(row["new_path"]).resolve(strict=True)
                    if path.parent != root / "test" / label or medgemma.file_sha256(path) != row["new_sha256"]:
                        raise ValueError(f"Image fails path or hash verification: {path}")
                    selected[phase].append({
                        "phase": phase, "split": phase, "original_split": "test", "source": source,
                        "patient_group": group[1], "group_id": "|".join(group), "label": label, "label_id": label_id,
                        "path": str(path), "relative_path": path.relative_to(root).as_posix(),
                        "sha256": row["new_sha256"], "source_sha256": row["old_sha256"],
                    })

    all_rows = [row for phase in selected.values() for row in phase]
    for field in ("group_id", "path", "sha256", "source_sha256"):
        if len({row[field] for row in all_rows}) != len(all_rows):
            raise ValueError(f"Selected images repeat {field}.")
    return selected


def record_manifest(cohorts):
    path = OUT / "dataset_splits.csv"
    rows = [row for phase in cohorts.values() for row in phase]
    if path.exists():
        expected = [{key: str(value) for key, value in row.items()} for row in rows]
        if read_csv(path) != expected:
            raise ValueError("This output belongs to a different data selection.")
    else:
        medgemma.write_csv(path, rows)


def load_models():
    """Load only the approved heads and their frozen vision encoders."""
    siglip = load_classifier(CHECKPOINTS[0])
    if tuple(siglip["classes"]) != LABELS[:2] or siglip["activation"] != "softmax":
        raise ValueError("Unexpected MedSigLIP class order or activation.")
    siglip["model"].requires_grad_(False)
    siglip["probe"].requires_grad_(False)
    saved = torch.load(CHECKPOINTS[1], map_location="cpu", weights_only=True)
    if (saved["model"] != medgemma.MODEL_ID or saved["revision"] != medgemma.MODEL_REVISION
            or tuple(saved["class_order"]) != LABELS[:2] or saved["in_features"] != 1152):
        raise ValueError("The MedGemma checkpoint metadata does not match its encoder or classes.")
    probe = nn.Linear(1152, 2)
    probe.load_state_dict(saved["state_dict"])
    backbone = medgemma.load_medgemma(siglip["model"].device)
    return siglip, probe.eval().requires_grad_(False), backbone


@torch.inference_mode()
def siglip_logits(info, rows):
    """Use the corrected probe's training preprocessing and saved feature scales."""
    model = info["model"]
    logits = []
    for at in range(0, len(rows), 16):
        images = []
        for row in rows[at:at + 16]:
            with Image.open(row["path"]) as image:
                images.append(image.convert("RGB"))
        pixels = info["processor"](images=images, return_tensors="pt").to(model.device, info["number_type"])
        raw = model.get_image_features(**pixels).pooler_output.float().cpu()
        features = nn.functional.normalize(raw, dim=1)
        logits.append(info["probe"]((features - info["mean"]) / info["std"]).numpy())
    return np.concatenate(logits)


def image_contrast(row):
    """Measure the 99th minus 1st pixel percentile for a blank-image guard."""
    with Image.open(row["path"]) as image:
        values = np.asarray(image.convert("L"))
    low, high = np.percentile(values, [1, 99])
    return (high - low) / 255


def score_independent(phase, rows, siglip, probe, backbone):
    """Generate the raw standalone scores before the controller sees them."""
    s = siglip_logits(siglip, rows)
    g = medgemma.extract_features(backbone, rows, probe, OUT / f"medgemma_{phase}_embeddings.pt")["logits"].numpy()
    if s.shape != g.shape or s.shape != (len(rows), 2) or not np.isfinite([s, g]).all():
        raise ValueError("Independent scores are incomplete or non-finite.")
    margins = np.column_stack((s[:, 1] - s[:, 0], g[:, 1] - g[:, 0])).astype(float)
    contrast = np.array([image_contrast(row) for row in rows])
    truth = np.array([r["label_id"] for r in rows])
    sources = np.array([r["source"] for r in rows])
    records = [{
        **row, "medsiglip_logit_normal": float(s[i, 0]), "medsiglip_logit_pneumonia": float(s[i, 1]),
        "medgemma_logit_normal": float(g[i, 0]), "medgemma_logit_pneumonia": float(g[i, 1]),
        "medsiglip_pneumonia_score": float(expit(margins[i, 0])),
        "medgemma_pneumonia_score": float(expit(margins[i, 1])),
        "medsiglip_label": LABELS[int(margins[i, 0] > 0)],
        "medgemma_label": LABELS[int(margins[i, 1] > 0)],
        "image_contrast": float(contrast[i]),
    } for i, row in enumerate(rows)]
    medgemma.write_csv(OUT / f"independent_{phase}_scores.csv", records)
    raw_metrics = {
        name: metrics_for(truth, (margins[:, j] > 0).astype(int), expit(margins[:, j]))
        for j, name in enumerate(("MedSigLIP", "MedGemma"))
    }
    save_json(f"independent_{phase}_metrics.json", raw_metrics)
    print(phase, "standalone", {name: m["accuracy_answered"] for name, m in raw_metrics.items()}, flush=True)
    return {"margins": margins, "truth": truth, "sources": sources, "contrast": contrast, "records": records}


def summarize(phase, data, probabilities, policy, fold_ids=None):
    """Compute fixed-cohort metrics and corrections against both standalone heads."""
    truth, sources = data["truth"], data["sources"]
    predictions, scores, audit = decisions(data["margins"], probabilities, data["contrast"], policy)
    s, g = predictions["medsiglip_only"], predictions["medgemma_only"]
    agree = audit["agreed"]
    summaries, details = [], []
    for name, labels in predictions.items():
        for source in ("Overall", *QUOTAS):
            subset = np.ones(len(truth), dtype=bool) if source == "Overall" else sources == source
            fields = metrics_for(truth[subset], labels[subset], scores[name][subset])
            for base_name, base_labels in (("medsiglip", s), ("medgemma", g)):
                fields.update({
                    f"{base_name}_{key}": value
                    for key, value in changes(truth[subset], labels[subset], base_labels[subset]).items()
                })
            answered = labels != 2
            for kind, cases in (("agreement", agree), ("disagreement", ~agree)):
                part = subset & cases
                covered = part & answered
                fields[f"{kind}_coverage"] = ratio(int(covered.sum()), int(part.sum()))
                fields[f"{kind}_accuracy_answered"] = ratio(int((covered & (labels == truth)).sum()), int(covered.sum()))
            summaries.append({"phase": phase, "configuration": name, "source": source, **fields})

        for i, record in enumerate(data["records"]):
            full = name == "full_controller"
            details.append({
                **record, "configuration": name, "prediction": LABELS[labels[i]],
                "correct": bool(labels[i] == truth[i]), "abstained": bool(labels[i] == 2),
                "score_pneumonia": float(scores[name][i]), "model_agreement": bool(agree[i]),
                "medsiglip_calibrated_score": float(probabilities[i, 0]),
                "medgemma_calibrated_score": float(probabilities[i, 1]),
                "validation_fold": int(fold_ids[i]) if fold_ids is not None else "",
                "decision_reason": audit["full_reason"][i] if full else "",
                "weighted_support": float(audit["confidence"][i]) if full else "",
                "support_threshold": float(audit["threshold"][i]) if full else "",
                "contrast_threshold": policy["minimum_contrast"] if full else "",
            })

    agreement = {
        group: agreement_metrics(truth[subset], s[subset], g[subset])
        for group, subset in [("Overall", np.ones(len(truth), dtype=bool)), *((source, sources == source) for source in QUOTAS)]
    }
    agreement["full_controller_decisions"] = dict(Counter(audit["full_reason"]))
    calibration = [
        {
            "model": name, "brier_native": float(brier_score_loss(truth, expit(data["margins"][:, j]))),
            "brier_calibrated": float(brier_score_loss(truth, probabilities[:, j])),
        }
        for j, name in enumerate(("MedSigLIP", "MedGemma"))
    ]
    return summaries, details, {"agreement": agreement, "calibration": calibration}


def run(cohorts):
    if (OUT / "evaluation_metrics.json").exists():
        raise FileExistsError("This experiment already finished. Existing results are preserved.")
    before = [medgemma.file_sha256(path) for path in CHECKPOINTS]
    models = load_models()
    validation = score_independent("validation", cohorts["validation"], *models)
    policy, oof, folds = fit_policy(**{key: validation[key] for key in ("margins", "truth", "sources", "contrast")}, seed=SEED)
    # Freeze the controller before reading any test scores or fitting to them.
    save_json("controller_validation_policy.json", {"model_order": ["MedSigLIP", "MedGemma"], "seed": SEED, **policy})
    val_rows, val_details, val_info = summarize("validation", validation, oof, policy, folds)

    test = score_independent("test", cohorts["test"], *models)
    calibrated = np.column_stack([
        calibrate(test["margins"][:, j], params) for j, params in enumerate(policy["calibration"])
    ])
    test_rows, test_details, test_info = summarize("test", test, calibrated, policy)
    if before != [medgemma.file_sha256(path) for path in CHECKPOINTS]:
        raise RuntimeError("A checkpoint changed on disk during evaluation.")
    medgemma.write_csv(OUT / "results.csv", val_rows + test_rows)
    medgemma.write_csv(OUT / "individual_predictions.csv", val_details + test_details)
    save_json("evaluation_metrics.json", {
        "seed": SEED, "quotas_per_class_per_phase": QUOTAS, "device": str(models[2][3]),
        "models": [
            {"id": MEDSIGLIP_NAME, "checkpoint": str(CHECKPOINTS[0].relative_to(ROOT)), "sha256": before[0]},
            {"id": medgemma.MODEL_ID, "revision": medgemma.MODEL_REVISION,
             "checkpoint": str(CHECKPOINTS[1].relative_to(ROOT)), "sha256": before[1]},
        ],
        "cohort": "Corrected main test pool, excludes every recorded group and image used in the small MedGemma experiment.",
        "validation": val_info, "test": test_info, "configurations": val_rows + test_rows,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Run the local fixed-checkpoint experiment.")
    args = parser.parse_args()
    cohorts = select_cohorts()
    for phase, rows in cohorts.items():
        print(phase, len(rows), dict(Counter((row["source"], row["label"]) for row in rows)), flush=True)
    if args.run:
        with (OUT / ".run.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            record_manifest(cohorts)
            run(cohorts)


if __name__ == "__main__":
    main()
