"""Freeze the MedSigLIP cutoff on NIH development scores and validate it."""

import json
import math

import numpy as np
from sklearn.metrics import roc_auc_score

from training.dev_frozen_auc import METHOD, RESAMPLES, bootstrap_auc
from training.score_frozen_nih import (
    CSV_FIELDS, OUT, SEED, atomic_json, digest, read_scores, verify_protocol, write_csv,
)


def choose_threshold(labels, scores, sensitivity=0.80):
    """Use >=; exact observed cutoffs include score ties as a group."""
    labels, scores = np.asarray(labels), np.asarray(scores)
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite scores")
    positives, negatives = int((labels == 1).sum()), int((labels == 0).sum())
    if not positives or not negatives:
        raise ValueError("Both classes required")
    options = []
    for cutoff in np.unique(scores):
        predictions = scores >= cutoff
        tp = int((predictions & (labels == 1)).sum())
        tn = int((~predictions & (labels == 0)).sum())
        if tp >= math.ceil(sensitivity * positives):
            options.append((tn, float(cutoff), tp))
    tn, cutoff, tp = max(options, key=lambda row: (row[0], row[1]))
    return {"threshold": cutoff, "dev_counts": {"TP": tp, "FN": positives - tp,
                                                "TN": tn, "FP": negatives - tn},
            "dev_sensitivity": tp / positives, "dev_specificity": tn / negatives}


def wilson(successes, total):
    if not total:
        raise ValueError("Empty denominator")
    z = 1.959963984540054
    p = successes / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return [max(0.0, center - half), min(1.0, center + half)]


def exact_mcnemar(truth, predictions, baseline):
    correct = np.asarray(predictions) == truth
    baseline_correct = np.asarray(baseline) == truth
    gains = int((correct & ~baseline_correct).sum())
    losses = int((~correct & baseline_correct).sum())
    n = gains + losses
    p = min(1.0, 2 * sum(math.comb(n, k) for k in range(min(gains, losses) + 1)) / 2 ** n) if n else 1.0
    return {"method_correct_baseline_wrong": gains, "method_wrong_baseline_correct": losses,
            "exact_two_sided_p": p}


def binary_metrics(truth, predictions):
    truth, predictions = np.asarray(truth), np.asarray(predictions)
    tp = int(((truth == 1) & (predictions == 1)).sum())
    fn = int(((truth == 1) & (predictions != 1)).sum())
    tn = int(((truth == 0) & (predictions == 0)).sum())
    fp = int(((truth == 0) & (predictions != 0)).sum())
    return {"n": len(truth), "counts": {"TP": tp, "FN": fn, "TN": tn, "FP": fp},
            "matrix_order": ["Normal", "Pneumonia"], "confusion_matrix": [[tn, fp], [fn, tp]],
            "sensitivity": tp / (tp + fn), "sensitivity_ci95": wilson(tp, tp + fn),
            "specificity": tn / (tn + fp), "specificity_ci95": wilson(tn, tn + fp),
            "accuracy": float((truth == predictions).mean()),
            "Other": int(((predictions != 0) & (predictions != 1)).sum())}


def verify_thresholds():
    verify_protocol()
    path = OUT / "thresholds.json"
    frozen = json.loads(path.read_text())
    assert frozen["dev_scores_sha256"] == digest(OUT / "dev_scores.csv")
    assert frozen["step2_sha256"] == digest(OUT / "step2_dev_auc.json")
    return frozen


def freeze_thresholds():
    path = OUT / "thresholds.json"
    if path.exists():
        return verify_thresholds()
    verify_protocol()
    step2 = json.loads((OUT / "step2_dev_auc.json").read_text())
    dev_hash = digest(OUT / "dev_scores.csv")
    assert dev_hash == step2["dev_scores_sha256"]
    _, truth, scores = read_scores("dev")
    frozen = {
        "stage": 3, "positive_class": "Pneumonia", "prediction_rule": "score >= threshold",
        "minimum_dev_sensitivity": 0.80,
        "threshold_selection": "Maximum specificity subject to sensitivity >=0.80; ties use highest threshold",
        "dev_scores_sha256": dev_hash, "step2_sha256": digest(OUT / "step2_dev_auc.json"),
        "methods": {METHOD: choose_threshold(truth, scores)},
    }
    with path.open("x") as handle:
        json.dump(frozen, handle, indent=2)
    return frozen


def verify_report(split, path):
    report = json.loads(path.read_text())
    score_hash_key = "validation_scores_sha256" if split == "validation" else "scores_sha256"
    assert report["thresholds_sha256"] == digest(OUT / "thresholds.json")
    assert report[score_hash_key] == digest(OUT / f"{split}_scores.csv")
    assert report["predictions_sha256"] == digest(OUT / f"{split}_predictions.csv")
    return report


def evaluate_scores(split, threshold):
    rows, truth, scores = read_scores(split)
    predictions = (scores >= threshold).astype(int)
    result = binary_metrics(truth, predictions)
    boot = bootstrap_auc(truth, scores)
    result.update(threshold=threshold, auc=float(roc_auc_score(truth, scores)),
                  auc_ci95=np.quantile(boot, [0.025, 0.975]).tolist())
    records = [
        dict(row, medsiglip_prediction="Pneumonia" if prediction else "Normal",
             medsiglip_correct=bool(prediction == label))
        for row, prediction, label in zip(rows, predictions, truth)
    ]
    write_csv(OUT / f"{split}_predictions.csv", records, [*CSV_FIELDS, "medsiglip_prediction", "medsiglip_correct"])
    np.savez_compressed(OUT / f"{split}_auc_bootstrap.npz", aucs=boot[:, None], methods=[METHOD], seed=SEED)
    return result


def main():
    frozen = freeze_thresholds()
    output = OUT / "step4_validation.json"
    if output.exists():
        print(json.dumps(verify_report("validation", output), indent=2))
        return
    result = evaluate_scores("validation", frozen["methods"][METHOD]["threshold"])
    report = {
        "stage": "Step 4 checkpoint", "split": "validation", "seed": SEED, "bootstrap_resamples": RESAMPLES,
        "methods": {METHOD: result}, "thresholds_sha256": digest(OUT / "thresholds.json"),
        "validation_scores_sha256": digest(OUT / "validation_scores.csv"),
        "predictions_sha256": digest(OUT / "validation_predictions.csv"),
        "nonfinite_scores": 0, "final_test_inference": False, "retuning": False,
    }
    atomic_json(output, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
