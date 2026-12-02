"""Report MedSigLIP development AUC from the frozen NIH scores."""

import json

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

from training.score_frozen_nih import OUT, SEED, atomic_json, digest, read_scores, verify_protocol

RESAMPLES = 2000
METHOD = "MedSigLIP"


def bootstrap_auc(labels, scores, resamples=RESAMPLES, seed=SEED):
    labels, scores = np.asarray(labels), np.asarray(scores)
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite scores")
    groups = [np.flatnonzero(labels == value) for value in (0, 1)]
    if not all(len(group) for group in groups):
        raise ValueError("Both classes required")
    rng = np.random.default_rng(seed)
    aucs = np.empty(resamples)
    for i in range(resamples):
        indices = np.concatenate([rng.choice(group, len(group), replace=True) for group in groups])
        aucs[i] = roc_auc_score(labels[indices], scores[indices])
    return aucs


def main():
    verify_protocol()
    path = OUT / "dev_scores.csv"
    report_path = OUT / "step2_dev_auc.json"
    if report_path.exists():
        existing = json.loads(report_path.read_text())
        assert existing["dev_scores_sha256"] == digest(path)
        print(json.dumps(existing, indent=2))
        return

    rows, labels, scores = read_scores("dev")
    point = float(roc_auc_score(labels, scores))
    boot = bootstrap_auc(labels, scores)
    lower, upper = np.quantile(boot, [0.025, 0.975]).tolist()
    result = {
        "stage": "Step 2 checkpoint", "split": "dev", "n": len(rows),
        "class_counts": {"Normal": 100, "Pneumonia": 100}, "positive_class": "Pneumonia",
        "seed": SEED, "bootstrap_resamples": RESAMPLES,
        "bootstrap": "Class-stratified percentile 95% CI",
        "methods": {METHOD: {"auc": point, "ci95": [lower, upper], "ci_includes_0_5": lower <= 0.5 <= upper}},
        "dev_scores_sha256": digest(path),
        "thresholds_selected": False, "validation_performance_evaluated": False, "final_test_inference": False,
    }
    np.savez_compressed(OUT / "dev_auc_bootstrap.npz", aucs=boot[:, None], methods=[METHOD], seed=SEED)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fpr, tpr, _ = roc_curve(labels, scores)
    figures = OUT / "figures"
    figures.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(fpr, tpr, label=f"{METHOD}: AUC {point:.3f} [{lower:.3f}, {upper:.3f}]")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Chance")
    ax.set(xlabel="False-positive rate (1 - specificity)", ylabel="Sensitivity",
           title="Frozen NIH development ROC (100 Normal / 100 Pneumonia)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(figures / "dev_roc_medsiglip.png", dpi=160)
    plt.close(fig)
    atomic_json(report_path, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
