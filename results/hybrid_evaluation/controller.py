"""Calibrate fixed model scores and fit a transparent abstention policy."""

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, cohen_kappa_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

LABELS = ("Normal", "Pneumonia", "Uncertain")
CONFIGURATIONS = (
    "medsiglip_only", "medgemma_only", "equal_weight", "reliability_weighted",
    "agreement_only", "full_controller",
)


def fit_calibration(margins, truth):
    """Map one model's logit difference to a separate sigmoid scale."""
    center = float(margins.mean())
    scale = float(margins.std()) or 1.0
    fitted = LogisticRegression(solver="lbfgs").fit(((margins - center) / scale)[:, None], truth)
    slope = float(fitted.coef_[0, 0])
    if slope < 0:
        # With reversed validation rankings there is no positive evidence to trust.
        return {"center": center, "scale": scale, "slope": 0.0, "intercept": 0.0}
    return {"center": center, "scale": scale, "slope": slope, "intercept": float(fitted.intercept_[0])}


def calibrate(margins, params):
    return expit(params["intercept"] + params["slope"] * (margins - params["center"]) / params["scale"])


def decisions(margins, probabilities, contrast, policy):
    """Produce six side-by-side decisions and the full controller's audit trail."""
    s, g = (margins > 0).astype(int).T  # Keep standalone predictions native.
    equal = probabilities.mean(axis=1)
    weighted = probabilities @ np.array(policy["weights"])
    equal_label, weighted_label = (equal > 0.5).astype(int), (weighted > 0.5).astype(int)
    agree = s == g
    agreement = np.where(agree, s, 2)
    confidence = np.maximum(weighted, 1 - weighted)
    required = np.where(agree, policy["agreement_threshold"], policy["disagreement_threshold"])
    finite = np.isfinite(margins).all(axis=1) & np.isfinite(probabilities).all(axis=1) & np.isfinite(contrast)
    quality = contrast >= policy["minimum_contrast"]

    # Agreement can be withheld but never reversed. In a disagreement, accept the
    # weighted winner only when its validation-set threshold is met.
    contradiction = agree & (weighted_label != s)
    reasons = np.select(
        [~finite, ~quality, contradiction, confidence < required, agree],
        ["invalid_model_or_image_values", "low_image_contrast", "combined_score_conflicts_with_agreement",
         "below_agreement_or_disagreement_threshold", "accepted_agreement"],
        default="resolved_disagreement",
    )
    accepted = np.isin(reasons, ["accepted_agreement", "resolved_disagreement"])
    full = np.where(accepted, weighted_label, 2)
    predictions = dict(zip(CONFIGURATIONS, (s, g, equal_label, weighted_label, agreement, full), strict=True))
    # Scores for ROC-AUC are retained on every image, including abstentions.
    scores = dict(zip(CONFIGURATIONS, (expit(margins[:, 0]), expit(margins[:, 1]), equal, weighted, equal, weighted), strict=True))
    return predictions, scores, {"agreed": agree, "full_reason": reasons, "confidence": confidence, "threshold": required}


def fit_policy(margins, truth, sources, contrast, seed):
    """Learn reliability and thresholds from out-of-fold validation predictions."""
    oof = np.empty_like(margins)
    strata = [f"{source}|{label}" for source, label in zip(sources, truth, strict=True)]
    folds = StratifiedKFold(n_splits=4, shuffle=True, random_state=seed)
    fold_ids = np.empty(len(truth), dtype=int)
    for fold, (train, valid) in enumerate(folds.split(margins, strata), start=1):
        fold_ids[valid] = fold
        for index in range(margins.shape[1]):
            params = fit_calibration(margins[train, index], truth[train])
            oof[valid, index] = calibrate(margins[valid, index], params)

    errors = [float(brier_score_loss(truth, oof[:, index])) for index in range(margins.shape[1])]
    reliability = 1 / np.maximum(errors, 1e-6)
    weights = (reliability / reliability.sum()).tolist()
    # Reject values far below the contrast observed on the controller validation X-rays.
    minimum_contrast = max(0.02, float(contrast.min()) / 2)
    policy = {
        "weights": weights, "validation_oof_brier": errors,
        "minimum_contrast": minimum_contrast, "validation_coverage_target": 0.8,
        "selection": "Minimize error rate among answered validation cases with at least 80% coverage. "
                     "Break ties by more answers and then lower thresholds. If none meet 80%, maximize coverage first.",
        "calibration": [fit_calibration(margins[:, index], truth) for index in range(margins.shape[1])],
    }
    candidates = []
    for agreement in (0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80):
        for disagreement in (0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90):
            if agreement > disagreement:
                continue
            candidate = {"agreement_threshold": agreement, "disagreement_threshold": disagreement}
            calls = decisions(margins, oof, contrast, {**policy, **candidate})[0]["full_controller"]
            answered = calls != 2
            errors_answered = int((answered & (calls != truth)).sum())
            coverage = float(answered.mean())
            error_rate = errors_answered / int(answered.sum()) if answered.any() else 1.0
            objective = ((0, error_rate, -coverage) if coverage >= 0.8 else (1, -coverage, error_rate))
            candidates.append(((*objective, agreement, disagreement), {
                **candidate, "validation_coverage": coverage, "validation_answered_errors": errors_answered,
            }))
    policy.update(min(candidates, key=lambda item: item[0])[1])
    return policy, oof, fold_ids


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def metrics_for(truth, predicted, score):
    """Keep accuracy on answered cases separate from performance on all cases."""
    normal, positive, accepted = truth == 0, truth == 1, predicted != 2
    tn = int((normal & (predicted == 0)).sum())
    fp = int((normal & (predicted == 1)).sum())
    fn = int((positive & (predicted == 0)).sum())
    tp = int((positive & (predicted == 1)).sum())
    skipped_normal = int((normal & ~accepted).sum())
    skipped_positive = int((positive & ~accepted).sum())
    sensitivity, specificity = ratio(tp, tp + fn), ratio(tn, tn + fp)
    return {
        "n": len(truth), "covered": int(accepted.sum()), "abstained": int((~accepted).sum()),
        "coverage": float(accepted.mean()), "abstention_rate": float((~accepted).mean()),
        "correct": tp + tn, "incorrect": fp + fn, "accuracy_answered": ratio(tp + tn, int(accepted.sum())),
        "correct_fraction_all": (tp + tn) / len(truth),
        "balanced_accuracy_answered": (sensitivity + specificity) / 2 if None not in (sensitivity, specificity) else None,
        "precision_pneumonia": ratio(tp, tp + fp), "sensitivity_answered": sensitivity, "specificity_answered": specificity,
        "pneumonia_detected_fraction_all": ratio(tp, int(positive.sum())), "normal_retained_fraction_all": ratio(tn, int(normal.sum())),
        "f1_answered": ratio(2 * tp, 2 * tp + fp + fn),
        "roc_auc_all_scores": float(roc_auc_score(truth, score)) if len(set(truth)) == 2 else None,
        "roc_auc_answered": float(roc_auc_score(truth[accepted], score[accepted])) if len(set(truth[accepted])) == 2 else None,
        "tn": tn, "fp": fp, "fn": fn, "tp": tp, "abstained_normal": skipped_normal, "abstained_pneumonia": skipped_positive,
    }


def changes(truth, predicted, baseline):
    good, was_good, answered = predicted == truth, baseline == truth, predicted != 2
    return {
        "errors_corrected": int((good & ~was_good).sum()),
        "new_errors": int((was_good & ~good & answered).sum()),
        "baseline_errors_deferred": int((~was_good & ~answered).sum()),
        "baseline_correct_deferred": int((was_good & ~answered).sum()),
    }


def agreement_metrics(truth, s, g):
    agrees = s == g
    count = int(agrees.sum())
    return {
        "agree_count": count, "disagree_count": len(truth) - count, "agreement_rate": float(agrees.mean()),
        "both_correct": int(((s == truth) & (g == truth)).sum()),
        "both_wrong": int(((s != truth) & (g != truth)).sum()),
        "accuracy_when_agree": ratio(int(((s == truth) & agrees).sum()), count),
        "medsiglip_accuracy_when_disagree": ratio(int(((s == truth) & ~agrees).sum()), len(truth) - count),
        "medgemma_accuracy_when_disagree": ratio(int(((g == truth) & ~agrees).sum()), len(truth) - count),
        "cohen_kappa": float(cohen_kappa_score(s, g)) if len(set(s) | set(g)) > 1 else None,
    }
