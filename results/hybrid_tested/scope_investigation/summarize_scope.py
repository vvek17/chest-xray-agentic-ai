"""Explain the replay and inspect downstream checks without issuing any labels."""

from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
LABELS = ("Normal", "Pneumonia")
SCOPE = ("Covid-19", "Tuberculosis")
BANGLADESH = "Bangladesh agreements"
ORIGINAL = "Original safety test sample"


def summarize(rows):
    return {
        "n": len(rows),
        "scope_condition_failed": sum(r["scope_condition_failed"] == "True" for r in rows),
        "scope_was_actual_stop": sum(r["legacy_safety_reason"] == "outside_supported_labels" for r in rows),
        "score_threshold_failed": sum(r["score_gate_failed"] == "True" for r in rows),
        "outside_label_ranks_first": sum(r["outside_class_ranks_first"] == "True" for r in rows),
        "softmax_scope_same_cutoff_failed": sum(r["softmax_scope_failed_same_cutoff"] == "True" for r in rows),
        "median_scope_sum": float(np.median([float(r["scope_score"]) for r in rows])),
        "median_class_sigmoid": {label: float(np.median([float(r[f"sigmoid_{label}"]) for r in rows])) for label in SCOPE},
        "four_class_top_labels": dict(Counter(r["top_four_class"] for r in rows)),
        "legacy_safety_reasons": dict(Counter(r["legacy_safety_reason"] for r in rows)),
    }


def main():
    with (OUT / "scope_scores.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    provenance = json.loads((OUT / "provenance.json").read_text())
    baseline = [r for r in rows if r["variant"] == "two_cleans"]
    cohorts = {q: [r for r in baseline if r["cohort"] == q] for q in dict.fromkeys(r["cohort"] for r in baseline)}
    b = cohorts[BANGLADESH]
    assert len(b) == 171 and all(r["legacy_safety_reason"] == "outside_supported_labels" for r in b)
    assert max(abs(float(r["scope_score"]) - float(r["saved_scope_score"])) for r in b) < .002

    by_cohort = {}
    for name, part in cohorts.items():
        supported = [r for r in part if r["reference_label"] in LABELS]
        by_cohort[name] = {"all": summarize(part), "binary_reference": summarize(supported)}
        unsupported = [r for r in part if r["reference_label"] not in LABELS]
        if unsupported:
            by_cohort[name]["outside_reference"] = summarize(unsupported)
        comparisons = [r for r in part if r["agreement_label"]]
        if comparisons:
            by_cohort[name]["agreement_subset"] = summarize(comparisons)

    downstream = Counter()
    next_gate = Counter()
    downstream_rows = []
    limit = provenance["downstream_score_threshold"]
    for row in b:
        fails_legacy = float(row["legacy_two_score"]) < limit
        different = row["legacy_two_label"] != row["agreement_label"]
        fails_hybrid = row["saved_hybrid_policy_check"] != "accepted_agreement"
        downstream["independent_hybrid_flags"] += fails_hybrid
        downstream["scope_was_only_logged_reason"] += not fails_hybrid
        downstream["binary_score_below_cutoff"] += fails_legacy
        downstream["legacy_binary_label_disagrees"] += different
        downstream["label_disagrees_given_score_pass"] += different and not fails_legacy
        if fails_legacy:
            outcome = "legacy binary score below cutoff"
        elif different:
            outcome = "legacy binary label disagrees"
        elif fails_hybrid:
            outcome = "saved hybrid reliability blocks"
        else:
            outcome = "would pass remaining gates"
            downstream["matched_reference_among_cases_passing_remaining_gates"] += row["agreement_label"] == row["reference_label"]
        next_gate[outcome] += 1
        downstream_rows.append({
            "filename": row["filename"], "reference": row["reference_label"],
            "shared_label": row["agreement_label"], "legacy_label": row["legacy_two_label"],
            "legacy_score": row["legacy_two_score"], "saved_hybrid_policy_check": row["saved_hybrid_policy_check"],
            "remaining_rules_diagnostic": outcome,
        })

    variations = {
        name: summarize([r for r in rows if r["cohort"] == BANGLADESH and r["variant"] == name])
        for name in dict.fromkeys(r["variant"] for r in rows)
    }
    projection = {}
    with np.load(OUT / "scope_features.npz", allow_pickle=False) as data:
        for label in LABELS:
            earlier_rows = cohorts[ORIGINAL]
            previous = [i for i, r in enumerate(earlier_rows) if r["reference_label"] == label]
            recent = [i for i, r in enumerate(b) if r["reference_label"] == label]
            shift = data[BANGLADESH][recent].astype(float).mean(axis=0) - data[ORIGINAL][previous].astype(float).mean(axis=0)
            projection[label] = {}
            for cls, index in zip(SCOPE, (0, 3), strict=True):
                a = float(np.mean([float(earlier_rows[i][f"logit_{cls}"]) for i in previous]))
                z = float(np.mean([float(b[i][f"logit_{cls}"]) for i in recent]))
                projected = float(shift @ data["effective_four_weights"][index].astype(float))
                assert abs(z - a - projected) < 1e-5
                projection[label][cls] = {"old_mean_logit": a, "bangladesh_mean_logit": z, "increase": z-a,
                                          "increase_explained_by_embedding_shift_with_same_weights": projected}
    iu = cohorts["IU Indiana earlier 40"]
    payload = {
        "cohorts": by_cohort, "bangladesh_preprocessing": variations,
        "second_clean_changed_bangladesh": sum(r["second_clean_changed"] == "True" for r in b),
        "bangladesh_cropped_size_counts": dict(Counter(r["cleaned_twice_size"] for r in b)),
        "saved_replay_max_scope_score_difference": max(abs(float(r["scope_score"]) - float(r["saved_scope_score"])) for r in b),
        "iu_replay_max_score_difference": max(abs(float(r["scope_score"]) - float(r["saved_scope_score"])) for r in iu),
        "downstream_checks_count_overlaps": dict(downstream),
        "first_other_block_or_pass": dict(next_gate), "mean_logit_shift": projection,
    }
    (OUT / "scope_summary.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    with (OUT / "downstream_batch_checks.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, list(downstream_rows[0]))
        writer.writeheader()
        writer.writerows(downstream_rows)
    print("Reproduced all 171 saved class-scope rejections and checked the other gates.")


if __name__ == "__main__":
    main()
