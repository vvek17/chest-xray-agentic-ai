"""Confirm all downstream gate counts with the app's one-image inference size."""

from collections import Counter
import csv
import json

from trace_scope import OUT, fixed_cohorts, image_views, score, encode
from backend import config, xray_check as safety


def main():
    cases = fixed_cohorts()["Bangladesh agreements"]
    checker = safety.load_checker()
    rows, counts = [], Counter()
    for index, (path, label, saved) in enumerate(cases, start=1):
        meta, views = image_views(path, False)
        values = score(checker, encode(checker, [views["two_cleans"]]))
        expected = saved["safety_check"]["out_of_scope_score"]
        assert abs(values["scope_score"] - expected) < 1e-6
        assert values["legacy_safety_reason"] == "outside_supported_labels"
        legacy_pass = values["legacy_two_score"] >= config.CONFIDENCE_LIMIT
        shared = saved["predictions"]["MedSigLIP"]["label"]
        agrees = values["legacy_two_label"] == shared
        hybrid_pass = saved["reliability_check"]["policy_check"] == "accepted_agreement"
        if not legacy_pass:
            category = "legacy binary score below cutoff"
        elif not agrees:
            category = "legacy binary label disagrees"
        elif not hybrid_pass:
            category = "saved hybrid reliability blocks"
        else:
            category = "would pass remaining gates"
        counts[category] += 1
        counts["scope_was_only_logged_reason"] += hybrid_pass
        counts["matched_reference_among_cases_passing_remaining_gates"] += category == "would pass remaining gates" and shared == label
        rows.append({"filename": path.name, "reference": label, "shared_label": shared,
                     "legacy_label": values["legacy_two_label"], "legacy_score": values["legacy_two_score"],
                     "saved_hybrid_policy_check": saved["reliability_check"]["policy_check"],
                     "remaining_rules_diagnostic": category})
        if index % 40 == 0 or index == len(cases):
            print(f"Verified {index}/{len(cases)} with the app's batch size of one.", flush=True)
    with (OUT / "downstream_checks.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (OUT / "downstream_exact_counts.json").write_text(json.dumps(dict(counts), indent=2) + "\n")
    print(dict(counts), flush=True)


if __name__ == "__main__":
    main()
