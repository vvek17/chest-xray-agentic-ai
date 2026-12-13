"""Summarize the complete batch, including abstentions and text-support audit."""

from collections import Counter
import csv
import json
from pathlib import Path

from backend.config import OUT_OF_SCOPE_LIMIT

OUT = Path(__file__).resolve().parent

TRUTH_BUCKETS = (
    "Both correct and agree", "Both wrong and agree", "Only MedSigLIP correct",
    "Only MedGemma correct", "Missing model result",
)
SUPPORT_BUCKETS = ("Supports correct answer", "Supports wrong answer", "Inconclusive", "Unsuccessful")
LABELS = ("Normal", "Pneumonia")


def pct(n, d):
    return round(100 * n / d, 4) if d else None


def counts_with_pct(counter, total):
    return {key: {"count": count, "percent": pct(count, total)} for key, count in counter.items()}


def load_cases():
    rows = [json.loads(line) for line in (OUT / "bangladesh_pipeline_results.jsonl").read_text().splitlines()]
    assert len(rows) == 200 == len({row["file"] for row in rows})
    assert Counter(r["reference_label"] for r in rows) == dict.fromkeys(LABELS, 100)
    return rows


def truth_bucket(siglip, gemma, reference):
    if any(label not in LABELS for label in (siglip, gemma)):
        return TRUTH_BUCKETS[4]
    if siglip == gemma:
        return TRUTH_BUCKETS[int(siglip != reference)]
    return TRUTH_BUCKETS[2 if siglip == reference else 3]


def review_categories(result, bucket):
    """Record each review trigger. A case can fail more than one check."""
    categories = []
    details = result.get("reliability_check", {})
    scope = result.get("safety_check", {})
    if bucket in TRUTH_BUCKETS[2:4]:
        categories.append("Models disagreed")
        if result["additional_analysis_status"] == "failed":
            categories.append("Additional analysis failed")
    elif bucket == TRUTH_BUCKETS[4]:
        categories.append("Model result unavailable")
    else:
        if scope.get("status") != "accepted":
            reason = scope.get("reason")
            categories.append({
                "not_chest_xray": "Chest X-ray similarity below threshold",
                "outside_supported_labels": "Outside supported class scope",
                "low_confidence": "Existing safety classifier score below threshold",
            }.get(reason, "Existing safety checks unavailable"))
        elif scope.get("label") != result["predictions"]["MedSigLIP"]["label"]:
            categories.append("Existing safety classifier disagreed")
        reason = details.get("policy_check")
        if reason in {
            "low_image_contrast", "combined_score_conflicts_with_agreement",
            "below_agreement_or_disagreement_threshold", "invalid_model_or_image_values",
        }:
            categories.append({
                "low_image_contrast": "Image contrast below threshold",
                "combined_score_conflicts_with_agreement": "Weighted score conflicts with shared label",
                "below_agreement_or_disagreement_threshold": "Shared label support below threshold",
                "invalid_model_or_image_values": "Invalid model or image values",
            }[reason])
    return categories or ["Other review reason"]


def measure(answers):
    total = len(answers)
    matrix = {
        actual: {pred: sum(given == (actual, pred) for given in answers) for pred in (*LABELS, "Uncertain")}
        for actual in LABELS
    }
    tn, fp, skipped_normal = matrix["Normal"].values()
    fn, tp, skipped_pneumonia = matrix["Pneumonia"].values()
    unsure = skipped_normal + skipped_pneumonia
    answered = total - unsure
    return {
        "total": total, "correct": tn + tp, "incorrect": fp + fn, "review_required": unsure,
        "answered": answered, "coverage_percent": pct(answered, total),
        "correct_among_answered_percent": pct(tn + tp, answered),
        "incorrect_among_answered_percent": pct(fp + fn, answered),
        "correct_of_all_percent": pct(tn + tp, total), "incorrect_of_all_percent": pct(fp + fn, total),
        "review_required_percent": pct(unsure, total),
        "pneumonia_detected_percent_all": pct(tp, tp + fn + skipped_pneumonia),
        "normal_recognized_percent_all": pct(tn, tn + fp + skipped_normal),
        "pneumonia_precision_percent_answered": pct(tp, tp + fp),
        "pneumonia_sensitivity_percent_answered": pct(tp, tp + fn),
        "normal_specificity_percent_answered": pct(tn, tn + fp),
        "f1_percent_answered": pct(2 * tp, 2 * tp + fp + fn),
        "confusion_counts": matrix,
        "confusion_percent_within_reference_class": {
            actual: {pred: pct(n, sum(cell.values())) for pred, n in cell.items()} for actual, cell in matrix.items()
        },
    }


def main():
    rows = load_cases()
    with (OUT / "bangladesh_text_support.csv").open(newline="", encoding="utf-8") as handle:
        annotations = list(csv.DictReader(handle))
    by_number = {int(row["case"]): row for row in annotations}
    assert len(by_number) == len(annotations)
    assert set(by_number) == {number for number, r in enumerate(rows, 1) if r["pipeline"]["additional_analysis_status"] == "finished"}
    assert all(value["support"] in (*LABELS, "Inconclusive") for value in by_number.values())

    truth = Counter(dict.fromkeys(TRUTH_BUCKETS, 0))
    support = Counter(dict.fromkeys(SUPPORT_BUCKETS, 0))
    review_reasons, primary_reasons, review_messages = Counter(), Counter(), Counter()
    standalone = {name: [] for name in ("MedSigLIP", "MedGemma")}
    status, classified, table = Counter(), [], []
    for number, row in enumerate(rows, 1):
        result, reference = row["pipeline"], row["reference_label"]
        pred = {key: result["predictions"].get(key, {}) for key in standalone}
        s, g = (value.get("label", "") for value in pred.values())
        bucket = truth_bucket(s, g, reference)
        truth[bucket] += 1
        for name, decision in zip(standalone, (s, g), strict=True):
            standalone[name].append((reference, decision or "Uncertain"))
        route = result["additional_analysis_status"]
        status[route] += 1
        category, leaning, evidence = "", "", ""
        if route == "failed":
            category = "Unsuccessful"
        elif route == "finished":
            leaning = by_number[number]["support"]
            evidence = by_number[number]["evidence"]
            category = "Inconclusive" if leaning == "Inconclusive" else (
                "Supports correct answer" if leaning == reference else "Supports wrong answer"
            )
        if category:
            support[category] += 1
        assert (route != "skipped") == (bucket in TRUTH_BUCKETS[2:4])

        accepted = result["status"] == "accepted"
        if not accepted:
            categories = review_categories(result, bucket)
            review_reasons.update(categories)
            primary_reasons[categories[0]] += 1
            review_messages.update(result["reasons"])
        else:
            categories = []
        classified.append((reference, result["decision"]))
        table.append({
            "case": number, "file": row["file"], "group_id": row["group_id"], "reference_label": reference,
            "medsiglip_prediction": s, "medgemma_prediction": g, "truth_table_group": bucket,
            "medsiglip_correct": s == reference, "medgemma_correct": g == reference,
            "agent_answer": result["decision"], "direct_answer": accepted,
            "direct_answer_correct": accepted and result["decision"] == reference,
            "human_review_required": not accepted, "review_categories": " | ".join(categories),
            "review_reasons": " | ".join(result["reasons"]), "human_review_completed": False,
            "additional_analysis_status": route, "analysis_support": leaning,
            "analysis_support_result": category, "analysis_evidence": evidence,
            "additional_analysis": result["additional_analysis"],
        })
    required = status["finished"] + status["failed"]
    agreement = truth[TRUTH_BUCKETS[0]] + truth[TRUTH_BUCKETS[1]]
    assert sum(truth.values()) == 200 and sum(support.values()) == required
    assert agreement + required + truth[TRUTH_BUCKETS[4]] == 200
    agent = measure(classified)
    assert sum(primary_reasons.values()) == agent["review_required"]
    scope_scores = [
        r["pipeline"]["safety_check"]["out_of_scope_score"] for r in rows
        if r["pipeline"].get("safety_check", {}).get("reason") == "outside_supported_labels"
    ]
    summary = {
        "scope_scores": {
            "threshold": OUT_OF_SCOPE_LIMIT, "tested": len(scope_scores),
            "at_or_above_threshold": sum(score >= OUT_OF_SCOPE_LIMIT for score in scope_scores),
            "minimum": min(scope_scores, default=None), "maximum": max(scope_scores, default=None),
        },
        "clear_text_leanings": dict(Counter(entry["support"] for entry in annotations if entry["support"] in LABELS)),
        "total": 200, "truth_table_all_images": counts_with_pct(truth, 200),
        "model_agreement": {"count": agreement, "percent": pct(agreement, 200)},
        "model_disagreement": {"count": required, "percent": pct(required, 200)},
        "both_correct_among_agreements_percent": pct(truth[TRUTH_BUCKETS[0]], agreement),
        "standalone": {key: measure(answers) for key, answers in standalone.items()},
        "additional_analysis": {
            "required": required, "required_percent_all": pct(required, 200), "finished": status["finished"],
            "failed": status["failed"], "skipped": status["skipped"],
            "status_percent_among_all": counts_with_pct(
                {key: status[key] for key in ("finished", "failed", "skipped")}, 200
            ),
            "support_percent_among_required": counts_with_pct(support, required),
            "support_percent_among_all": counts_with_pct(support, 200),
        },
        "agent": agent,
        "human_review": {
            "required": agent["review_required"], "required_percent_all": agent["review_required_percent"],
            "completed": 0, "completed_percent_all": 0.0, "completed_percent_required": pct(0, agent["review_required"]),
            "pending": agent["review_required"],
            "primary_reasons_percent_among_reviews": counts_with_pct(primary_reasons, agent["review_required"]),
            "primary_reasons_percent_all": counts_with_pct(primary_reasons, 200),
            "all_reasons_percent_among_reviews": counts_with_pct(review_reasons, agent["review_required"]),
            "all_reasons_percent_all": counts_with_pct(review_reasons, 200), "raw_review_messages": dict(review_messages),
        },
        "local_pipeline_seconds": sum(row["seconds"] for row in rows),
    }
    with (OUT / "bangladesh_truth_table.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    (OUT / "bangladesh_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print("Verified all 200 rows and all additional analysis labels.")


if __name__ == "__main__":
    main()
