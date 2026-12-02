"""Write the report from the verified Bangladesh batch totals."""

import json
from pathlib import Path

OUT = Path(__file__).resolve().parent


def percent(value):
    return "Unavailable" if value is None else f"{value:.2f}%"


def rows_of_counts(counter):
    return "\n".join(f"| {key} | {value['count']} | {percent(value['percent'])} |" for key, value in counter.items())


def main():
    summary = json.loads((OUT / "bangladesh_summary.json").read_text())
    audit = json.loads((OUT / "bangladesh_dataset_audit.json").read_text())
    a, g, h = (summary[key] for key in ("agent", "additional_analysis", "human_review"))
    scope = summary["scope_scores"]
    scope_note = (
        f"The existing scope check uses the combined COVID-19 and Tuberculosis scores. In "
        f"{scope['at_or_above_threshold']} cases, that sum met or exceeded the rejection threshold of "
        f"{scope['threshold']:.2f}. It ranged from {scope['minimum']:.3f} to {scope['maximum']:.3f} in the cases "
        f"with this review reason. The check adds two separate model scores, so the sum can exceed 1."
    ) if scope["tested"] else ""
    table = {**summary["truth_table_all_images"], "Any agreement": summary["model_agreement"],
             "Any disagreement": summary["model_disagreement"]}
    model_lines = "\n".join(
        f"| {name} | {model['correct']} | {model['incorrect']} | {model['review_required']} | "
        f"{percent(model['correct_of_all_percent'])} |"
        for name, model in summary["standalone"].items()
    )
    classified = {
        "Direct answers": (a["answered"], a["coverage_percent"], None),
        "Direct answers correct": (a["correct"], a["correct_of_all_percent"], a["correct_among_answered_percent"]),
        "Direct answers wrong": (a["incorrect"], a["incorrect_of_all_percent"], a["incorrect_among_answered_percent"]),
        "Human review required": (h["required"], h["required_percent_all"], None),
        "Human reviews completed": (h["completed"], h["completed_percent_all"], None),
        "Human reviews still pending": (h["pending"], h["required_percent_all"], None),
    }
    outcome_lines = "\n".join(
        f"| {name} | {n} | {percent(all_pct)} | {percent(direct_pct) if direct_pct is not None else '—'} |"
        for name, (n, all_pct, direct_pct) in classified.items()
    )
    matrix_lines = "\n".join(
        f"| {label} | " + " | ".join(
            f"{n} ({percent(a['confusion_percent_within_reference_class'][label][decision])})"
            for decision, n in counts.items()
        ) + " |"
        for label, counts in a["confusion_counts"].items()
    )
    reasons = "\n".join(
        f"| {name} | {values['count']} | {percent(values['percent'])} | "
        f"{percent(h['all_reasons_percent_all'][name]['percent'])} |"
        for name, values in h["all_reasons_percent_among_reviews"].items()
    )
    text_support = "\n".join(
        f"| {name} | {values['count']} | {percent(values['percent'])} | "
        f"{percent(g['support_percent_among_all'][name]['percent'])} |"
        for name, values in g["support_percent_among_required"].items()
    )
    report = f"""# Bangladesh hybrid pipeline test

The agent gave **{a['answered']} direct answers out of 200** and requested human review on **{h['required']}**. Of its direct answers, **{a['correct']} were correct and {a['incorrect']} were wrong**. No reviewer submitted a decision in this batch.

## Dataset

The sample contains 100 Normal and 100 Pneumonia images taken only from the publisher's Test split, using seed 42. The ZIP has 700 images per class in Training and 150 per class in Validation and Test. The metadata agreed with the label folders, and all 300 Test file checksums matched. The publisher describes the labels as based on radiology reports from Dhaka Medical College Hospital. [Original dataset and license](https://data.mendeley.com/datasets/9mkbjw63rs/1)

The sample has 200 distinct publisher groups, byte hashes, and grayscale pixel hashes. The selection excluded {audit['publisher_exact_duplicate_copies_in_test']} publisher-marked copies. Comparison with {audit['prior_distinct_file_hashes']:,} distinct prior file hashes and their decoded images found {audit['exact_prior_matches_in_test']} exact matches and {audit['possible_near_prior_matches_in_test']} possible near match, which was excluded. The near-match screen compared perceptual fingerprints and pixel correlation. Patient IDs are unavailable across datasets, so this checks for repeated images. The selected PNGs were copied byte-for-byte.

## Initial predictions

| Outcome | Images | Share of all 200 |
|---|---:|---:|
{rows_of_counts(table)}

When the models agreed, their shared label was correct **{percent(summary['both_correct_among_agreements_percent'])}** of the time.

| Model | Correct | Wrong | Missing | Correct out of 200 |
|---|---:|---:|---:|---:|
{model_lines}

## Additional MedGemma analysis

The existing workflow called for extra analysis on **{g['required']} images ({percent(g['required_percent_all'])})**. The following outcomes compare the direction of the generated text with the dataset label. Text that clearly favors Pneumonia counts as support for Pneumonia. A clear-lung interpretation with no competing positive finding counts as support for Normal. Text with both sides, a different abnormality, alternatives without a preference, or a cutoff before a clear direction counts as inconclusive. This is scoring the text for the experiment. The described findings remain unverified. Human review is tracked separately.

| Text outcome | Images | Share of analysis cases | Share of all 200 |
|---|---:|---:|---:|
{text_support}

## Agent answers and human involvement

| Outcome | Images | Share of all 200 | Share of direct answers |
|---|---:|---:|---:|
{outcome_lines}

The agent issued no final class labels, so accuracy on direct answers could not be calculated. The agent gave a correct answer on **{percent(a['correct_of_all_percent'])}** of all 200 images. Its coverage was **{percent(a['coverage_percent'])}**.

| Dataset label | Answered Normal | Answered Pneumonia | Uncertain |
|---|---:|---:|---:|
{matrix_lines}

One case can trigger more than one review rule. The CSV contains the exact reason and model output for each image.

| Reason for human review | Images | Share of reviews | Share of all 200 |
|---|---:|---:|---:|
{reasons}

{scope_note}

## Saved files

- [Selected images and labels](bangladesh_selected_manifest.csv) and [dataset audit](bangladesh_dataset_audit.json)
- [Per-image truth table, review reasons, and text](bangladesh_truth_table.csv) and [all counts and percentages](bangladesh_summary.json)
- [Raw saved pipeline output](bangladesh_pipeline_results.jsonl) and [text support scoring](bangladesh_text_support.csv)

The batch used the installed checkpoints, saved policy, and existing Agent review function on the Mac. Dataset labels were used for scoring after inference. No reviewer decisions were generated by the batch.
"""
    (OUT / "bangladesh_findings.md").write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
