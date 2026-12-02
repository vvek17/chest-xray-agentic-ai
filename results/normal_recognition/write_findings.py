"""Write the final report from completed validation and holdout results."""

from collections import Counter
import csv
import json
from math import exp
from pathlib import Path

OUT = Path(__file__).resolve().parent
DISPLAY = {"medsiglip_margin": "MedSigLIP", "medgemma_margin": "MedGemma", "equal_calibrated": "Equal-weight pair"}


def line(label, values):
    return (f"| {label} | {values['normal_correct']} / 50 | {values['pneumonia_caught']} / 50 | "
            f"{values['normal_called_pneumonia']} | {values['pneumonia_missed']} | "
            f"{values['balanced_accuracy']:.1%} |")


def main():
    src = json.loads((OUT / "results.json").read_text())
    old = json.loads((OUT / "original_normal_image_summary.json").read_text())
    data = json.loads((OUT / "data_audit.json").read_text())
    selected = src["holdout_selected_rule"]
    rule = src["rule"]
    model = DISPLAY[rule["score"]]
    ref = src["reference_native_model"]
    native = src["holdout_baselines"][ref]
    raw_column = {"medgemma_margin": "medgemma_native", "medsiglip_margin": "medsiglip_native"}[ref]
    with (OUT / "holdout_predictions.csv").open(newline="", encoding="utf-8") as handle:
        predictions = list(csv.DictReader(handle))
    paired = Counter((r["reference_label"], r[raw_column] == r["reference_label"],
                      r["selected_rule_prediction"] == r["reference_label"]) for r in predictions)
    normal_up = paired[("Normal", False, True)]
    normal_down = paired[("Normal", True, False)]
    pneumonia_up = paired[("Pneumonia", False, True)]
    pneumonia_down = paired[("Pneumonia", True, False)]
    assert normal_up - normal_down == selected["normal_correct"] - native["normal_correct"]
    assert pneumonia_up - pneumonia_down == selected["pneumonia_caught"] - native["pneumonia_caught"]
    checks = "met" if src["holdout_meets_relative_sensitivity_guard"] else "missed"
    absolute = "met" if src["holdout_meets_validation_target"] else "missed"
    tables = "\n".join([
        *(line(DISPLAY[k] + " original", values) for k, values in src["holdout_baselines"].items()),
        line("Validation-selected rule", selected),
    ])
    val_tables = "\n".join(
        f"| {DISPLAY[r['score']]} | {r['view'].replace('_', ' ')} | {r['normal_correct']} / 50 | "
        f"{r['pneumonia_caught']} / 50 | {r['roc_auc']:.3f} |" for r in src["validation_candidates"]
    )
    cue_tables = "\n".join(
        f"| {name} | {values['Normal']['mean_brightness']:.3f} | {values['Pneumonia']['mean_brightness']:.3f} | "
        f"{values['Normal']['edge_strength']:.4f} | {values['Pneumonia']['edge_strength']:.4f} |"
        for name, values in old.items()
    )
    comparable_probability = (
        f" The cutoff is {rule['cutoff']:.7f} on the difference between the Pneumonia and Normal outputs, "
        f"which is {100 / (1 + exp(-rule['cutoff'])):.3f}% on this head's raw score scale."
    ) if rule["score"] != "equal_calibrated" else f" The cutoff on the blended score is {rule['cutoff']:.7f}."
    report = f"""# Improving recognition of Normal Bangladesh X-rays

This experiment tested the two approved frozen binary classifiers on their own scores. The current app and its safety gates continue to use their existing rules.

## Result on the separate holdout

| Rule | Normal correct | Pneumonia caught | Normal called Pneumonia | Pneumonia missed | Balanced accuracy |
|---|---:|---:|---:|---:|---:|
{tables}

Compared with the original {DISPLAY[ref]} rule, the validation-selected rule gained {normal_up} correct Normal calls and lost {normal_down}. It gained {pneumonia_up} Pneumonia calls and lost {pneumonia_down}. It **{checks}** the relative goal of losing at most two Pneumonia calls compared with that baseline and **{absolute}** the absolute target of catching at least {src['validation_sensitivity_floor_cases']} out of 50.

## What we changed in the experiment

The validation set was 50 Normal and 50 Pneumonia images. The independent holdout had a different 50 of each. All 200 were from different publisher groups, with the previously evaluated Bangladesh 200 groups excluded. Validation came from the publisher's Validation split. The holdout was reserved from the publisher's Training split. Neither model was trained on this Bangladesh archive. We checked against {data['prior_distinct_file_hashes_screened']:,} prior local image hashes and their decoded image fingerprints. [Dataset source](https://data.mendeley.com/datasets/9mkbjw63rs/1)

For each option, we set the cutoff on validation to catch at least {src['validation_sensitivity_floor_cases']} Pneumonia cases. This floor was within two cases of the more sensitive original model, with a minimum of 43 out of 50. We then chose the option that got the most Normal images right and locked it before scoring the holdout.

| Frozen score used | Image preparation | Normal correct | Pneumonia caught | ROC-AUC |
|---|---|---:|---:|---:|
{val_tables}

The selected rule uses **{model}** with **{rule['view'].replace('_', ' ')}** preparation.{comparable_probability} These are research decision scores. The border comparison removed only the black side strips before the usual square preparation.

## What we saw in the earlier Normal mistakes

Among the 100 Normal images tested earlier, MedSigLIP called 77 Pneumonia and MedGemma called 71 Pneumonia. We measured image brightness, contrast, and edge strength in that set.

| Model | Average brightness, correct Normal | Average brightness, wrong Normal | Average edge strength, correct Normal | Average edge strength, wrong Normal |
|---|---:|---:|---:|---:|
{cue_tables}

Incorrect calls had weaker image edges on average in this sample. This comparison measures an association, and the experiment did not vary sharpness. The controlled side-margin test and the cutoff experiment provided the evidence for choosing the rule.

## Scope of the result

Both evaluation groups came from the same Bangladesh archive. This test measures binary recognition on new image groups from that source. The old class-scope gate is a separate decision. It can still send a case to human review even when a binary model's label improves.

- [Validation rule and full metrics](results.json)
- [Holdout predictions](holdout_predictions.csv)
- [Selected image manifest](selected_images.csv)
- [Data overlap checks](data_audit.json)
"""
    (OUT / "findings.md").write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
