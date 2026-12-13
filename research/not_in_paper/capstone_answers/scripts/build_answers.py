"""Build the seven capstone answer tables from the project's saved experiments.

Nothing is retrained and no model is re-run. Every number below comes from a file
that is already in the repository:

  research/05_hybrid_model/        the six configurations, validation 64 + test 64
  research/08_final_test_bangladesh/first_run/            the Bangladesh 200 raw run records
  research/08_final_test_bangladesh/final_rules/       the Bangladesh 200 re-decided with the current rules
  research/06_chexpert_check/chexpert_test/   CheXpert 100
  research/03_medsiglip_model/    the corrected probe on every test set
  research/01_old_experiment/indiana_*/             the Indiana 80 single-model studies

Where a number was never measured, the table says so instead of guessing.
"""

import csv
import json
from pathlib import Path
import statistics
import sys
from unittest.mock import Mock

from PIL import Image

HERE = Path(__file__).resolve().parent
OUT = HERE.parent
PROJECT = OUT.parents[2]
sys.path.insert(0, str(PROJECT))

from backend import conditional_review as review   # noqa: E402

HYBRID = PROJECT / "research/05_hybrid_model"
BANGLA = PROJECT / "research/08_final_test_bangladesh/first_run"
NOT_MEASURED = "not measured"
NOT_AVAILABLE = "not available"


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(name, rows):
    path = OUT / name
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {name}  ({len(rows)} rows)")


def rate(top, bottom, places=4):
    return round(top / bottom, places) if bottom else ""


# ============================================================
# One metric function, used for every configuration everywhere
# ============================================================
def metrics(cases):
    """cases is a list of (truth, prediction). A prediction of Uncertain is not an answer."""
    answered = [(t, p) for t, p in cases if p in ("Normal", "Pneumonia")]
    tp = sum(t == "Pneumonia" and p == "Pneumonia" for t, p in answered)
    tn = sum(t == "Normal" and p == "Normal" for t, p in answered)
    fp = sum(t == "Normal" and p == "Pneumonia" for t, p in answered)
    fn = sum(t == "Pneumonia" and p == "Normal" for t, p in answered)
    correct, n = tp + tn, len(cases)
    sens, spec = rate(tp, tp + fn), rate(tn, tn + fp)
    balanced = round((sens + spec) / 2, 4) if sens != "" and spec != "" else ""
    return {
        "images": n,
        "answered": len(answered),
        "sent_to_human_review": n - len(answered),
        "coverage": rate(len(answered), n),
        "human_review_rate": rate(n - len(answered), n),
        "correct": correct,
        "incorrect": len(answered) - correct,
        "accuracy_answered": rate(correct, len(answered)),
        "correct_fraction_all_images": rate(correct, n),
        "precision_pneumonia": rate(tp, tp + fp),
        "recall_sensitivity": sens,
        "specificity": spec,
        "f1": rate(2 * tp, 2 * tp + fp + fn),
        "balanced_accuracy": balanced,
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "confusion_truthNormal_calledNormal": tn,
        "confusion_truthNormal_calledPneumonia": fp,
        "confusion_truthPneumonia_calledNormal": fn,
        "confusion_truthPneumonia_calledPneumonia": tp,
    }


# ============================================================
# Source 1. The six offline configurations
# ============================================================
OFFLINE = read_csv(HYBRID / "individual_predictions.csv")
CONFIGS = ["medsiglip_only", "medgemma_only", "equal_weight", "reliability_weighted",
           "agreement_only", "full_controller"]
CONFIG_NAMES = {
    "medsiglip_only": "1. MedSigLIP alone",
    "medgemma_only": "2. MedGemma alone",
    "equal_weight": "3. Equal weight average",
    "reliability_weighted": "4. Reliability weighted average",
    "agreement_only": "5. Agreement only (abstain on disagreement)",
    "full_controller": "6. Full controller (weights + thresholds + contrast)",
}


def offline(phase, configuration, source=None):
    return [r for r in OFFLINE if r["phase"] == phase and r["configuration"] == configuration
            and (source is None or r["source"] == source)]


# ============================================================
# Source 2. The Bangladesh 200, re-decided with the current rules
# ============================================================
def load_bangladesh():
    """Replay each saved record through the current run_review, as the rule-update run did."""
    rows = [json.loads(line) for line in (BANGLA / "bangladesh_pipeline_results.jsonl").read_text().splitlines()]
    policy = json.loads((review.EVALUATION / "controller_validation_policy.json").read_text())
    validation = json.loads((review.EVALUATION / "independent_validation_metrics.json").read_text())
    weights = dict(zip(review.MODELS, policy["weights"]))
    records = []
    for number, row in enumerate(rows, 1):
        saved = row["pipeline"]
        logits = {n: [e["logits"]["Normal"], e["logits"]["Pneumonia"]]
                  for n, e in saved["predictions"].items()}
        with Image.open(row["path"]) as handle:
            original = handle.convert("RGB")
        result = review.run_review(
            original, {n: (lambda _i, n=n: logits[n]) for n in review.MODELS},
            policy, validation, None,
            Mock(return_value=saved.get("additional_analysis") or "no report"),
        )
        # The same combined score, but used with a plain 0.5 cut and no extra analysis.
        calibrated = {n: e["calibrated_scores"]["Pneumonia"] for n, e in saved["predictions"].items()}
        combined = sum(calibrated[n] * weights[n] for n in review.MODELS)
        resolution = result.get("disagreement_resolution") or {}
        records.append({
            "number": number,
            "file": row["file"],
            "truth": row["reference_label"],
            "medsiglip": saved["predictions"]["MedSigLIP"]["label"],
            "medgemma": saved["predictions"]["MedGemma"]["label"],
            "medsiglip_calibrated_pneumonia": round(calibrated["MedSigLIP"], 6),
            "medgemma_calibrated_pneumonia": round(calibrated["MedGemma"], 6),
            "medsiglip_logits": f'Normal={saved["predictions"]["MedSigLIP"]["logits"]["Normal"]:.4f}; '
                                f'Pneumonia={saved["predictions"]["MedSigLIP"]["logits"]["Pneumonia"]:.4f}',
            "medgemma_logits": f'Normal={saved["predictions"]["MedGemma"]["logits"]["Normal"]:.4f}; '
                               f'Pneumonia={saved["predictions"]["MedGemma"]["logits"]["Pneumonia"]:.4f}',
            "combined_pneumonia_score": round(combined, 6),
            "hybrid_no_extra": "Pneumonia" if combined > 0.5 else "Normal",
            "agent_decision": result["decision"],
            "agent_status": result["status"],
            "extra_analysis": result["additional_analysis_status"],
            "candidate": resolution.get("candidate") or "",
            "candidate_score": round(max(resolution["weighted_scores"].values()), 6)
                               if resolution.get("weighted_scores") else "",
            "analysis_label": resolution.get("analysis_label") or "",
            "analysis_conflicts": resolution.get("analysis_conflicts", ""),
            "reasons": " | ".join(result["reasons"]),
            "legacy_safety_status": saved.get("safety_check", {}).get("status", ""),
            "legacy_safety_reason": saved.get("safety_check", {}).get("reason", ""),
            "seconds": round(row["seconds"], 3),
            "analysis_text": result["additional_analysis"],
        })
    return records


print("replaying the Bangladesh 200 through the current rules ...")
BANG = load_bangladesh()
assert len(BANG) == 200

BANG_CONFIGS = {
    "1. MedSigLIP alone": lambda r: r["medsiglip"],
    "2. MedGemma alone": lambda r: r["medgemma"],
    "3. Hybrid without extra analysis or safety handling": lambda r: r["hybrid_no_extra"],
    "4. Complete agent (current rules + extra analysis)": lambda r: r["agent_decision"],
}


# ============================================================
# 01. Hybrid evaluation
# ============================================================
def build_01():
    rows = []
    for phase in ("validation", "test"):
        for scope in ("Overall", "Guangzhou", "NIH"):
            for configuration in CONFIGS:
                sub = offline(phase, configuration, None if scope == "Overall" else scope)
                values = metrics([(r["label"], r["prediction"]) for r in sub])
                rows.append({
                    "experiment": "Six offline hybrid configurations",
                    "cohort": f"{phase} 64 (held out, patient-group disjoint)",
                    "dataset_scope": scope,
                    "configuration": CONFIG_NAMES[configuration],
                    "configuration_key": configuration,
                    **values,
                    "inference_time_seconds": NOT_MEASURED,
                    "inference_time_note": "This offline run did not record timings. "
                                           "Measured timings are in 05_end_to_end_evaluation.csv.",
                })
    return rows


# ============================================================
# 02. Model collaboration
# ============================================================
def collaboration(cases, baseline, hybrid, label_cohort, label_hybrid):
    """cases: list of dicts with truth, baseline prediction and hybrid prediction."""
    base_wrong = [c for c in cases if c[baseline] != c["truth"]]
    base_right = [c for c in cases if c[baseline] == c["truth"]]
    fixed = [c for c in base_wrong if c[hybrid] == c["truth"]]
    broken = [c for c in base_right if c[hybrid] in ("Normal", "Pneumonia") and c[hybrid] != c["truth"]]
    withheld_wrong = [c for c in base_wrong if c[hybrid] not in ("Normal", "Pneumonia")]
    withheld_right = [c for c in base_right if c[hybrid] not in ("Normal", "Pneumonia")]
    return {
        "cohort": label_cohort,
        "baseline_model": baseline,
        "compared_with": label_hybrid,
        "images": len(cases),
        "baseline_incorrect": len(base_wrong),
        "baseline_incorrect_fixed": len(fixed),
        "correction_rate": rate(len(fixed), len(base_wrong)),
        "baseline_correct_broken": len(broken),
        "error_introduction_rate": rate(len(broken), len(base_right)),
        "net_improvement_images": len(fixed) - len(broken),
        "baseline_incorrect_withheld_for_human": len(withheld_wrong),
        "baseline_correct_withheld_for_human": len(withheld_right),
    }


def build_02():
    rows = []
    # ---- the offline cohorts ----
    for phase in ("validation", "test"):
        per_image = {}
        for configuration in CONFIGS:
            for r in offline(phase, configuration):
                per_image.setdefault(r["sha256"], {"truth": r["label"],
                                                   "MedSigLIP": r["medsiglip_label"],
                                                   "MedGemma": r["medgemma_label"]})[configuration] = r["prediction"]
        cases = list(per_image.values())
        both_right = sum(c["MedSigLIP"] == c["truth"] and c["MedGemma"] == c["truth"] for c in cases)
        both_wrong = sum(c["MedSigLIP"] != c["truth"] and c["MedGemma"] != c["truth"] for c in cases)
        cohort = f"{phase} 64"
        # MedGemma's own prediction, which is not a controller decision.
        rows.append({**collaboration(cases, "MedSigLIP", "MedGemma", cohort,
                                     "MedGemma's own prediction, not a controller decision"),
                     "both_models_correct": both_right, "both_models_incorrect": both_wrong})
        # What the controller configurations actually changed.
        for configuration in ("equal_weight", "reliability_weighted", "agreement_only", "full_controller"):
            rows.append({**collaboration(cases, "MedSigLIP", configuration, cohort,
                                         f"hybrid controller: {CONFIG_NAMES[configuration]}"),
                         "both_models_correct": both_right, "both_models_incorrect": both_wrong})
    # ---- Bangladesh, current rules ----
    cases = [{"truth": r["truth"], "MedSigLIP": r["medsiglip"], "MedGemma": r["medgemma"],
              "hybrid_no_extra": r["hybrid_no_extra"], "agent": r["agent_decision"]} for r in BANG]
    both_right = sum(c["MedSigLIP"] == c["truth"] and c["MedGemma"] == c["truth"] for c in cases)
    both_wrong = sum(c["MedSigLIP"] != c["truth"] and c["MedGemma"] != c["truth"] for c in cases)
    for key, name in (("MedGemma", "MedGemma's own prediction, not a controller decision"),
                      ("hybrid_no_extra", "hybrid without extra analysis (combined score at 0.5)"),
                      ("agent", "complete agent, current rules")):
        rows.append({**collaboration(cases, "MedSigLIP", key, "Bangladesh 200 (external)", name),
                     "both_models_correct": both_right, "both_models_incorrect": both_wrong})
    return rows


# ============================================================
# 03. Agent reliability
# ============================================================
def reliability(cases, cohort, resolved, human_review, note):
    agree = [c for c in cases if c["MedSigLIP"] == c["MedGemma"]]
    differ = [c for c in cases if c["MedSigLIP"] != c["MedGemma"]]
    agree_right = sum(c["MedSigLIP"] == c["truth"] for c in agree)
    return {
        "cohort": cohort,
        "images": len(cases),
        "agree_and_both_correct": agree_right,
        "agree_and_both_incorrect": len(agree) - agree_right,
        "disagree_and_medsiglip_correct": sum(c["MedSigLIP"] == c["truth"] for c in differ),
        "disagree_and_medgemma_correct": sum(c["MedGemma"] == c["truth"] for c in differ),
        "disagree_and_both_incorrect": sum(c["MedSigLIP"] != c["truth"] and c["MedGemma"] != c["truth"]
                                           for c in differ),
        "agreement_rate": rate(len(agree), len(cases)),
        "accuracy_when_both_agree": rate(agree_right, len(agree)),
        "incorrect_agreement_rate": rate(len(agree) - agree_right, len(agree)),
        "disagreements": len(differ),
        "disagreements_resolved_by_extra_analysis": resolved,
        "sent_for_human_review": human_review,
        "note": note,
    }


def build_03():
    rows = []
    for phase in ("validation", "test"):
        cases = [{"truth": r["label"], "MedSigLIP": r["medsiglip_label"], "MedGemma": r["medgemma_label"]}
                 for r in offline(phase, "medsiglip_only")]
        full = offline(phase, "full_controller")
        rows.append(reliability(
            cases, f"{phase} 64", NOT_AVAILABLE,
            sum(r["abstained"] == "True" for r in full),
            "The offline run never generated the written analysis, so the current step 3 cannot be "
            "replayed here. Human review here means the full controller abstained.",
        ))
    cases = [{"truth": r["truth"], "MedSigLIP": r["medsiglip"], "MedGemma": r["medgemma"]} for r in BANG]
    rows.append(reliability(
        cases, "Bangladesh 200 (external)",
        sum(r["extra_analysis"] == "finished" and r["agent_status"] == "accepted" for r in BANG),
        sum(r["agent_status"] == "needs_review" for r in BANG),
        "Current decision rules. All three extra analysis steps ran on every disagreement.",
    ))
    return rows


# ============================================================
# 04. External dataset generalization
# ============================================================
def build_04():
    rows = []
    corrected = [r for r in read_csv(PROJECT / "research/03_medsiglip_model/results.csv")
                 if r["probe"] == "multisource" and r["arm"] == "probe only"]
    names = {
        "original_internal_test": ("Original Chest_X-ray (Guangzhou + NIH mix, internal test)", "internal"),
        "new_test_guangzhou": ("Original Chest_X-ray (Guangzhou only)", "internal"),
        "new_test_nih": ("NIH (held out)", "external to Guangzhou"),
        "indiana_80": ("IU Indiana (80)", "fully external"),
        "indiana_40": ("IU Indiana (40 pneumonia subset)", "fully external"),
        "nih_existing_eval": ("NIH (earlier 600-image evaluation set)", "external"),
        "new_test_all": ("Corrected multisource holdout (all sources)", "internal"),
    }
    for r in corrected:
        name, kind = names.get(r["test_set"], (r["test_set"], ""))
        rows.append({
            "section": "A. Measured performance per dataset",
            "dataset": name, "relation_to_training": kind,
            "model": "MedSigLIP corrected multisource probe",
            "images": r["n"], "accuracy": r["accuracy"], "balanced_accuracy": r["balanced_accuracy"],
            "sensitivity": r["pneumonia_recall"], "specificity": r["normal_specificity"],
            "precision": r["precision"], "f1": r["f1"], "roc_auc": r["roc_auc"],
            "tp": r["tp"], "fn": r["fn"], "tn": r["tn"], "fp": r["fp"],
            "evidence": "research/03_medsiglip_model/results.csv",
            "status": "experimentally confirmed",
        })
    chex = json.loads((PROJECT / "research/06_chexpert_check/chexpert_test/metrics.json").read_text())
    rows.append({
        "section": "A. Measured performance per dataset",
        "dataset": "CheXpert (Stanford)", "relation_to_training": "fully external",
        "model": "MedSigLIP corrected multisource probe",
        "images": chex["n"], "accuracy": chex["accuracy"], "balanced_accuracy": chex["balanced_accuracy"],
        "sensitivity": chex["sensitivity_recall"], "specificity": chex["specificity"],
        "precision": chex["precision"], "f1": chex["f1"], "roc_auc": chex["roc_auc"],
        "tp": chex["true_positive"], "fn": chex["false_negative"],
        "tn": chex["true_negative"], "fp": chex["false_positive"],
        "evidence": "research/06_chexpert_check/chexpert_test/metrics.json",
        "status": "experimentally confirmed",
    })
    for name, key in (("MedSigLIP alone", "medsiglip"), ("MedGemma alone", "medgemma")):
        cases = [(r["truth"], r[key]) for r in BANG]
        values = metrics(cases)
        rows.append({
            "section": "A. Measured performance per dataset",
            "dataset": "Bangladesh, Dhaka Medical College Hospital", "relation_to_training": "fully external",
            "model": name, "images": values["images"], "accuracy": values["accuracy_answered"],
            "balanced_accuracy": values["balanced_accuracy"], "sensitivity": values["recall_sensitivity"],
            "specificity": values["specificity"], "precision": values["precision_pneumonia"],
            "f1": values["f1"], "roc_auc": NOT_MEASURED,
            "tp": values["tp"], "fn": values["fn"], "tn": values["tn"], "fp": values["fp"],
            "evidence": "research/08_final_test_bangladesh/final_rules/bangladesh_new_rule.csv",
            "status": "experimentally confirmed",
        })
    iu_s = json.loads((PROJECT / "research/01_old_experiment/indiana_medsiglip/summary.json").read_text())
    iu_g = json.loads((PROJECT / "research/01_old_experiment/indiana_medgemma/summary.json").read_text())
    rows.append({
        "section": "A. Measured performance per dataset",
        "dataset": "IU Indiana (80), old four-class prompt path", "relation_to_training": "fully external",
        "model": "MedSigLIP four-class probe + prompt",
        "images": 80, "accuracy": round(iu_s["medsiglip_editable_guidance"]["accuracy"], 4),
        "balanced_accuracy": "", "sensitivity": "", "specificity": "", "precision": "", "f1": "", "roc_auc": "",
        "tp": "", "fn": "", "tn": "", "fp": "",
        "evidence": "research/01_old_experiment/indiana_medsiglip/summary.json; "
                    f'{iu_s["medsiglip_editable_guidance"]["out_of_scope_predictions"]} of 80 answers were '
                    "Covid-19 or Tuberculosis, which the system does not support",
        "status": "experimentally confirmed",
    })
    rows.append({
        "section": "A. Measured performance per dataset",
        "dataset": "IU Indiana (80), old MedGemma probe", "relation_to_training": "fully external",
        "model": "MedGemma earlier Normal/Pneumonia probe",
        "images": 80, "accuracy": round(iu_g["accuracy"], 4),
        "balanced_accuracy": "", "sensitivity": "", "specificity": "", "precision": "", "f1": "", "roc_auc": "",
        "tp": "", "fn": "", "tn": "", "fp": "",
        "evidence": "research/01_old_experiment/indiana_medgemma/summary.json; it called 77 of 80 images Normal",
        "status": "experimentally confirmed",
    })

    source = json.loads((PROJECT / "research/03_medsiglip_model/source_prediction_results.json").read_text())
    scope = json.loads((PROJECT / "research/08_final_test_bangladesh/first_run/scope_investigation/downstream_exact_counts.json").read_text())
    findings = [
        ("Shortcut learning in the original model",
         "A decision tree using only file size and image dimensions, with no pixels, reached 98.00% on "
         "Normal vs Pneumonia and 91.54% on four classes, against the model's 98.35% and 95.63%.",
         "experimentally confirmed", "research/02_finding_the_cause/first_rebuild_with_leak/findings.md"),
        ("Dataset shift between hospitals",
         f"A classifier predicting the hospital from frozen embeddings reached "
         f"{source['hospital_from_embeddings_balanced_accuracy']:.2%} balanced accuracy. Hospital identity is "
         "strongly present in the embeddings.",
         "experimentally confirmed", "research/03_medsiglip_model/source_prediction_results.json"),
        ("Source-class correlation was the cause, not hospital diversity",
         "A single-hospital probe trained on 700 balanced Guangzhou images scored 0.900 on Indiana, the best "
         "of the five probes. Balance between source and class mattered; adding hospitals did not.",
         "experimentally confirmed", "research/03_medsiglip_model/findings.md"),
        ("Linear probe generalisation across hospitals",
         "Trained on NIH, tested on Guangzhou: 0.860. Trained on Guangzhou, tested on NIH: 0.853. "
         "Within Guangzhou: 0.953. Within NIH: 0.847.",
         "experimentally confirmed", "research/03_medsiglip_model/cross_source_results.csv"),
        ("Image preprocessing is not the cause of the external drop",
         "The old probe scored 0.650 on original preparation and 0.6375 on the tidied preparation for the "
         "same images. The difference is far too small to explain the external failure.",
         "experimentally confirmed", "research/03_medsiglip_model/results.csv"),
        ("Confidence score distribution is miscalibrated off-distribution",
         "On CheXpert the model ranks well (ROC-AUC 0.8756) but places its 0.5 line badly: 90% sensitivity "
         "against 60% specificity. Good ranking with poor thresholding.",
         "experimentally confirmed", "research/06_chexpert_check/chexpert_test/metrics.json"),
        ("Normal recognition is the dominant failure",
         "On CheXpert, 20 of 50 healthy chests were called Pneumonia. On Bangladesh, 66 of 82 answered "
         "healthy chests were called Pneumonia. Sensitivity stayed at 90% and 98.9%.",
         "experimentally confirmed",
         "research/06_chexpert_check/chexpert_test/metrics.json; research/08_final_test_bangladesh/final_rules/"),
        ("Why healthy images fail: distance from the training Normals",
         "Wrong Normals sat further from the training Normal images than right ones (0.668 against 0.750, "
         "p = 0.005) while closeness to the training Pneumonia images did not differ (0.597 against 0.611, "
         "p = 0.94). The failure is unfamiliarity, not pneumonia-likeness.",
         "experimentally confirmed", "research/06_chexpert_check/normal_misclassification_analysis/findings.md"),
        ("Legacy safety check effectiveness",
         f"The four-class scope gate flagged 171 of 171 Bangladesh agreements. Offline replay shows "
         f"{scope['would pass remaining gates']} images would have passed the remaining gates, "
         f"{scope['matched_reference_among_cases_passing_remaining_gates']} right and "
         f"{scope['would pass remaining gates'] - scope['matched_reference_among_cases_passing_remaining_gates']} "
         "wrong. The gate blocks nearly everything external and is not part of the current agent.",
         "experimentally confirmed", "research/08_final_test_bangladesh/first_run/scope_investigation/"),
        ("Incorrectly rejected images",
         "Under the current rules, of the 25 Bangladesh cases sent to a human, the class the combined score "
         "favoured was the true class in {favoured} of them. Those are correct answers that were withheld.",
         "experimentally confirmed", "research/08_final_test_bangladesh/final_rules/bangladesh_new_rule.csv"),
        ("Pediatric versus adult X-ray differences",
         "The original Guangzhou data is pediatric and NIH, Indiana, CheXpert and Bangladesh are adult. "
         "Performance does drop on every adult set, but no experiment varied age while holding the hospital, "
         "the equipment and the labelling process constant, so age is not isolated as the cause.",
         "suspected, not isolated", "no dedicated experiment in this project"),
        ("Frontal versus lateral X-ray differences",
         "The Indiana cohort contains lateral views and the model has no lateral training data. No experiment "
         "compared frontal against lateral performance on a matched set.",
         "suspected, not isolated", "no dedicated experiment in this project"),
        ("Prompt-based classification performance",
         "On the corrected internal test the prompt-only path reached 0.900 against the probe's 0.985. On "
         "Indiana the four-class prompt path answered Covid-19 or Tuberculosis on 43 of 80 images. The prompt "
         "path is not used anywhere in the current agent.",
         "experimentally confirmed", "research/03_medsiglip_model/results.csv; research/01_old_experiment/indiana_medsiglip/"),
        ("Image embedding differences",
         "Hospital is almost perfectly recoverable from the frozen embeddings, and the CheXpert analysis "
         "measured distance to the training Normals directly. The embeddings carry source information that "
         "the linear probe can use.",
         "experimentally confirmed",
         "research/03_medsiglip_model/source_prediction_results.json; research/06_chexpert_check/normal_misclassification_analysis/"),
    ]
    favoured = sum(1 for r in BANG if r["agent_status"] == "needs_review"
                   and r["candidate"] and r["candidate"] == r["truth"])
    for title, text, status, evidence in findings:
        rows.append({
            "section": "B. Investigation findings",
            "dataset": title, "relation_to_training": "", "model": "",
            "images": "", "accuracy": "", "balanced_accuracy": "", "sensitivity": "", "specificity": "",
            "precision": "", "f1": "", "roc_auc": "", "tp": "", "fn": "", "tn": "", "fp": "",
            "evidence": text.format(favoured=favoured) + "  [source: " + evidence + "]",
            "status": status,
        })
    return rows


# ============================================================
# 05. End to end agent evaluation
# ============================================================
def build_05():
    agree_seconds = [r["seconds"] for r in BANG if r["extra_analysis"] == "skipped"]
    all_seconds = [r["seconds"] for r in BANG]
    rows = []
    for name, pick in BANG_CONFIGS.items():
        cases = [(r["truth"], pick(r)) for r in BANG]
        values = metrics(cases)
        complete = name.startswith("4.")
        withheld_correct = sum(1 for r in BANG if r["agent_status"] == "needs_review"
                               and r["candidate"] and r["candidate"] == r["truth"]) if complete else 0
        rows.append({
            "configuration": name,
            "cohort": "Bangladesh 200 (fully external, 100 Normal + 100 Pneumonia)",
            "input_validity_checking": "yes, single-frame PNG or JPEG",
            "extra_analysis": "yes, on every disagreement" if complete else "no",
            "safety_handling": "input validity, contrast, non-finite score guards" if complete else "no",
            **values,
            "incorrect_acceptance_rate": rate(values["incorrect"], values["images"]),
            "incorrect_acceptance_definition": "answered and wrong, divided by all images",
            "incorrect_rejection_count": withheld_correct if complete else 0,
            "incorrect_rejection_rate": rate(withheld_correct, values["images"]) if complete else 0,
            "incorrect_rejection_definition": "sent to a human although the class its combined score "
                                              "favoured was the true class, divided by all images",
            "average_inference_seconds": round(statistics.mean(agree_seconds), 2),
            "average_end_to_end_seconds": round(statistics.mean(all_seconds), 2) if complete
                                          else round(statistics.mean(agree_seconds), 2),
            "timing_note": "Measured on the saved Bangladesh run. The inference figure is the mean of the "
                           "171 images that needed no generation. It also includes the legacy safety check, "
                           "which the current agent no longer runs, so the current agent is slightly faster.",
        })
    legacy = metrics([(r["truth"], "Uncertain") for r in BANG])
    rows.append({
        "configuration": "5. Superseded agent with the legacy four-class scope gate (for reference)",
        "cohort": "Bangladesh 200 (fully external, 100 Normal + 100 Pneumonia)",
        "input_validity_checking": "yes", "extra_analysis": "yes, on every disagreement",
        "safety_handling": "legacy four-class scope gate, similarity gate, two-class confidence gate",
        **legacy,
        "incorrect_acceptance_rate": 0.0,
        "incorrect_acceptance_definition": "answered and wrong, divided by all images",
        "incorrect_rejection_count": sum(1 for r in BANG if r["medsiglip"] == r["truth"] or r["medgemma"] == r["truth"]),
        "incorrect_rejection_rate": rate(sum(1 for r in BANG if r["medsiglip"] == r["truth"]
                                             or r["medgemma"] == r["truth"]), 200),
        "incorrect_rejection_definition": "escalated although at least one model had the right class",
        "average_inference_seconds": round(statistics.mean(agree_seconds), 2),
        "average_end_to_end_seconds": round(statistics.mean(all_seconds), 2),
        "timing_note": "This configuration answered nothing, so accuracy among answered cases is undefined. "
                       "Kept for reference only; the scope gate is not part of the current agent.",
    })
    return rows


# ============================================================
# 06. One row per image per configuration
# ============================================================
def build_06():
    rows = []
    for r in OFFLINE:
        rows.append({
            "experiment": "Six offline hybrid configurations",
            "dataset": f'{r["source"]} ({r["phase"]} 64)',
            "image_filename": Path(r["relative_path"]).name,
            "ground_truth": r["label"],
            "medsiglip_classifier_scores": f'Normal={float(r["medsiglip_logit_normal"]):.4f}; '
                                           f'Pneumonia={float(r["medsiglip_logit_pneumonia"]):.4f}; '
                                           f'calibrated_pneumonia={float(r["medsiglip_calibrated_score"]):.4f}',
            "medsiglip_prompt_scores": NOT_AVAILABLE + " (the prompt path is not used in this experiment)",
            "medsiglip_prediction": r["medsiglip_label"],
            "medgemma_scores": f'Normal={float(r["medgemma_logit_normal"]):.4f}; '
                               f'Pneumonia={float(r["medgemma_logit_pneumonia"]):.4f}; '
                               f'calibrated_pneumonia={float(r["medgemma_calibrated_score"]):.4f}',
            "medgemma_prediction": r["medgemma_label"],
            "models_agree": r["model_agreement"],
            "extra_analysis_triggered": "no (this experiment predates the three-step analysis)",
            "extra_analysis_step1_reliability": NOT_AVAILABLE,
            "extra_analysis_step2_combined_score": r["score_pneumonia"],
            "extra_analysis_step3_written_reading": NOT_AVAILABLE,
            "configuration": CONFIG_NAMES[r["configuration"]],
            "hybrid_prediction": r["prediction"],
            "final_classification": r["prediction"],
            "correct": r["correct"],
            "human_review_required": r["abstained"],
            "safety_rejection_reason": r["decision_reason"] or "",
            "inference_time_seconds": NOT_MEASURED,
        })
    for name, pick in BANG_CONFIGS.items():
        complete = name.startswith("4.")
        for r in BANG:
            decision = pick(r)
            triggered = r["extra_analysis"] == "finished"
            rows.append({
                "experiment": "Bangladesh end-to-end agent evaluation",
                "dataset": "Bangladesh, Dhaka Medical College Hospital (200)",
                "image_filename": r["file"],
                "ground_truth": r["truth"],
                "medsiglip_classifier_scores": r["medsiglip_logits"] +
                                               f'; calibrated_pneumonia={r["medsiglip_calibrated_pneumonia"]:.4f}',
                "medsiglip_prompt_scores": NOT_AVAILABLE + " (the prompt path is not used by the agent)",
                "medsiglip_prediction": r["medsiglip"],
                "medgemma_scores": r["medgemma_logits"] +
                                   f'; calibrated_pneumonia={r["medgemma_calibrated_pneumonia"]:.4f}',
                "medgemma_prediction": r["medgemma"],
                "models_agree": r["medsiglip"] == r["medgemma"],
                "extra_analysis_triggered": (triggered if complete else "not used by this configuration"),
                "extra_analysis_step1_reliability": ("validation precision used for both chosen classes"
                                                     if complete and triggered else "not triggered"),
                "extra_analysis_step2_combined_score": r["combined_pneumonia_score"],
                "extra_analysis_step3_written_reading": (r["analysis_label"] or "no clear class stated")
                                                        if complete and triggered else "not triggered",
                "configuration": name,
                "hybrid_prediction": r["candidate"] if complete and triggered else decision,
                "final_classification": decision,
                "correct": (decision == r["truth"]) if decision in ("Normal", "Pneumonia") else "",
                "human_review_required": (r["agent_status"] == "needs_review") if complete else False,
                "safety_rejection_reason": (r["reasons"] if complete else
                                            f'legacy run recorded: {r["legacy_safety_reason"]}'),
                "inference_time_seconds": r["seconds"],
            })
    return rows


# ============================================================
# 07. Master comparison
# ============================================================
def build_07(table01, table05):
    rows = []
    for r in table01:
        if r["dataset_scope"] != "Overall":
            continue
        rows.append({
            "question": "Q1 Does the hybrid beat the single models?",
            "cohort": r["cohort"], "dataset": "Guangzhou + NIH held out",
            "configuration": r["configuration"], "images": r["images"], "answered": r["answered"],
            "coverage": r["coverage"], "accuracy_answered": r["accuracy_answered"],
            "correct_fraction_all_images": r["correct_fraction_all_images"],
            "sensitivity": r["recall_sensitivity"], "specificity": r["specificity"],
            "f1": r["f1"], "roc_auc": "", "evidence": "research/05_hybrid_model/",
        })
    for r in table05:
        rows.append({
            "question": "Q5 Complete agent end to end",
            "cohort": r["cohort"], "dataset": "Bangladesh 200 (external)",
            "configuration": r["configuration"], "images": r["images"], "answered": r["answered"],
            "coverage": r["coverage"], "accuracy_answered": r["accuracy_answered"],
            "correct_fraction_all_images": r["correct_fraction_all_images"],
            "sensitivity": r["recall_sensitivity"], "specificity": r["specificity"],
            "f1": r["f1"], "roc_auc": "", "evidence": "research/08_final_test_bangladesh/final_rules/",
        })
    corrected = [r for r in read_csv(PROJECT / "research/03_medsiglip_model/results.csv")
                 if r["probe"] == "multisource" and r["arm"] == "probe only"]
    for r in corrected:
        rows.append({
            "question": "Q4 Does it generalise to other hospitals?",
            "cohort": r["test_set"], "dataset": r["test_set"],
            "configuration": "MedSigLIP corrected multisource probe", "images": r["n"],
            "answered": r["n"], "coverage": 1.0, "accuracy_answered": r["accuracy"],
            "correct_fraction_all_images": r["accuracy"], "sensitivity": r["pneumonia_recall"],
            "specificity": r["normal_specificity"], "f1": r["f1"], "roc_auc": r["roc_auc"],
            "evidence": "research/03_medsiglip_model/results.csv",
        })
    chex = json.loads((PROJECT / "research/06_chexpert_check/chexpert_test/metrics.json").read_text())
    rows.append({
        "question": "Q4 Does it generalise to other hospitals?",
        "cohort": "CheXpert 100", "dataset": "CheXpert (Stanford)",
        "configuration": "MedSigLIP corrected multisource probe", "images": chex["n"],
        "answered": chex["n"], "coverage": 1.0, "accuracy_answered": chex["accuracy"],
        "correct_fraction_all_images": chex["accuracy"], "sensitivity": chex["sensitivity_recall"],
        "specificity": chex["specificity"], "f1": chex["f1"], "roc_auc": chex["roc_auc"],
        "evidence": "research/06_chexpert_check/chexpert_test/metrics.json",
    })
    return rows


# ============================================================
if __name__ == "__main__":
    table01 = build_01()
    table05 = build_05()
    write_csv("01_hybrid_evaluation.csv", table01)
    write_csv("02_model_collaboration.csv", build_02())
    write_csv("03_agent_reliability.csv", build_03())
    write_csv("04_external_generalization.csv", build_04())
    write_csv("05_end_to_end_evaluation.csv", table05)
    write_csv("06_individual_predictions.csv", build_06())
    write_csv("07_master_comparison.csv", build_07(table01, table05))
    (OUT / "bangladesh_agent_detail.csv").write_text("")
    write_csv("bangladesh_agent_detail.csv",
              [{k: v for k, v in r.items() if k != "analysis_text"} for r in BANG])
    print("done")
