"""Replay legacy class-scope scores without changing any live decisions."""

from collections import Counter
import csv
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from backend import conditional_review as review, config, predict, xray_check as safety
from backend.clean_image import clean_xray

OUT = Path(__file__).resolve().parent
ROOT = config.PROJECT_ROOT
LABELS = ("Normal", "Pneumonia")
VARIANTS = ("two_cleans", "one_clean", "grayscale_only", "publisher_border_removed", "binary_prep")


def csv_rows(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def fixed_cohorts():
    """Keep comparisons tied to the original test files and saved earlier cohorts."""
    base = ROOT / "research" / "08_final_test_bangladesh" / "first_run"
    with (base / "bangladesh_pipeline_results.jsonl").open() as file:
        all_bangladesh = [json.loads(line) for line in file]
    bangladesh = [(Path(r["path"]), r["reference_label"], r["pipeline"]) for r in all_bangladesh
                  if r["pipeline"].get("reliability_check", {}).get("models_agree")]
    assert len(bangladesh) == 171
    earlier_hybrid = csv_rows(ROOT / "research/05_hybrid_model/independent_test_scores.csv")
    external = ROOT / "data" / "external"
    iu = external / "IU_Indiana"
    nih = external / "NIH"
    chexpert = ROOT.parent / "Chest_X-ray_CheXpert_Unseen"
    old_iu = csv_rows(ROOT / "research/01_old_experiment/indiana_pipeline_test/pipeline_results.csv")
    cohorts = {
        "Bangladesh agreements": bangladesh,
        "IU Indiana earlier 40": [(iu / r["ground_truth"] / r["filename"], r["ground_truth"], r) for r in old_iu],
        "Corrected hybrid test Guangzhou": [(Path(r["path"]), r["label"], r) for r in earlier_hybrid if r["source"] == "Guangzhou"],
        "Corrected hybrid test NIH": [(Path(r["path"]), r["label"], r) for r in earlier_hybrid if r["source"] == "NIH"],
        "CheXpert earlier 100": [(chexpert / r["relative_path"], r["label"], {}) for r in csv_rows(chexpert / "labels.csv")],
        "External NIH earlier 200": [(nih / r["class"] / (r["image_id"] + ".png"), r["class"], {}) for r in csv_rows(nih / "manifest.csv")],
        "Original safety test sample": [
            (p, label, {}) for label in config.CLASS_NAMES for p in sorted((config.TEST_DIR / label).iterdir())[:10]
        ],
    }
    assert all(path.is_file() for cases in cohorts.values() for path, _, _ in cases)
    assert len({path for cases in cohorts.values() for path, _, _ in cases}) >= 500
    return cohorts


def image_views(path, extra):
    with Image.open(path) as image:
        original = image.convert("RGB")
    once = clean_xray(original)
    twice = clean_xray(once)
    info = {
        "file": str(path), "filename": path.name,
        "original_size": f"{original.width}x{original.height}",
        "cleaned_once_size": f"{once.width}x{once.height}",
        "cleaned_twice_size": f"{twice.width}x{twice.height}",
        "second_clean_changed": once.size != twice.size or once.tobytes() != twice.tobytes(),
    }
    views = {"two_cleans": twice}
    if extra:
        if original.size != (1280, 720):
            raise ValueError(f"Unexpected Bangladesh archive dimensions: {path}")
        views.update({
            "one_clean": once, "grayscale_only": original.convert("L").convert("RGB"),
            "publisher_border_removed": original.crop((160, 0, 1120, 720)),
            "binary_prep": review.prepare_image(original),
        })
    return info, views


@torch.inference_mode()
def encode(checker, pictures):
    model = checker["model"]
    inputs = checker["processor"](images=pictures, return_tensors="pt").to(model.device, checker["number_type"])
    output = model.get_image_features(**inputs).pooler_output.float().cpu()
    return torch.nn.functional.normalize(output, dim=1)


@torch.inference_mode()
def score(checker, feature):
    logits = {}
    scores = {}
    for name in ("four", "two"):
        probe = checker[name]
        z = probe["probe"]((feature - probe["mean"]) / probe["std"])[0]
        logits[name] = dict(zip(probe["classes"], z.tolist(), strict=True))
        scores[name] = dict(zip(probe["classes"], z.sigmoid().tolist(), strict=True))
    top_four = max(scores["four"], key=scores["four"].get)
    top_two = max(scores["two"], key=scores["two"].get)
    similarity = float((feature @ checker["averages"].T).max())
    decision = safety.decide(similarity, scores["four"], scores["two"])
    four_keys = checker["four"]["classes"]
    softmax = dict(zip(four_keys, torch.tensor(list(logits["four"].values())).softmax(0).tolist(), strict=True))
    sum_outside = sum(values for name, values in scores["four"].items() if name not in LABELS)
    softmax_outside = sum(values for name, values in softmax.items() if name not in LABELS)
    return {
        "top_four_class": top_four, "xray_similarity": similarity,
        "scope_score": sum_outside, "score_gate_failed": sum_outside >= config.OUT_OF_SCOPE_LIMIT,
        "outside_class_ranks_first": top_four not in LABELS,
        "scope_condition_failed": top_four not in LABELS or sum_outside >= config.OUT_OF_SCOPE_LIMIT,
        "legacy_safety_reason": decision["reason"],
        "legacy_two_label": top_two, "legacy_two_score": scores["two"][top_two],
        **{f"logit_{label}": logits["four"][label] for label in four_keys},
        **{f"sigmoid_{label}": scores["four"][label] for label in four_keys},
        "softmax_outside_same_logits": softmax_outside,
        "softmax_scope_failed_same_cutoff": top_four not in LABELS or softmax_outside >= config.OUT_OF_SCOPE_LIMIT,
    }


def assess(checker, cohorts):
    table, features = [], {}
    for cohort, cases in cohorts.items():
        bangladesh = cohort == "Bangladesh agreements"
        vectors = []
        for start in range(0, len(cases), 16):
            group = cases[start:start + 16]
            prepared = [image_views(path, bangladesh) for path, _, _ in group]
            baseline = encode(checker, [v["two_cleans"] for _, v in prepared])
            alternatives = {}
            if bangladesh:
                for name in VARIANTS[1:]:
                    if name == "one_clean" and not any(info["second_clean_changed"] for info, _ in prepared):
                        alternatives[name] = baseline
                    else:
                        alternatives[name] = encode(checker, [v[name] for _, v in prepared])
            for i, ((path, label, reference), (info, _)) in enumerate(zip(group, prepared, strict=True)):
                feature = baseline[i:i + 1]
                observed = score(checker, feature)
                saved = reference.get("safety_check", reference) if bangladesh or cohort == "IU Indiana earlier 40" else {}
                if saved.get("out_of_scope_score") not in (None, ""):
                    difference = abs(observed["scope_score"] - float(saved["out_of_scope_score"]))
                    reason = saved.get("reason", saved.get("safety_rejection_reason") or "all_checks_passed")
                    if difference > 0.002 or observed["legacy_safety_reason"] != reason:
                        # Exact singleton replay keeps the saved route as the audit anchor.
                        feature = encode(checker, [prepared[i][1]["two_cleans"]])
                        observed = score(checker, feature)
                        difference = abs(observed["scope_score"] - float(saved["out_of_scope_score"]))
                    if bangladesh and (difference > 0.002 or observed["legacy_safety_reason"] != reason):
                        raise ValueError(f"Saved Bangladesh score or reason did not reproduce for {path.name}")
                agree = reference.get("predictions", {}).get("MedSigLIP", {}).get("label", "")
                if not agree and reference.get("medsiglip_label") == reference.get("medgemma_label"):
                    agree = reference.get("medsiglip_label", "")
                policy_check = reference.get("reliability_check", {}).get("policy_check", "")
                row = {"cohort": cohort, "reference_label": label, "variant": "two_cleans", **info,
                       "agreement_label": agree, "saved_hybrid_policy_check": policy_check,
                       "saved_scope_score": saved.get("out_of_scope_score", "")}
                table.append({**row, **observed})
                vectors.append(feature.numpy()[0])
                for name, array in alternatives.items():
                    alt = observed if array is baseline else score(checker, array[i:i + 1])
                    table.append({**row, "variant": name, **alt})
        features[cohort] = np.stack(vectors)
        print(f"{cohort}: {len(cases)} checked", flush=True)
    return table, features


def sha(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def main():
    source = ROOT / "research/08_final_test_bangladesh/first_run/bangladesh_pipeline_results.jsonl"
    before = sha(source)
    cohorts = fixed_cohorts()
    checker = safety.load_checker()
    rows, features = assess(checker, cohorts)
    assert sha(source) == before
    with (OUT / "scope_scores.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    old = torch.load(predict.PROBE_4_CLASSES, map_location="cpu", weights_only=True)
    backup = ROOT / "research/01_old_experiment/medsiglip_first_runs/checkpoints/probe_medsiglip-448_SOFTMAX_backup.pth"
    backup_state = torch.load(backup, map_location="cpu", weights_only=True)
    same_weights_as_backup = all(torch.equal(t, backup_state["weights"][key]) for key, t in old["weights"].items())
    np.savez_compressed(
        OUT / "scope_features.npz", **features,
        effective_four_weights=(old["weights"]["weight"] / old["std"]).numpy(),
    )
    (OUT / "provenance.json").write_text(json.dumps({
        "old_four_class_checkpoint": str(predict.PROBE_4_CLASSES.relative_to(ROOT)),
        "old_four_class_sha256": sha(predict.PROBE_4_CLASSES),
        "old_four_class_contains_activation": "activation" in old,
        "same_weight_tensors_as_named_softmax_backup": same_weights_as_backup,
        "same_scaler_tensors_as_named_softmax_backup": all(torch.equal(old[key], backup_state[key]) for key in ("mean", "std")),
        "new_binary_checkpoint": str(review.CHECKPOINTS["MedSigLIP"].relative_to(ROOT)),
        "scope_threshold": config.OUT_OF_SCOPE_LIMIT, "downstream_score_threshold": config.CONFIDENCE_LIMIT,
        "similarity_threshold": config.XRAY_SIMILARITY_LIMIT, "bangladesh_results_sha256": before,
        "device": config.DEVICE,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
