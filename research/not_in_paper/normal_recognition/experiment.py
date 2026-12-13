"""Test Normal recall with frozen heads and a validation-selected research rule."""

from collections import Counter
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score
import torch
from torch.nn.functional import normalize

from backend import conditional_review as review, config
from backend.predict import load_classifier
from frontend.prompt_classifiers import load_medgemma_classifier
from backend.research_code import hybrid_controller
calibrate = hybrid_controller().calibrate
from training.train_medgemma import file_sha256

OUT = Path(__file__).resolve().parent
ROOT = config.PROJECT_ROOT
VIEWS = ("existing", "publisher_crop")
SCORES = ("medsiglip_margin", "medgemma_margin", "equal_calibrated")
BATCH = 2
LABELS = ("Normal", "Pneumonia")


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def save_csv(path, rows):
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def save_json(name, data):
    (OUT / name).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def prepare(path, view):
    """Change side padding only and then run the existing binary image preparation."""
    with Image.open(path) as source:
        original = source.convert("RGB")
    if view == "publisher_crop":
        if original.size != (1280, 720):
            raise ValueError("The publisher crop requires its 1280 by 720 export.")
        for dark_strip in (original.crop((0, 0, 160, 720)), original.crop((1120, 0, 1280, 720))):
            if dark_strip.getbbox():
                raise ValueError(f"The publisher's padding is not black in {path}.")
        original = original.crop((160, 0, 1120, 720))
    return review.prepare_image(original)


@torch.inference_mode()
def margins(images, siglip, gemma, heads):
    """Reuse both heads and image-embedding computations without their review gates."""
    s_head, g_head, mean, std = heads
    s_model, s_processor = siglip["model"], siglip["processor"]
    batch = s_processor(images=images, return_tensors="pt").to(s_model.device, siglip["number_type"])
    s_features = normalize(s_model.get_image_features(**batch).pooler_output.float().cpu(), dim=1)
    s = s_head((s_features - mean) / std)

    _, g_encoder, g_processor, g_device, _ = gemma
    pixels = g_processor(images=images, do_pan_and_scan=False, return_tensors="pt")["pixel_values"]
    tokens = g_encoder(pixel_values=pixels.to(g_device)).last_hidden_state
    g = g_head(normalize(tokens.float().mean(dim=1).cpu(), dim=1))
    return (s[:, 1] - s[:, 0]).numpy(), (g[:, 1] - g[:, 0]).numpy()


def score_images(rows, view, models, policy):
    """Save one score row per image, with a check against each single-image path."""
    phase = rows[0]["phase"]
    path = OUT / f"{phase}_{view}_scores.csv"
    if path.is_file():
        scores = read_csv(path)
        assert [row["sha256"] for row in scores] == [row["sha256"] for row in rows]
        return scores

    start = perf_counter()
    scored = []
    for offset in range(0, len(rows), BATCH):
        part = rows[offset:offset+BATCH]
        images = [prepare(r["path"], view) for r in part]
        s, g = margins(images, *models)
        if offset == 0:
            for index, image in enumerate(images):
                old_s = review.classify_siglip(image, models[0], models[2])
                old_g = review.classify_gemma(image, models[1], models[2])
                expected = (old_s[1] - old_s[0], old_g[1] - old_g[0])
                if not np.allclose((s[index], g[index]), expected, atol=0.005):
                    raise ValueError(f"Batched and individual inference disagree on {phase} {view}.")
        expected_count = len(part)
        assert s.shape == g.shape == (expected_count,) and np.isfinite([s, g]).all()
        blended = (calibrate(s, policy["calibration"][0]) + calibrate(g, policy["calibration"][1])) / 2
        for row, siglip, gemma, equal in zip(part, s, g, blended, strict=True):
            scored.append({**row, "view": view, "medsiglip_margin": float(siglip),
                           "medgemma_margin": float(gemma), "equal_calibrated": float(equal)})
        if len(scored) % 10 == 0 or len(scored) == len(rows):
            print(f"{phase} {view}: {len(scored)}/{len(rows)} scored in {perf_counter() - start:.1f}s", flush=True)
    save_csv(path, scored)
    return scored


def arrays(rows, method):
    return (np.array([r["reference_label"] == LABELS[1] for r in rows]),
            np.array([float(r[method]) for r in rows]))


def measure(truth, scores, cutoff, native=False):
    predicted = scores > cutoff if native else scores >= cutoff
    tn, fp = int((~truth & ~predicted).sum()), int((~truth & predicted).sum())
    fn, tp = int((truth & ~predicted).sum()), int((truth & predicted).sum())
    specificity, sensitivity = tn / (tn + fp), tp / (tp + fn)
    return {
        "normal_correct": tn, "normal_called_pneumonia": fp, "pneumonia_missed": fn, "pneumonia_caught": tp,
        "specificity": specificity, "sensitivity": sensitivity, "balanced_accuracy": (specificity + sensitivity) / 2,
        "accuracy": (tn + tp) / len(truth), "roc_auc": float(roc_auc_score(truth, scores)),
    }, predicted


def choose_rule(validation):
    """Find a cutoff using validation only, keeping at least 43 of 50 Pneumonia cases."""
    baselines = {}
    for method in SCORES[:2]:
        truth, values = arrays(validation["existing"], method)
        baselines[method] = measure(truth, values, 0, native=True)[0]
    reference = max(baselines, key=lambda method: (
        baselines[method]["pneumonia_caught"], baselines[method]["specificity"],
    ))
    floor = max(43, baselines[reference]["pneumonia_caught"] - 2)
    candidates = []
    for view in VIEWS:
        for method in SCORES:
            truth, values = arrays(validation[view], method)
            # The highest cutoff that keeps the required number of Pneumonia examples.
            cutoff = float(np.sort(values[truth])[-floor])
            summary, _ = measure(truth, values, cutoff)
            assert summary["pneumonia_caught"] >= floor
            candidates.append({"view": view, "score": method, "cutoff": cutoff, **summary})
    rule = max(candidates, key=lambda row: (row["normal_correct"], row["pneumonia_caught"]))
    return {"rule": rule, "reference_native_model": reference, "validation_sensitivity_floor_cases": floor,
            "validation_native_baselines": baselines, "validation_candidates": candidates}


def describe_scores(rows):
    """Compare the Pneumonia scores on correctly named and misclassified Normal images."""
    normal = [r for r in rows if r["reference_label"] == LABELS[0]]
    results = {}
    for key in SCORES[:2]:
        right = [float(r[key]) for r in normal if float(r[key]) <= 0]
        wrong = [float(r[key]) for r in normal if float(r[key]) > 0]
        results[key] = {
            "normal_correct": len(right), "normal_wrong": len(wrong),
            "median_pneumonia_margin_correct_normals": float(np.median(right)) if right else None,
            "median_pneumonia_margin_wrong_normals": float(np.median(wrong)) if wrong else None,
        }
    return results


def evaluate(holdout, selection):
    rule = selection["rule"]
    truth, values = arrays(holdout[rule["view"]], rule["score"])
    candidate, prediction = measure(truth, values, rule["cutoff"])
    baselines, native = {}, {}
    for method in SCORES[:2]:
        truth, values = arrays(holdout["existing"], method)
        baselines[method], native[method] = measure(truth, values, 0, native=True)
    ref = selection["reference_native_model"]
    checks = {key: candidate[key] - baselines[ref][key] for key in ("normal_correct", "pneumonia_caught")}
    details = [
        {**r, "selected_rule_prediction": LABELS[int(p)], "medsiglip_native": LABELS[int(s)],
         "medgemma_native": LABELS[int(g)]}
        for r, p, s, g in zip(holdout[rule["view"]], prediction, *native.values(), strict=True)
    ]
    save_csv(OUT / "holdout_predictions.csv", details)
    save_json("results.json", {
        **selection, "holdout_baselines": baselines, "holdout_selected_rule": candidate,
        "holdout_vs_validation_reference": checks,
        "normal_score_comparison": describe_scores(holdout["existing"]),
        "holdout_meets_validation_target": candidate["pneumonia_caught"] >= selection["validation_sensitivity_floor_cases"],
        "holdout_meets_relative_sensitivity_guard": checks["pneumonia_caught"] >= -2,
    })
    print("Holdout results:", baselines, candidate, flush=True)


def main():
    path = OUT / "selected_images.csv"
    rows = read_csv(path)
    for row in rows:
        if file_sha256(Path(row["path"])) != row["sha256"]:
            raise ValueError("A selected image has changed.")
    assert len({row["group_id"] for row in rows}) == 200
    assert Counter((row["phase"], row["reference_label"]) for row in rows) == {
        (phase, label): 50 for phase in ("validation", "holdout") for label in LABELS
    }
    identity = {str(p): file_sha256(p) for p in [
        path, *review.CHECKPOINTS.values(), review.EVALUATION / "controller_validation_policy.json",
        Path(review.__file__), ROOT / "backend/xray_check.py", ROOT / "backend/config.py",
        ROOT / "research/08_final_test_bangladesh/first_run/bangladesh_pipeline_results.jsonl",
    ]}
    identity_file = OUT / "identity.json"
    if identity_file.exists() and json.loads(identity_file.read_text()) != identity:
        raise ValueError("Sample, checkpoints, or saved policy changed.")
    if not identity_file.exists():
        save_json("identity.json", identity)
    if (OUT / "results.json").exists():
        raise FileExistsError("This experiment already completed.")

    policy, _ = review.load_reference()
    models = (load_classifier(review.CHECKPOINTS["MedSigLIP"]), load_medgemma_classifier(), review.load_heads())
    val_rows = [r for r in rows if r["phase"] == "validation"]
    validation = {view: score_images(val_rows, view, models, policy) for view in VIEWS}
    selected = choose_rule(validation)
    save_json("validation_rule.json", selected)
    print("Locked before holdout:", selected["rule"], flush=True)
    test_rows = [r for r in rows if r["phase"] == "holdout"]
    needed = dict.fromkeys((VIEWS[0], selected["rule"]["view"]))
    holdout = {view: score_images(test_rows, view, models, policy) for view in needed}
    evaluate(holdout, selected)
    assert identity == {name: file_sha256(Path(name)) for name in identity}


if __name__ == "__main__":
    main()
