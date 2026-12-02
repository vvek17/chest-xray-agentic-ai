"""Diagnostics for a disagreement, separate from the live decision rules."""

import csv
import hashlib
import json

from PIL import Image, ImageDraw, ImageStat
import streamlit as st
import torch

from backend import config
from backend.xray_check import decide
from frontend import prompt_classifiers


@st.cache_data
def nih_reference_labels():
    """Use the saved NIH reference label only when the uploaded bytes match."""
    directory = config.PROJECT_ROOT / "data/external"
    manifest = directory / "NIH/manifest.csv"
    plan = directory / "NIH_development/manifests/split_plan.json"
    try:
        protocol = json.loads(plan.read_text())["protocol"]
        content = manifest.read_bytes()
        if hashlib.sha256(content).hexdigest() != protocol["protected_original_manifest_sha256"]:
            return {}
        hashes = protocol["protected_test_images"]
        return {
            hashes[row["image_id"]]: row["class"]
            for row in csv.DictReader(content.decode("utf-8").splitlines())
            if row["image_id"] in hashes
        }
    except (OSError, ValueError, KeyError):
        return {}


def safety_rows(inputs, result):
    """Report the existing safety gates in the order the decision evaluates them."""
    similarity, four, two = inputs
    scope_score = sum(score for label, score in four.items() if label not in config.SUPPORTED_LABELS)
    top_four = max(four, key=four.get)
    top_two = max(two, key=two.get)
    gates = (
        ("X-ray similarity", similarity, f"≥ {config.XRAY_SIMILARITY_LIMIT:.2f}", "",
         "not_chest_xray"),
        ("Class scope", scope_score, f"< {config.OUT_OF_SCOPE_LIMIT:.2f}",
         f"Top four-class label is {top_four}. It must be Normal or Pneumonia.", "outside_supported_labels"),
        ("Two-class score", two[top_two], f"≥ {config.CONFIDENCE_LIMIT:.2f}",
         f"Top two-class label is {top_two}. It must be Normal or Pneumonia.", "low_confidence"),
    )
    rows = []
    reached = True
    for name, score, threshold, note, reason in gates:
        failed = reached and result["reason"] == reason
        rows.append({
            "Check": name, "Score": round(score, 6), "Threshold": threshold,
            "Status": "Failed" if failed else "Passed" if reached else "Not reached", "Rule": note,
        })
        if failed:
            reached = False
    return rows


@torch.inference_mode()
def occlusion_map(classifier, cleaned, prompt, descriptions, target, original_score, update):
    """Measure how masking each image region changes MedSigLIP's chosen class score."""
    grid = 4
    # Keep the image geometry fixed so masking cannot change the border crop.
    baseline = tuple(round(value) for value in ImageStat.Stat(cleaned).mean)
    width, height = cleaned.size
    if min(width, height) < grid:
        raise ValueError("The preprocessed image is too small for a 4 × 4 region map.")
    patches, boxes = [], []
    for row in range(grid):
        for column in range(grid):
            x0, x1 = column * width // grid, (column + 1) * width // grid
            y0, y1 = row * height // grid, (row + 1) * height // grid
            box = (x0, y0, x1 - 1, y1 - 1)
            masked = cleaned.copy()
            ImageDraw.Draw(masked).rectangle(box, fill=baseline)
            patches.append(masked)
            boxes.append(box)

    text_features = prompt_classifiers.medsiglip_text_features(classifier, prompt, descriptions)
    index = classifier["classes"].index(target)
    changes = []
    for start in range(0, len(patches), 4):
        image_features = prompt_classifiers.medsiglip_image_features(
            classifier, patches[start:start + 4], normalize_on_cpu=True
        )
        _, probe, _, text = prompt_classifiers.medsiglip_scores(classifier, image_features, text_features)
        scores = ((probe + text) / 2)[:, index]
        if not torch.isfinite(scores).all():
            raise ValueError("MedSigLIP returned invalid scores for a masked image.")
        changes.extend(original_score - score for score in scores.tolist())
        update(len(changes) / len(patches))

    overlay = Image.new("RGBA", cleaned.size)
    draw = ImageDraw.Draw(overlay)
    scale = max(map(abs, changes), default=0) or 1
    for box, change in zip(boxes, changes):
        color = (232, 72, 38) if change > 0 else (50, 132, 220)
        draw.rectangle(box, fill=color + (round(145 * abs(change) / scale),))
    return Image.alpha_composite(cleaned.convert("RGBA"), overlay).convert("RGB"), changes


def show_disagreement(case, agreement, run_checks, load_classifier, prompt, descriptions):
    siglip = case["models"]["MedSigLIP"]
    gemma = case["models"]["MedGemma"]
    with st.container(border=True, key="disagreement_analysis"):
        st.subheader("Model Disagreement Analysis")
        st.write(f'**MedSigLIP:** {siglip["label"]} · **MedGemma:** {gemma["label"]}')

        with st.expander("MedSigLIP raw scores", expanded=True):
            rows = [
                {"Class": label, "Probe logit": scores["probe_logit"], "Probe score": scores["probe_softmax"],
                 "Image–text similarity": scores["text_similarity"], "Prompt score": scores["prompt_softmax"],
                 "Final score": scores["combined_score"]}
                for label, scores in siglip.get("raw_scores", {}).items()
            ]
            if rows:
                st.dataframe(rows, hide_index=True)
                st.caption("The final score averages the probe and prompt scores. These scores are uncalibrated.")

        with st.expander("MedGemma raw output and classification"):
            st.write(f'**Class selected by highest score:** {gemma["label"]}')
            st.json(gemma.get("raw_response", {"softmax_scores": gemma["scores"]}))
            st.caption("This checkpoint is an image classifier. Its complete output is numeric, so there is no text response to parse.")
            st.write("**Reported radiographic findings**")
            if gemma["findings"]:
                st.write(gemma["findings"])
            else:
                st.write("Unavailable. The active classifier produces class scores only.")

        with st.expander("Safety checks and thresholds"):
            st.caption("Diagnostics for the standalone models only. These older thresholds do not "
                       "take part in the hybrid decision on the Analyze X-ray tab.")
            if "checks" not in case and st.button("Run safety checks", key="disagreement_safety"):
                try:
                    with st.spinner("Checking the image"):
                        run_checks(case)
                        case["checks"] = decide(*case["safety_inputs"])
                except (OSError, RuntimeError, ValueError) as error:
                    st.error(f"Safety checks could not finish. {error}")
            if "safety_inputs" in case and "checks" in case:
                st.dataframe(safety_rows(case["safety_inputs"], case["checks"]), hide_index=True)
                st.write(case["checks"]["message"])
            else:
                st.caption("Run the checks here to see the actual scores.")

        with st.expander("What we can verify", expanded=True):
            if agreement == "different_scope":
                st.write(f'**Scope:** {siglip["label"]} is outside MedGemma’s Normal and Pneumonia label set.')
            else:
                st.write("**Scope:** Both selected labels are available to both models.")
            st.write("**Preprocessing:** MedSigLIP converts the image to grayscale and trims plain borders. "
                     "MedGemma reads the uploaded image in RGB. This verifies a difference in input handling.")
            st.write("**Answer parsing:** Both labels come from numeric scores. There is no generated text parser on this path.")
            st.write("**Possible causes:** Preprocessing or a dataset shift could affect the result. "
                     "A single upload cannot establish a dataset shift or isolate the cause.")
            reference = nih_reference_labels().get(case.get("sha256"))
            if reference:
                matching = [name for name, result in case["models"].items()
                            if result["label"].casefold() == reference.casefold()]
                names = " and ".join(matching) if matching else "Neither model"
                st.write(f"**Benchmark label:** {reference} (exact match to a saved NIH image). "
                         f"**Matched the label:** {names}.")
            else:
                st.write("**Prediction error:** A verified reference label is needed to tell whether either model was wrong.")

        with st.expander("MedSigLIP region influence"):
            st.caption("Masking one region at a time tests how much that region changes the selected class score.")
            if st.button("Generate region map", key="disagreement_regions"):
                try:
                    progress = st.progress(0, text="Scoring masked X-rays")
                    case["region_map"] = occlusion_map(
                        load_classifier(), case["cleaned"], prompt, descriptions, siglip["label"],
                        siglip["scores"][siglip["label"]], progress.progress,
                    )
                    progress.empty()
                except (OSError, RuntimeError, ValueError) as error:
                    st.error(f"Region map unavailable. {error}")
            if "region_map" in case:
                overlay, changes = case["region_map"]
                st.image(overlay, caption=f'MedSigLIP score change for {siglip["label"]}', width="stretch")
                st.caption("Red means masking lowered the score. Blue means masking raised it. "
                           "Brightness shows the size of the change within this image. The map shows score sensitivity.")
                st.dataframe([
                    {"Row": i // 4 + 1, "Column": i % 4 + 1, "Score drop": round(change, 6)}
                    for i, change in enumerate(changes)
                ], hide_index=True)
