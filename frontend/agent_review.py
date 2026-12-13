"""Streamlit upload and results for the evaluated conditional hybrid."""

import hashlib
import io
import logging
import sqlite3
from uuid import uuid4
import warnings

from PIL import Image
import streamlit as st

from backend import conditional_review as review
from backend import review_storage

DATABASE = review.ROOT / "app_data/conditional_review/review_sessions.sqlite3"
LOGGER = logging.getLogger(__name__)
ROUTES = {
    "skipped": "Both models predicted the same class, so that class is the final answer. "
               "No extra analysis was needed.",
    "finished": "The models predicted different classes, so all three additional analysis steps ran.",
    "failed": "The models predicted different classes and the additional analysis could not finish.",
}


@st.cache_resource
def get_reference_and_heads():
    return review.load_reference(), review.load_heads()


@st.cache_resource
def get_generator():
    return review.load_generator()


def decode_upload(data):
    """Validate the file format and let Pillow's decompression limit bound memory."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        with Image.open(io.BytesIO(data)) as image:
            if image.format not in {"JPEG", "PNG"} or getattr(image, "n_frames", 1) != 1:
                raise ValueError("Upload one PNG or JPEG image.")
            return image.convert("RGB")


def analyze_case(original, get_siglip, get_gemma):
    """Reuse the cached encoders and load the language model only when called."""
    try:
        (policy, validation), heads = get_reference_and_heads()
        classifiers = {
            "MedSigLIP": lambda image: review.classify_siglip(image, get_siglip(), heads),
            "MedGemma": lambda image: review.classify_gemma(image, get_gemma(), heads),
        }

        def generate(image):
            with st.spinner("MedGemma is independently examining the X-ray"):
                return review.generate_analysis(get_generator(), image)

        return review.run_review(original, classifiers, policy, validation, check_safety=None, generate=generate)
    except Exception:
        LOGGER.exception("Conditional review could not be completed")
        return {
            "decision": "Uncertain", "status": "needs_review", "predictions": {},
            "reasons": ["The review workflow could not run. Check the local model and validation files."],
            "additional_analysis_status": "skipped", "additional_analysis": "",
        }


def save_case(case):
    try:
        review_storage.save_ai_run(DATABASE, case["id"], case["sha256"], case["result"])
    except (OSError, sqlite3.Error, ValueError):
        LOGGER.exception("Could not save the original AI record")
        return False
    return True


def show_scores(result):
    if not result["predictions"]:
        return
    st.markdown("**Model predictions and scores**")
    rows, reliability = [], []
    for name, entry in result["predictions"].items():
        for label in review.LABELS[:2]:
            rows.append({
                "Model": name, "Prediction": entry["label"], "Class": label,
                "Raw logit": entry["logits"][label], "Raw score": entry["raw_scores"][label],
                "Calibrated score": entry["calibrated_scores"][label],
            })
        if "validation_reliability" in entry:
            values = entry["validation_reliability"]
            reliability.append({
                "Model": name, "Predicted class": values["class"],
                "Correct calls": values["correct"], "Calls of this class": values["predicted_count"],
                "Correct among calls (precision)": values["precision"],
                "Detected among actual cases (recall)": values["recall"],
            })
    st.dataframe(rows, hide_index=True)
    st.caption("Scores are calibrated on the saved research validation set.")
    if reliability:
        st.markdown("**Class reliability on saved validation data**")
        st.dataframe(reliability, hide_index=True)
    if "reliability_check" in result:
        with st.expander("Reliability and safety checks"):
            st.json(result["reliability_check"])


def show_decisions(result):
    """Show one final answer and the route that produced it."""
    final, outcome = st.columns(2)
    final.metric("Final classification", result["decision"])
    final_outcome = "Answered" if result["status"] == "accepted" else "Human review"
    outcome.metric("Outcome", final_outcome)
    st.caption(ROUTES.get(result["additional_analysis_status"], ""))


def show_resolution(result):
    """Show the one score rule that decides a disagreement."""
    resolution = result.get("disagreement_resolution")
    if not resolution:
        return
    st.markdown("**Final combined score after the extra analysis**")
    cutoff = resolution["cutoff"]
    scores = resolution["weighted_scores"]
    if scores:
        st.dataframe([
            {"Class": label, "Final combined score": score,
             f"Above {cutoff:.0%}": "Yes" if score > cutoff else "No"}
            for label, score in scores.items()
        ], hide_index=True)
    else:
        st.info("The combined score could not be validated for this image.")
    reading = resolution["analysis_label"] or "No clear class stated"
    if resolution["analysis_conflicts"]:
        reading += " (points at the other class)"
    st.caption(f"Extra analysis reading: {reading}. "
               f"A class becomes the final answer when its combined score is above {cutoff:.0%} "
               "and the extra analysis does not point at the other class. "
               "These are model scores, not clinically validated probabilities.")


def show_form(case):
    if "review" in case:
        st.success(f"Reviewer decision saved separately as {case['review']}. It remains unverified.")
        return
    with st.form(f"human_review_{case['id']}"):
        label = st.selectbox("Reviewer decision", review_storage.CHOICES, index=None)
        reasoning = st.text_area("Reviewer reasoning (optional)", max_chars=2000)
        submitted = st.form_submit_button("Submit review")
    if submitted:
        if label is None:
            st.error("Select Normal, Pneumonia or Uncertain before submitting.")
            return
        try:
            review_storage.save_human_review(DATABASE, case["id"], label, reasoning)
        except (OSError, sqlite3.Error, ValueError):
            LOGGER.exception("Could not save reviewer decision")
            st.error("The review could not be saved. The original AI record is still available.")
            return
        case["review"] = label
        st.rerun()


def show_agent_review(get_siglip, get_gemma):
    st.subheader("Hybrid X-ray analysis")
    st.caption("Normal or Pneumonia · MedSigLIP and MedGemma · Research use only")
    left, right = st.columns((1, 1.25))
    with left:
        uploaded = st.file_uploader("Upload a chest X-ray", type=("png", "jpg", "jpeg"), key="agent_review_upload")
        if uploaded is None:
            st.session_state.pop("agent_review_case", None)
            return
        data = uploaded.getvalue()
        digest = hashlib.sha256(data).hexdigest()
        case = st.session_state.get("agent_review_case")
        if case is None or case["sha256"] != digest:
            st.session_state.pop("agent_review_case", None)
            try:
                original = decode_upload(data)
            except (OSError, ValueError, Image.DecompressionBombError, Image.DecompressionBombWarning):
                st.error("This file could not be opened as a single PNG or JPEG. No model was run.")
                return
            case = {"sha256": digest, "original": original, "id": uuid4().hex}
            st.session_state.agent_review_case = case
        st.image(case["original"], caption="Original chest X-ray", width="stretch")
        if "result" not in case and st.button("Analyze X-ray", key="run_agent_review", type="primary"):
            with st.spinner("Scoring the X-ray with both saved classifiers"):
                case["result"] = analyze_case(case["original"], get_siglip, get_gemma)
            case["saved"] = save_case(case)

    if "result" not in case:
        return
    result = case["result"]
    with right:
        show_decisions(result)
        for message in result["reasons"]:
            st.warning(message)
        analysis_status = result["additional_analysis_status"]
        if analysis_status == "skipped":
            show_scores(result)
        else:
            with st.container(border=True):
                st.subheader("Model Disagreement Analysis")
                st.caption("The review includes model reliability and additional MedGemma analysis.")
                show_scores(result)
                st.markdown("**Additional MedGemma analysis**")
                if analysis_status == "finished":
                    st.text(result["additional_analysis"])
                    st.caption("Generated observations for review. They are unverified.")
                else:
                    st.info("Additional analysis is unavailable for this case.")
                show_resolution(result)
        if not case["saved"]:
            st.error("The AI record could not be saved.")
            if st.button("Retry saving AI record", key="retry_ai_record") and save_case(case):
                case["saved"] = True
                st.rerun()
        elif result["status"] == "needs_review":
            st.markdown("**Human review**")
            st.caption("Your decision is saved separately from the AI output and is treated as unverified feedback.")
            show_form(case)
