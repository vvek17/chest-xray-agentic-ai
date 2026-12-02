"""Streamlit research dashboard for chest X-ray analysis."""

import hashlib
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st
from PIL import Image, UnidentifiedImageError

from backend.clean_image import clean_xray
from backend.xray_check import load_checker, photo_to_numbers, use_probe
from frontend import prompt_classifiers
from frontend.agent_review import show_agent_review
from frontend.disagreement import show_disagreement
from frontend.evaluation import show_evaluation


MODELS = ("MedSigLIP", "MedGemma")
PROMPT_OPTIONS = {
    "shared": "MedSigLIP · Editable guidance",
    "class_descriptions": "MedSigLIP · Four class descriptions",
}


@st.cache_resource
def get_checker():
    """Share one MedSigLIP backbone between the prompt and safety paths."""
    return load_checker()


@st.cache_resource
def get_prompt_medgemma():
    return prompt_classifiers.load_medgemma_classifier()


def read_upload(uploaded):
    """Keep just the latest decoded image and its results in this session."""
    data = uploaded.getvalue()
    image_key = hashlib.sha256(data).hexdigest()
    if st.session_state.get("upload_key") != image_key:
        with Image.open(io.BytesIO(data)) as image:
            original = image.convert("RGB")
        st.session_state.upload_key = image_key
        st.session_state.case = {"original": original, "models": {}, "sha256": image_key}
    return st.session_state.case


def remove_upload():
    st.session_state.upload_version = st.session_state.get("upload_version", 0) + 1
    st.session_state.pop("upload_key", None)
    st.session_state.pop("case", None)


def preprocess(case):
    if "cleaned" not in case:
        case["cleaned"] = clean_xray(case["original"])
    return case["cleaned"]


def image_features(case, checker):
    if "features" not in case:
        case["features"] = photo_to_numbers(checker, case["original"])
    return case["features"]


def get_disagreement_classifier(case):
    preprocess(case)
    checker = get_checker()
    return {**checker, **checker["four"]}


def analyze_model(name, case, prompt, preset):
    if name in case["models"]:
        return
    if name == "MedSigLIP":
        checker = get_checker()
        classifier = {**checker, **checker["four"]}
        result = prompt_classifiers.predict_medsiglip(
            classifier, case["original"], prompt, image_features=image_features(case, checker),
            details=True, descriptions=prompt_classifiers.MEDSIGLIP_PROMPTS if preset == "class_descriptions" else None,
        )
    else:
        result = prompt_classifiers.predict_medgemma(
            get_prompt_medgemma(), case["original"], details=True,
        )
    case["models"][name] = result


def run_safety_checks(case):
    if "safety_inputs" in case:
        return
    checker = get_checker()
    cleaned = preprocess(case)
    # The original upload workflow cleans the image once before entering the checker.
    # Reuse the prompt embedding only when the checker's second cleaning changes no pixels.
    recleaned = clean_xray(cleaned)
    if recleaned.size == cleaned.size and recleaned.tobytes() == cleaned.tobytes():
        numbers = image_features(case, checker)
    else:
        numbers = photo_to_numbers(checker, cleaned)
    similarity = (numbers @ checker["averages"].T).max().item()
    four_classes = use_probe(checker["four"], numbers)
    two_classes = use_probe(checker["two"], numbers)
    case["safety_inputs"] = similarity, four_classes, two_classes


def run_single(name, case, prompt, preset):
    case.get("errors", {}).pop(f"{name} analysis", None)
    try:
        with st.spinner(f"Analyzing with {name}"):
            analyze_model(name, case, prompt, preset)
    except (OSError, RuntimeError, ValueError) as error:
        case.setdefault("errors", {})[f"{name} analysis"] = str(error)


def compare_predictions(results):
    if not all(name in results for name in MODELS):
        return None
    siglip = results["MedSigLIP"]["label"].casefold()
    gemma = results["MedGemma"]["label"].casefold()
    if siglip == gemma:
        return "agree"
    return "different" if siglip in {label.casefold() for label in prompt_classifiers.MEDGEMMA_CLASSES} else "different_scope"


def show_model(name, result):
    with st.container(border=True, key=f"model_{name.lower()}"):
        st.markdown(f"**{name}**")
        if name == "MedGemma":
            st.caption("Normal vs Pneumonia")
        if result is None:
            st.caption("Awaiting analysis.")
            return
        st.metric("Predicted class", result["label"])
        if result["findings"]:
            st.write(result["findings"])
        if result["uncertainty"]:
            st.caption(f'Model-reported uncertainty · {result["uncertainty"]}')
        with st.expander("Show class scores"):
            for label, score in sorted(result["scores"].items(), key=lambda item: -item[1]):
                st.progress(score, text=f"{label} · {score:.1%}")
            method = "Saved classifier scores" if name == "MedGemma" else "Combined classifier and prompt scores"
            st.caption(f"{method}. Calibrated confidence is unavailable.")


def show_prompt_picker():
    preset = st.selectbox(
        "Prompt", options=PROMPT_OPTIONS, format_func=PROMPT_OPTIONS.get, key="research_prompt_preset"
    )
    if preset == "class_descriptions":
        with st.expander("Show selected prompts"):
            for label, description in prompt_classifiers.MEDSIGLIP_PROMPTS.items():
                st.write(f"**{label}** · {description}")
    with st.expander("Edit MedSigLIP prompt"):
        prompt = st.text_area(
            "MedSigLIP guidance", value=prompt_classifiers.DEFAULT_PROMPT, max_chars=160,
        ).strip()
    return prompt, preset


def update_prompt_inputs(case, prompt, preset):
    """Keep the other model's result when a preset changes only one model."""
    inputs = {
        "MedGemma": ("saved_classifier",),
        "MedSigLIP": ("preset", preset) if preset == "class_descriptions" else ("shared", prompt),
    }
    previous = case.get("prompt_inputs", {})
    if previous == inputs:
        return
    for name, value in inputs.items():
        if previous.get(name) != value:
            case["models"].pop(name, None)
            case.pop("region_map", None)
    case.update(prompt_inputs=inputs, errors={})


def show_workspace():
    left, right = st.columns([0.9, 1.25], gap="medium")
    upload_version = st.session_state.get("upload_version", 0)
    case = None
    with left:
        with st.container(border=True, key="upload_card"):
            st.subheader("Chest X-ray")
            st.caption("Drag and drop a JPG or PNG file.")
            uploaded = st.file_uploader(
                "Upload a chest X-ray", type=["jpg", "jpeg", "png"], key=f"research_xray_{upload_version}",
                label_visibility="collapsed",
            )
            if uploaded is not None:
                try:
                    case = read_upload(uploaded)
                    st.button("Remove image", on_click=remove_upload)
                    st.caption("Drop another image in the upload area to replace it.")
                except (UnidentifiedImageError, OSError, ValueError):
                    st.error("This file could not be opened. Choose a readable JPG or PNG image.")
            else:
                st.session_state.pop("case", None)
                st.session_state.pop("upload_key", None)

        with st.container(border=True, key="analysis_controls"):
            st.subheader("Analysis")
            prompt, preset = show_prompt_picker()
            if case is not None:
                update_prompt_inputs(case, prompt, preset)
            disabled = case is None or (preset == "shared" and not prompt)
            gemma, siglip = st.columns(2)
            gemma_only = gemma.button("MedGemma", disabled=case is None, width="stretch")
            siglip_only = siglip.button("MedSigLIP", disabled=disabled, width="stretch")
            if case is not None and (gemma_only or siglip_only):
                run_single("MedGemma" if gemma_only else "MedSigLIP", case, prompt, preset)
        if case is not None:
            with st.container(border=True, key="image_preview"):
                st.image(case["original"], caption="Original X-ray", width="stretch")
                if "cleaned" in case:
                    with st.expander("Preprocessed image"):
                        st.image(case["cleaned"], width="stretch")

    with right:
        st.subheader("Analysis results")
        if case is None:
            with st.container(border=True, key="empty_state"):
                st.markdown("**Upload an image to begin**")
                st.write("Choose MedGemma or MedSigLIP to classify the image.")
        results = case["models"] if case is not None else {}
        siglip, gemma = st.columns(2)
        with siglip:
            show_model("MedSigLIP", results.get("MedSigLIP"))
        with gemma:
            show_model("MedGemma", results.get("MedGemma"))
        agreement = compare_predictions(results)
        if case is not None:
            if agreement == "agree":
                st.info("Both models returned the same label.")
            elif agreement == "different":
                st.warning("The models returned different labels.")
            elif agreement == "different_scope":
                st.warning("The models returned different labels. MedGemma does not cover the class MedSigLIP selected.")
        if case is not None:
            if agreement in {"different", "different_scope"}:
                descriptions = prompt_classifiers.MEDSIGLIP_PROMPTS if preset == "class_descriptions" else None
                show_disagreement(case, agreement, run_safety_checks,
                                  lambda: get_disagreement_classifier(case), prompt, descriptions)
            for name, error in case.get("errors", {}).items():
                st.error(f"{name} could not finish. {error}")


def main():
    st.set_page_config(page_title="Chest X-ray Research Studio", layout="wide")
    style = Path(__file__).with_name("style.css").read_text()
    st.markdown(f"<style>{style}</style>", unsafe_allow_html=True)
    st.markdown(
        '<header class="studio-header"><div class="studio-mark" aria-hidden="true">+</div>'
        '<div><h1>Chest X-ray Research Studio</h1><p>MedSigLIP and MedGemma analysis</p></div></header>',
        unsafe_allow_html=True,
    )
    st.caption("Research use only. This system does not provide a clinical diagnosis.")

    analysis, standalone, evaluation, about = st.tabs(
        ["Analyze X-ray", "Standalone models", "Evaluation results", "About"]
    )
    with analysis:
        show_agent_review(get_checker, get_prompt_medgemma)
    with standalone:
        show_workspace()
    with evaluation:
        show_evaluation()
    with about:
        st.write("Analyze X-ray uses two saved binary classifiers for Normal and Pneumonia. "
                 "Matching predictions are accepted as the final answer, whatever the scores are. "
                 "When the predictions differ, three additional analysis steps run: class reliability "
                 "on the saved validation set, the combined score from the saved weights, and an "
                 "independent MedGemma analysis. The class with the highest combined score becomes the "
                 "final answer when that score is above 70% and the extra analysis does not point at "
                 "the other class. Otherwise the case goes to human review.")
        st.write("MedSigLIP scores four classes. MedGemma uses its saved classifier for Normal and Pneumonia. "
                 "In Standalone models, MedSigLIP combines its saved classifier scores with its prompt.")
        st.write("Each button runs its own model. If you request both results and the labels differ, "
                 "Model Disagreement Analysis shows the scores and optional safety checks.")
        st.write("The standalone buttons show model scores. The hybrid also shows scores calibrated on its saved validation set.")


if __name__ == "__main__":
    main()
