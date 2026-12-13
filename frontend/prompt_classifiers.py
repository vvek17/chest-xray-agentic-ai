"""Use the saved classifiers and prompt scores for one X-ray at a time."""

import torch
from torch import nn
from torch.nn.functional import normalize

from backend import config
from backend.clean_image import clean_xray
from prompt_enginnering import medsiglip_prompt
from training import train_medgemma

DEFAULT_PROMPT = (
    "Look at both lungs for clarity, symmetry, and visible opacities. "
    "Base the answer only on what is visible in the chest X-ray."
)
MEDGEMMA_CLASSES = train_medgemma.CLASSES
MEDSIGLIP_PROMPTS = {
    label: medsiglip_prompt.CLASS_PROMPTS["COVID-19" if label == "Covid-19" else label]
    for label in config.CLASS_NAMES
}
MEDGEMMA_CHECKPOINT = config.PROJECT_ROOT / "research" / "01_old_experiment" / "medgemma_first_head" / "linear_probe.pt"


def model_result(classes, classifier_scores, prompt_scores, *, findings="", uncertainty=""):
    """Return the existing winning label and the scores used to select it."""
    scores = (classifier_scores + prompt_scores) / 2
    if scores.shape != (len(classes),) or not torch.isfinite(scores).all():
        raise ValueError("The model returned invalid class scores.")
    return {
        "label": classes[scores.argmax().item()],
        "scores": dict(zip(classes, scores.tolist())),
        "findings": findings,
        "uncertainty": uncertainty,
    }


def winning_label(classes, classifier_scores, prompt_scores):
    """Give the saved classifier and the prompt equal weight."""
    return model_result(classes, classifier_scores, prompt_scores)["label"]


def medsiglip_image_features(classifier, images, *, normalize_on_cpu=False):
    """Encode images that have already gone through MedSigLIP preprocessing."""
    model = classifier["model"]
    pixels = classifier["processor"](images=images, return_tensors="pt")
    pixels = pixels.to(model.device, classifier["number_type"])
    features = model.get_image_features(**pixels).pooler_output.float()
    return normalize(features.cpu() if normalize_on_cpu else features, dim=1)


def medsiglip_text_features(classifier, prompt, descriptions):
    model = classifier["model"]
    classes = classifier["classes"]
    texts = [descriptions[label] for label in classes] if descriptions is not None else [
        f"{config.CLASS_DESCRIPTIONS[label]}\n{prompt}" for label in classes
    ]
    tokens = classifier["processor"](text=texts, padding="max_length", truncation=True, return_tensors="pt")
    return normalize(model.get_text_features(**tokens.to(model.device)).pooler_output.float(), dim=1)


def medsiglip_scores(classifier, image_features, text_features):
    """Use the same image-only head and prompt score as the live prediction."""
    model = classifier["model"]
    scaled = (image_features.cpu() - classifier["mean"]) / classifier["std"]
    logits = classifier["probe"](scaled)
    similarities = image_features.to(model.device) @ text_features.T
    prompt_scores = (similarities * model.logit_scale.float().exp()).softmax(dim=1).cpu()
    return logits, logits.softmax(dim=1), similarities, prompt_scores


@torch.inference_mode()
def predict_medsiglip(classifier, image, prompt, *, image_features=None, details=False, descriptions=None):
    """Score the same image with the trained probe and with text descriptions."""
    if image_features is None:
        image_features = medsiglip_image_features(classifier, [clean_xray(image)])
    text_features = medsiglip_text_features(classifier, prompt, descriptions)
    logits, classifier_scores, similarities, prompt_scores = medsiglip_scores(classifier, image_features, text_features)
    classes = classifier["classes"]
    result = model_result(classes, classifier_scores[0], prompt_scores[0])
    if not details:
        return result["label"]
    result["raw_scores"] = {
        label: {
            "probe_logit": logits[0, index].item(),
            "probe_softmax": classifier_scores[0, index].item(),
            "text_similarity": similarities[0, index].item(),
            "prompt_softmax": prompt_scores[0, index].item(),
            "combined_score": result["scores"][label],
        }
        for index, label in enumerate(classes)
    }
    return result


def load_medgemma_classifier():
    """Load the saved two-class head and its original feature extractor."""
    if not MEDGEMMA_CHECKPOINT.is_file():
        raise FileNotFoundError(f"MedGemma checkpoint is missing: {MEDGEMMA_CHECKPOINT}")
    saved = torch.load(MEDGEMMA_CHECKPOINT, map_location="cpu", weights_only=True)
    classes = saved["class_order"]
    if tuple(classes) != train_medgemma.CLASSES or saved["revision"] != train_medgemma.MODEL_REVISION:
        raise ValueError("The MedGemma checkpoint does not match the active classifier.")

    device = torch.device(config.DEVICE)
    probe = nn.Linear(saved["in_features"], len(classes))
    probe.load_state_dict(saved["state_dict"])
    encoder, image_processor, _, _ = train_medgemma.load_medgemma(device)
    return probe.eval().requires_grad_(False), encoder, image_processor, device, classes


@torch.inference_mode()
def predict_medgemma(classifier, image, *, details=False):
    """Apply the saved Normal vs Pneumonia head to frozen image features."""
    probe, encoder, image_processor, device, classes = classifier
    pixels = image_processor(images=image.convert("RGB"), do_pan_and_scan=False,
                             return_tensors="pt")["pixel_values"]
    features = encoder(pixel_values=pixels.to(device)).last_hidden_state
    embedding = normalize(features.float().mean(dim=1), dim=1).cpu()
    logits = probe(embedding)[0]
    scores = logits.softmax(dim=0)
    if not torch.isfinite(scores).all():
        raise ValueError("The model returned invalid class scores.")
    result = {
        "label": classes[scores.argmax().item()], "scores": dict(zip(classes, scores.tolist())),
        "findings": "", "uncertainty": "",
        "raw_response": {"class_order": list(classes), "logits": logits.tolist(), "softmax_scores": scores.tolist()},
    }
    return result if details else result["label"]
