"""The hybrid decision workflow that reuses the evaluated hybrid artifacts.

One decision path, in order:
  1. Both models predict the same supported class -> that class is the final
     answer, whatever the scores are. No extra analysis, no human review.
  2. The models predict different classes -> run all three additional analysis
     steps, whatever the scores are.
  3. After the extra analysis, the class with the highest combined score wins if
     that score is above 70%. If neither class is above 70%, or the extra analysis
     contradicts the winner, the case goes to human review.

All scores here are model scores. They are not clinically validated probabilities.
"""

import json
import logging
from pathlib import Path
import re
from threading import Lock

import numpy as np
from PIL import Image
from scipy.special import expit
import torch
from torch import nn

from backend.research_code import hybrid_controller
from training import train_medgemma

_controller = hybrid_controller()
LABELS, calibrate, decisions = _controller.LABELS, _controller.calibrate, _controller.decisions

ROOT = Path(__file__).resolve().parents[1]
EVALUATION = ROOT / "research" / "05_hybrid_model"
CHECKPOINTS = {
    "MedSigLIP": ROOT / "research/03_medsiglip_model/multisource_probe.pth",
    "MedGemma": ROOT / "research/04_medgemma_model/linear_probe.pt",
}
MODELS = tuple(CHECKPOINTS)
ANALYSIS_PROMPT = (
    "Examine this chest X-ray independently. Describe visible lung abnormalities and findings that may "
    "support or oppose pneumonia. Explain any limitations or uncertainty. Do not invent findings or force a diagnosis."
)
# The only score cutoff in the decision. It applies to the combined score after the
# extra analysis, never to the two initial model scores.
DISAGREEMENT_CUTOFF = 0.70
LOGGER = logging.getLogger(__name__)
# Faults in the image or in the numbers, not disagreements about the class.
INPUT_FAULTS = ("invalid_model_or_image_values", "low_image_contrast")

# Read explicit conclusions from the existing free-text analysis.
_CONCLUSION = re.compile(
    r"^\s*(?:(?:overall|final) )?(?:impression|assessment|conclusion|classification|diagnosis)\s*:"
    r"\s*(normal(?: chest x[- ]ray)?|pneumonia)[.!]?\s*$", re.I | re.M,
)
_FAVORS_PNEUMONIA = re.compile(
    r"(?:the )?findings (?:favou?r|(?:strongly )?support|are consistent with) pneumonia"
    r"|pneumonia is (?:likely|the most likely diagnosis)", re.I,
)
_FAVORS_NORMAL = re.compile(
    r"(?:the )?(?:chest x[- ]ray|chest radiograph) (?:is|appears|looks) normal"
    r"|(?:the )?findings favou?r a normal chest x[- ]ray|no acute cardiopulmonary abnormality", re.I,
)
_AMBIGUOUS = re.compile(
    r"\b(?:inconclusive|equivocal|indeterminate)\b|\buncertainty\s*:\s*high\b"
    r"|\b(?:could|may|might) be (?:due to |consistent with |suggestive of |indicative of )?pneumonia\b"
    r"|\bpneumonia (?:or|versus|vs\.?|cannot be (?:excluded|ruled out))\b"
    r"|\bpneumonia (?:is|remains) (?:possible|uncertain)\b"
    r"|\b(?:cannot|can't) (?:exclude|rule out) pneumonia\b"
    r"|\b(?:findings|appearance) (?:are|is) (?:not definitive|nonspecific|non-specific)\b",
    re.I,
)
_OPPOSING = {
    "Pneumonia": re.compile(
        r"\bno (?:evidence|signs) of pneumonia\b|\bpneumonia (?:is )?(?:less likely|unlikely|absent)\b"
        r"|\b(?:against|opposes) pneumonia\b|\bnot consistent with pneumonia\b", re.I,
    ),
    "Normal": re.compile(
        r"\b(?:chest x[- ]ray|chest radiograph) (?:is|appears) (?:not normal|abnormal)\b"
        r"|\b(?:abnormal chest x[- ]ray|abnormal chest radiograph)\b", re.I,
    ),
}


def explicit_analysis_label(text):
    """Return a class only when the report gives clear, consistent overall support."""
    report = re.sub(r"[*_`]", "", text).strip()
    if not report or _AMBIGUOUS.search(report):
        return None
    conclusions = set()
    bare_label = report.rstrip(".!").title()
    if bare_label in LABELS[:2] and not report.endswith("..."):
        return bare_label
    # Generation may stop mid-sentence. Allow a complete final class field as well.
    if report.endswith(("...", "…")) or (
        not report.endswith((".", "!")) and not _CONCLUSION.fullmatch(report.splitlines()[-1])
    ):
        return None
    conclusions.update(conclusion.split()[0].title() for conclusion in _CONCLUSION.findall(report))
    sentences = [s.strip() for s in re.split(r"[.!](?:\s+|$)|\n+", report)]
    for sentence in sentences:
        if _FAVORS_PNEUMONIA.fullmatch(sentence):
            conclusions.add("Pneumonia")
        if _FAVORS_NORMAL.fullmatch(sentence):
            conclusions.add("Normal")
    if len(conclusions) != 1:
        return None
    label = conclusions.pop()
    return None if _OPPOSING[label].search(report) else label


def load_reference():
    """Use the fixed validation policy only with the checkpoints that produced it."""
    evaluation = json.loads((EVALUATION / "evaluation_metrics.json").read_text())
    policy = json.loads((EVALUATION / "controller_validation_policy.json").read_text())
    validation = json.loads((EVALUATION / "independent_validation_metrics.json").read_text())
    if tuple(policy["model_order"]) != MODELS:
        raise ValueError("The saved policy lists an unexpected model order.")
    for name, saved in zip(MODELS, evaluation["models"], strict=True):
        path = CHECKPOINTS[name]
        if saved["checkpoint"] != path.relative_to(ROOT).as_posix() or train_medgemma.file_sha256(path) != saved["sha256"]:
            raise ValueError(f"The {name} checkpoint does not match the saved validation policy.")
    return policy, validation


def load_heads():
    """Load the approved linear layers without loading another copy of either vision encoder."""
    siglip, gemma = (torch.load(path, map_location="cpu", weights_only=True) for path in CHECKPOINTS.values())
    if (tuple(siglip["classes"]) != LABELS[:2] or siglip["activation"] != "softmax"
            or tuple(gemma["class_order"]) != LABELS[:2] or gemma["in_features"] != 1152
            or gemma["model"] != train_medgemma.MODEL_ID or gemma["revision"] != train_medgemma.MODEL_REVISION):
        raise ValueError("Unexpected classifier classes or encoder revision.")
    s, g = nn.Linear(1152, 2), nn.Linear(1152, 2)
    s.load_state_dict(siglip["weights"])
    g.load_state_dict(gemma["state_dict"])
    return s.eval().requires_grad_(False), g.eval().requires_grad_(False), siglip["mean"], siglip["std"]


def prepare_image(original):
    """Match the corrected dataset's grayscale, centered 512 px image preparation."""
    grey = original.convert("L")
    width, height = grey.size
    edge = max(width, height)
    square = Image.new("L", (edge, edge))
    square.paste(grey, ((edge - width) // 2, (edge - height) // 2))
    return square.resize((512, 512), Image.Resampling.LANCZOS).convert("RGB")


@torch.inference_mode()
def classify_siglip(image, cached, heads):
    s, _, mean, std = heads
    model = cached["model"]
    inputs = cached["processor"](images=[image], return_tensors="pt").to(model.device, cached["number_type"])
    features = model.get_image_features(**inputs).pooler_output.float().cpu()
    return s((nn.functional.normalize(features, dim=1) - mean) / std)[0].tolist()


@torch.inference_mode()
def classify_gemma(image, cached, heads):
    _, g, _, _ = heads
    _, encoder, processor, device, _ = cached
    pixels = processor(images=image, do_pan_and_scan=False, return_tensors="pt")["pixel_values"]
    features = encoder(pixel_values=pixels.to(device)).last_hidden_state.float().mean(dim=1).cpu()
    return g(nn.functional.normalize(features, dim=1))[0].tolist()


def class_reliability(record, label):
    """Report how often calls of this class were right and how often it was found."""
    correct, false_calls, missed = (
        (record["tn"], record["fn"], record["fp"])
        if label == "Normal" else (record["tp"], record["fp"], record["fn"])
    )
    called, actual = correct + false_calls, correct + missed
    return {
        "class": label, "correct": correct, "predicted_count": called, "actual_count": actual,
        "precision": correct / called if called else None,
        "recall": correct / actual if actual else None,
    }


def run_review(original, classifiers, policy, validation, check_safety, generate):
    """Accept agreement immediately and resolve a disagreement with the extra analysis.

    The saved batch runner still passes the legacy check_safety callback.
    """
    result = {
        "decision": "Uncertain", "status": "needs_review", "predictions": {}, "reasons": [],
        "additional_analysis_status": "skipped", "additional_analysis": "",
    }
    prepared = prepare_image(original)
    raw_margins, calibrated = [], []
    for index, name in enumerate(MODELS):
        try:
            logits = np.asarray(classifiers[name](prepared), dtype=float)
            if logits.shape != (2,) or not np.isfinite(logits).all():
                raise ValueError("Invalid binary classifier output.")
            margin = float(logits[1] - logits[0])
            probability = float(calibrate(margin, policy["calibration"][index]))
            if not np.isfinite([margin, probability]).all():
                raise ValueError("Invalid calibrated score.")
            label = LABELS[int(margin > 0)]
            raw = float(expit(margin))
            result["predictions"][name] = {
                "label": label, "logits": dict(zip(LABELS[:2], logits.tolist())),
                "raw_scores": {"Normal": 1 - raw, "Pneumonia": raw},
                "calibrated_scores": {"Normal": 1 - probability, "Pneumonia": probability},
            }
            raw_margins.append(margin)
            calibrated.append(probability)
        except Exception:
            LOGGER.exception("%s classification or calibration failed", name)
            result["reasons"].append(f"{name} could not provide a valid result.")
    if len(raw_margins) != len(MODELS):
        return result

    entries = result["predictions"]
    primary, secondary = (entries[name]["label"] for name in MODELS)

    # Rule 1. Both labels can only be Normal or Pneumonia, so a match is already a
    # shared supported class. Accept it whatever the two scores are.
    if primary == secondary:
        result.update(decision=primary, status="accepted")
        return result

    # Rule 2. The labels differ, so run all three additional analysis steps below.
    # Nothing about the size of the two initial scores changes this.
    # Step 1 of 3: how reliable each chosen class was on the saved validation set.
    for name, entry in entries.items():
        entry["validation_reliability"] = class_reliability(validation[name], entry["label"])
    low, high = np.percentile(np.asarray(prepared.convert("L")), [1, 99])
    contrast = float((high - low) / 255)

    # Step 2 of 3: the combined score, from the same calibrated scores and the same
    # saved validation weights as before. The weights are unchanged.
    margins = np.array([raw_margins])
    probabilities = np.array([calibrated])
    predictions, scores, audit = decisions(margins, probabilities, np.array([contrast]), policy)
    policy_reason = str(audit["full_reason"][0])
    pneumonia = float(scores["reliability_weighted"][0])
    valid_score = 0 <= pneumonia <= 1
    # The saved 0.60 support threshold is not reported here: the 70% cutoff below is
    # the only score rule in the decision, so reporting both would be contradictory.
    result["reliability_check"] = {
        "models_agree": bool(audit["agreed"][0]),
        "combined_pneumonia_score": pneumonia if valid_score else None,
        "final_cutoff": DISAGREEMENT_CUTOFF,
        "validation_weights": dict(zip(MODELS, policy["weights"])),
        "image_contrast": contrast, "minimum_contrast": policy["minimum_contrast"],
        "image_check": "passed" if policy_reason not in INPUT_FAULTS else policy_reason,
    }

    candidate = LABELS[int(predictions["reliability_weighted"][0])]
    resolution = {
        "weighted_scores": {"Normal": 1 - pneumonia, "Pneumonia": pneumonia} if valid_score else {},
        "candidate": candidate if valid_score else None,
        "cutoff": DISAGREEMENT_CUTOFF,
        "analysis_label": None,
        "analysis_conflicts": False,
    }
    result["disagreement_resolution"] = resolution
    # Input-validity checks, kept as they were. They are about the image and the
    # numbers, not about which class wins.
    if policy_reason == "invalid_model_or_image_values" or not valid_score:
        result["reasons"].append("The image or combined research score could not be validated.")
    elif policy_reason == "low_image_contrast":
        result["reasons"].append("This image falls below the saved contrast threshold, "
                                 "so it is outside the validated input range.")
    try:
        # The generator receives the original image alone. No scores, predictions or
        # reviewer notes are passed into the independent prompt.
        text = generate(original)
        if not isinstance(text, str) or not text.strip():
            raise ValueError("MedGemma returned an empty response.")
        result.update(additional_analysis_status="finished", additional_analysis=text.strip())
    except Exception:
        LOGGER.exception("Additional MedGemma analysis failed")
        result["additional_analysis_status"] = "failed"
        result["reasons"].append("Additional MedGemma analysis could not finish. Human review is still needed.")
        return result

    # Step 3 of 3 is the free text above. A class is read from it only when the report
    # states one class clearly and says nothing against it.
    resolution["analysis_label"] = explicit_analysis_label(text)
    resolution["analysis_conflicts"] = bool(
        valid_score and resolution["analysis_label"] not in (None, candidate)
    )

    # Rule 3. The winner needs more than 70% of the combined score, and the extra
    # analysis must not point at the other class. An inconclusive report does not
    # block the answer on its own, because it supports neither class.
    if valid_score and resolution["weighted_scores"][candidate] <= DISAGREEMENT_CUTOFF:
        result["reasons"].append("Neither class exceeded the 70% combined research score needed for a final answer.")
    if resolution["analysis_conflicts"]:
        result["reasons"].append("The extra analysis supports the other class, so the disagreement is unresolved.")
    if not result["reasons"]:
        result.update(decision=candidate, status="accepted")
    return result


def analysis_messages(image):
    return [{"role": "user", "content": [
        {"type": "image", "image": image}, {"type": "text", "text": ANALYSIS_PROMPT},
    ]}]


def load_generator():
    """Load the cached vision-language model lazily, separate from the linear head."""
    from transformers import AutoModelForImageTextToText, AutoProcessor

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "mps" else torch.float32
    source = {"revision": train_medgemma.MODEL_REVISION, "local_files_only": True}
    processor = AutoProcessor.from_pretrained(train_medgemma.MODEL_ID, **source)
    model = AutoModelForImageTextToText.from_pretrained(
        train_medgemma.MODEL_ID, **source, dtype=dtype, attn_implementation="sdpa",
    ).to(device).eval().requires_grad_(False)
    return model, processor, device, dtype, Lock()


@torch.inference_mode()
def generate_analysis(bundle, original):
    model, processor, device, dtype, lock = bundle
    with lock:
        inputs = processor.apply_chat_template(
            analysis_messages(original), add_generation_prompt=True, tokenize=True,
            return_dict=True, return_tensors="pt",
        ).to(device=device, dtype=dtype)
        starting_tokens = inputs["input_ids"].shape[-1]
        output = model.generate(**inputs, max_new_tokens=192, do_sample=False)
        return processor.decode(output[0, starting_tokens:].cpu(), skip_special_tokens=True).strip()
