"""Frozen MedSigLIP image-to-text similarity for the NIH evaluation."""

import torch
from transformers import AutoModel, AutoProcessor

from backend import config

CLASSES = tuple(config.SUPPORTED_LABELS)
MODEL_NAME = config.MEDSIGLIP_NAME
TEXTS = tuple(config.CLASS_DESCRIPTIONS[label] for label in CLASSES)


def load_zero_shot(revision=None):
    dtype = torch.float32 if config.DEVICE == "cpu" else torch.float16
    processor = AutoProcessor.from_pretrained(MODEL_NAME, revision=revision)
    model = AutoModel.from_pretrained(MODEL_NAME, revision=revision, dtype=dtype).to(config.DEVICE)
    model.eval().requires_grad_(False)
    inputs = processor(text=list(TEXTS), padding="max_length", return_tensors="pt").to(config.DEVICE)
    with torch.inference_mode():
        features = model.get_text_features(**inputs).pooler_output.float().cpu()
    return {"processor": processor, "model": model, "dtype": dtype,
            "text_features": torch.nn.functional.normalize(features, dim=1)}


def zero_shot_scores(zero_shot, cleaned_image):
    inputs = zero_shot["processor"](images=[cleaned_image], return_tensors="pt")
    inputs = inputs.to(config.DEVICE, zero_shot["dtype"])
    with torch.inference_mode():
        features = zero_shot["model"].get_image_features(**inputs).pooler_output.float().cpu()
        features = torch.nn.functional.normalize(features, dim=1)
        values = (features @ zero_shot["text_features"].T)[0]
    if not torch.isfinite(values).all():
        raise ValueError("Non-finite MedSigLIP similarities")
    return dict(zip(CLASSES, values.tolist()))
