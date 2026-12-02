"""Classify a chest X-ray with a frozen MedSigLIP backbone and a saved probe."""

import sys
from pathlib import Path

# Let the VS Code Run button find the project folders
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn as nn
from PIL import Image
from transformers import AutoModel, AutoProcessor

from backend import config
from backend.clean_image import clean_xray

MEDSIGLIP_NAME = config.MEDSIGLIP_NAME

# The two saved probes (both use the same frozen MedSigLIP)
PROBE_4_CLASSES = config.MODEL_DIR / "probe_medsiglip-448.pth"          # Covid-19, Normal, Pneumonia, Tuberculosis
PROBE_2_CLASSES = config.MODEL_DIR / "probe_medsiglip-448_2class.pth"   # Normal, Pneumonia (train_2class_probe.py)
PROBE_PATH = PROBE_4_CLASSES


def load_classifier(probe_path=PROBE_PATH, revision=None):
    """Load MedSigLIP (frozen) and one saved probe (four-class or two-class)."""
    print(f"Loading {MEDSIGLIP_NAME} and the linear probe {Path(probe_path).name} ...")

    # Use half precision on the Mac GPU (faster, almost the same numbers)
    if config.DEVICE == "cpu":
        number_type = torch.float32
    else:
        number_type = torch.float16

    processor = AutoProcessor.from_pretrained(MEDSIGLIP_NAME, revision=revision)
    model = AutoModel.from_pretrained(MEDSIGLIP_NAME, revision=revision, dtype=number_type)
    model = model.to(config.DEVICE)
    model.eval()

    # The saved probe: its weights + the numbers used to scale the embeddings
    saved = torch.load(probe_path, map_location="cpu")
    classes = saved.get("classes", config.CLASS_NAMES)
    probe = nn.Linear(1152, len(classes))
    probe.load_state_dict(saved["weights"])
    probe.eval()
    mean, std = saved["mean"], saved["std"]
    default_activation = "softmax" if "softmax" in Path(probe_path).stem.lower() else "sigmoid"
    activation = saved.get("activation", default_activation)

    return {"processor": processor, "model": model, "number_type": number_type,
            "probe": probe, "mean": mean, "std": std, "classes": classes,
            "activation": activation}


def predict(classifier, image):
    """
    image: a photo path, or an image that is already open (any X-ray photo).
    Returns a dictionary: disease -> confidence (0 to 1), highest first.

    Every photo is prepared the same way as the training photos:
      clean (gray + empty borders cut) -> MedSigLIP's processor (448 x 448, normalize)
      -> same length -> same scale (training mean and std) -> probe
    """
    # 0. Clean the photo first, so it looks like the training photos
    image = clean_xray(image)

    with torch.no_grad():
        # 1. MedSigLIP turns the X-ray into 1152 numbers
        inputs = classifier["processor"](images=[image], return_tensors="pt")
        inputs = inputs.to(config.DEVICE, classifier["number_type"])
        numbers = classifier["model"].get_image_features(**inputs).pooler_output.float().cpu()

        # 2. The same steps as in training: same length, then same scale
        numbers = torch.nn.functional.normalize(numbers, dim=1)
        numbers = (numbers - classifier["mean"]) / classifier["std"]

        # 3. The probe gives a score per disease. Sigmoid turns EACH score into its own
        #    number between 0 and 1. They do NOT add up to 1, so all of them can be low
        #    at the same time: that is the model saying "I do not know".
        scores = classifier["probe"](numbers)
        if classifier.get("activation", "sigmoid") == "softmax":
            confidences = torch.softmax(scores, dim=1)[0]
        else:
            confidences = torch.sigmoid(scores)[0]

    result = {}
    for i, disease in enumerate(classifier["classes"]):
        result[disease] = confidences[i].item()

    # Highest confidence first
    return dict(sorted(result.items(), key=lambda item: item[1], reverse=True))


ONE_MODEL_ONLY = {"--4class": PROBE_4_CLASSES,
                  "--2class": PROBE_2_CLASSES}


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage:")
        print("  python -m backend.predict photo.png              all the safety checks")
        print("  python -m backend.predict photo.png --4class     the 4-class probe only")
        print("  python -m backend.predict photo.png --2class     the 2-class probe only")
        sys.exit()

    photo = sys.argv[1]
    choice = sys.argv[2] if len(sys.argv) > 2 else None

    if choice is not None and choice not in ONE_MODEL_ONLY:
        sys.exit(f"Unknown option: {choice}")

    if choice in ONE_MODEL_ONLY:
        # One model, no safety checks: the raw answer, for testing by hand
        probe_path = ONE_MODEL_ONLY[choice]
        if not probe_path.exists():
            print("Missing:", probe_path)
            print("Train it first (see training/).")
            sys.exit()

        result = predict(load_classifier(probe_path), photo)
        print()
        for disease, confidence in result.items():
            bar = "#" * int(confidence * 40)
            print(f"  {disease:<14} {confidence:>7.1%}  {bar}")
        best = next(iter(result))
        print()
        print(f"Answer: {best} ({result[best]:.1%} confidence)")
        print("Research prototype: this is not a medical diagnosis.")
    else:
        # Use the same checks as the web page (only Normal / Pneumonia, limits from config.py)
        from backend.xray_check import analyze_upload, load_checker

        result, _ = analyze_upload(load_checker(), photo)
        print()
        print("Status :", result["status"])
        print("Message:", result["message"])
