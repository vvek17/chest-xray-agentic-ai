"""Classify one chest X-ray with MedSigLIP and four short prompts.

From the project folder:
    python -m prompt_enginnering.medsiglip_prompt /path/to/xray.png
"""

import argparse
from pathlib import Path

import torch
from transformers import AutoModel, AutoProcessor

from backend import config
from backend.clean_image import clean_xray

# Edit these descriptions to change what the model looks for.
CLASS_PROMPTS = {
    "COVID-19": "a chest X-ray showing COVID-19 pneumonia",
    "Normal": "a normal chest X-ray",
    "Pneumonia": "a chest X-ray showing pneumonia",
    "Tuberculosis": "a chest X-ray showing tuberculosis",
}


def classify_image(image_path):
    """Return the class whose prompt is most similar to the image."""
    image = clean_xray(image_path)
    device = config.DEVICE
    dtype = torch.float16 if device == "mps" else torch.float32

    # Load the existing MedSigLIP weights and switch to inference mode.
    processor = AutoProcessor.from_pretrained(config.MEDSIGLIP_NAME)
    model = AutoModel.from_pretrained(config.MEDSIGLIP_NAME, dtype=dtype).to(device)
    model.eval().requires_grad_(False)

    # Turn the image and each prompt into inputs the model understands.
    image_input = processor(images=image, return_tensors="pt").to(device, dtype)
    text_input = processor(
        text=list(CLASS_PROMPTS.values()), padding="max_length", return_tensors="pt"
    ).to(device)

    with torch.inference_mode():
        # Convert the image and prompts into vectors in the same space.
        image_features = model.get_image_features(**image_input).pooler_output.float()
        text_features = model.get_text_features(**text_input).pooler_output.float()
        image_features = torch.nn.functional.normalize(image_features, dim=1)
        text_features = torch.nn.functional.normalize(text_features, dim=1)

        # The closest prompt supplies the one class we return.
        scores = (image_features @ text_features.T)[0]
        if not torch.isfinite(scores).all():
            raise ValueError("MedSigLIP returned an invalid match score.")
        return list(CLASS_PROMPTS)[scores.argmax().item()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="Path to one chest X-ray")
    args = parser.parse_args()
    if not args.image.is_file():
        parser.error(f"Image file not found: {args.image}")
    print(f"Predicted class: {classify_image(args.image)}")


if __name__ == "__main__":
    main()
