"""Trace the 20 IU decisions and test the alternate front view when available."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from frontend import prompt_classifiers as live
from reproduce import Gemma, Siglip, file_sha, read_csv

OUT = Path(__file__).resolve().parent
# Identified by visual review, then matched to another image in the same IU report XML.
FRONTAL_VIEWS = {
    "CXR2111_IM-0741-1001.png": "CXR2111_IM-0741-2001.png",
    "CXR808_IM-2341-1001.png": "CXR808_IM-2341-2001.png",
    "CXR2812_IM-1239-1001.png": "CXR2812_IM-1239-2001.png",
}
# The second archived image for CXR1699 is also lateral.
LATERAL_IMAGES = {*FRONTAL_VIEWS, "CXR1699_IM-0459-2001.png"}


def class_values(classes, scores):
    return {label: float(score) for label, score in zip(classes, scores, strict=True)}


def top_label(scores):
    return max(scores, key=scores.get)


def score_record(classes, scores, probe, prompt=None):
    combined = class_values(classes, scores)
    alternative = max((label for label in classes if label != "Pneumonia"), key=combined.get)
    record = {
        "scores": combined,
        "top_label": top_label(combined),
        "strongest_alternative": alternative,
        "pneumonia_lead": combined["Pneumonia"] - combined[alternative],
    }
    if prompt is not None:
        record["trained_classifier_scores"] = class_values(classes, probe)
        record["prompt_scores"] = class_values(classes, prompt)
    return record


def view_record(model, path):
    with Image.open(path) as image:
        pixels = model.pixels(model.views(image.convert("RGB"))[0])
    _, _, scores, probe, prompt = model.evaluate(pixels)
    result = score_record(model.classes, scores[0], probe[0], prompt[0] if prompt is not None else None)
    return {"image": path.name, "sha256": file_sha(path), **result}


def saved_iu_scores(stem):
    rows = read_csv(OUT / f"{stem}_conditions.csv")
    return [row for row in rows if row["condition"] == "baseline" and row["source"] == "IU_Indiana"]


def verify_record(record, saved):
    assert record["top_label"] == saved["top_label"], (saved["image"], record, saved)
    assert np.isclose(record["scores"]["Pneumonia"], float(saved["pneumonia_score"]), atol=1e-5)


@torch.inference_mode()
def main(front_dir):
    cohort = [row for row in read_csv(OUT / "cohort.csv") if row["source"] == "IU_Indiana"]
    front_dir = Path(front_dir)
    assert len(cohort) == 20 and all((front_dir / name).is_file() for name in FRONTAL_VIEWS.values())

    siglip = Siglip()
    with np.load(OUT / "medsiglip_embeddings.npz", allow_pickle=False) as data:
        embeddings = torch.from_numpy(data["vectors"][-20:])
    _, probe, _, prompt = live.medsiglip_scores(siglip.classifier, embeddings, siglip.text)
    medsiglip_saved = saved_iu_scores("medsiglip")
    medgemma_saved = saved_iu_scores("medgemma")
    lut = {row["image"]: index for index, row in enumerate(cohort)}
    cases = []
    for item, learned, guided, old_siglip, old_gemma in zip(
        cohort, probe, prompt, medsiglip_saved, medgemma_saved, strict=True
    ):
        assert item["image"] == old_siglip["image"] == old_gemma["image"]
        result = score_record(siglip.classes, (learned + guided) / 2, learned, guided)
        verify_record(result, old_siglip)
        assert np.isclose(result["trained_classifier_scores"]["Pneumonia"], float(old_siglip["pneumonia_probe_score"]), atol=1e-5)
        assert np.isclose(result["prompt_scores"]["Pneumonia"], float(old_siglip["pneumonia_prompt_score"]), atol=1e-5)
        pneumonia = float(old_gemma["pneumonia_score"])
        cases.append({
            "image": item["image"], "view": "side" if item["image"] in LATERAL_IMAGES else "front",
            "report_terms": item["mesh_terms"], "MedSigLIP": result,
            "MedGemma": score_record(("Normal", "Pneumonia"), (1 - pneumonia, pneumonia), None),
        })

    pairs = []
    for side, front in FRONTAL_VIEWS.items():
        index = lut[side]
        side_path = Path(cohort[index]["path"])
        assert file_sha(side_path) == cohort[index]["sha256"]
        side_result = view_record(siglip, side_path)
        verify_record(side_result, medsiglip_saved[index])
        pairs.append({"study": side.split("_")[0], "side": side, "front": front,
                      "MedSigLIP": {"side": side_result, "front": view_record(siglip, front_dir / front)}})
    del siglip

    gemma = Gemma()
    for pair in pairs:
        index = lut[pair["side"]]
        side_result = view_record(gemma, Path(cohort[index]["path"]))
        verify_record(side_result, medgemma_saved[index])
        pair["MedGemma"] = {"side": side_result, "front": view_record(gemma, front_dir / pair["front"])}
        print(pair["study"], "both views scored", flush=True)

    (OUT / "IU_hits_and_misses.json").write_text(json.dumps({"original_20_IU": cases, "same_study_pairs": pairs}, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iu-front-dir", required=True, help="Directory with three alternate front-view images from the official IU PNG archive")
    main(parser.parse_args().iu_front_dir)
