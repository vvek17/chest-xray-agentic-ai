"""Run paired, read-only experiments on 20 original and 20 IU Pneumonia images."""

from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
from random import Random

import numpy as np
from PIL import Image, ImageFilter, ImageOps
import torch
from torch.nn.functional import normalize

from backend.clean_image import clean_xray
from backend.predict import PROBE_4_CLASSES, load_classifier
from frontend import prompt_classifiers as live

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
SEED = 42
TARGET = "Pneumonia"


def read_csv(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reference_region(mesh):
    """Return a broad projected location only for one explicit side and lobe."""
    phrases = [term.strip().lower().split("/") for term in mesh.split(";")]
    regions = {(side, lobe) for term in phrases if term[0] == "pneumonia"
               for side in ("right", "left") if side in term
               for lobe in ("upper lobe", "middle lobe", "lower lobe") if lobe in term}
    return next(iter(regions)) if len(regions) == 1 else ("", "")


def cohort():
    original = sorted((row for row in read_csv(ROOT / "research/01_old_experiment/medgemma_first_head/dataset_splits.csv")
                       if row["split"] == "Testing" and row["label"] == TARGET), key=lambda r:r["relative_path"])
    iu_root = ROOT / "data/external/IU_Indiana"
    external = sorted((row for row in read_csv(iu_root / "labels.csv") if row["label"] == TARGET),
                      key=lambda r:r["relative_path"])
    assert (len(original), len(external)) == (70, 40)
    cases = []
    for source, population in (("Chest_X-ray", original), ("IU_Indiana", external)):
        for record in Random(SEED).sample(population, 20):
            path = Path(record["path"]) if source == "Chest_X-ray" else iu_root / record["relative_path"]
            assert file_sha(path) == record["sha256"]
            mesh = record.get("mesh_major", "")
            side, lobe = reference_region(mesh)
            with Image.open(path) as image:
                native = image.convert("RGB")
            luminance = np.asarray(ImageOps.grayscale(native), dtype=np.float32) / 255
            cases.append({
                "source": source, "image": path.name, "path": str(path), "sha256": record["sha256"],
                "width": native.width, "height": native.height, "aspect_width_over_height": native.width / native.height,
                "mean_luminance": float(luminance.mean()), "luminance_std": float(luminance.std()),
                "report_side": side, "report_lobe": lobe, "mesh_terms": mesh,
                "patient_age": record.get("patient_age", ""), "image_rgb": native,
            })
    assert len({case["sha256"] for case in cases}) == 40
    return cases


def plain_border_box(image):
    """Use the existing grayscale crop geometry while keeping RGB for MedGemma."""
    grayscale = ImageOps.grayscale(image)
    pixels = np.asarray(grayscale, dtype=float)
    rows = np.flatnonzero(pixels.std(axis=1) > 5)
    cols = np.flatnonzero(pixels.std(axis=0) > 5)
    box = (0, 0, image.width, image.height)
    if rows.size and cols.size:
        left, right, top, bottom = int(cols[0]), int(cols[-1])+1, int(rows[0]), int(rows[-1])+1
        if (right-left)*(bottom-top) >= 0.5 * image.width * image.height:
            box = (left, top, right, bottom)
    assert image.crop(box).convert("L").tobytes() == clean_xray(image).convert("L").tobytes()
    return box


class Siglip:
    def __init__(self):
        self.classifier = load_classifier(PROBE_4_CLASSES)
        self.classes = self.classifier["classes"]
        self.processor = self.classifier["processor"].image_processor
        self.text = live.medsiglip_text_features(self.classifier, live.DEFAULT_PROMPT, None)

    def views(self, image):
        return clean_xray(image), image.convert("L").convert("RGB")

    def pixels(self, image):
        return self.processor(images=image, return_tensors="pt")["pixel_values"]

    def evaluate(self, pixels):
        model = self.classifier["model"]
        raw = model.get_image_features(pixel_values=pixels.to(model.device, self.classifier["number_type"]))
        embeddings = normalize(raw.pooler_output.float().cpu(), dim=1)
        logits, probe, _, prompt = live.medsiglip_scores(self.classifier, embeddings, self.text)
        return embeddings, logits, (probe + prompt) / 2, probe, prompt


class Gemma:
    def __init__(self):
        self.parts = live.load_medgemma_classifier()
        self.probe, self.encoder, self.processor, self.device, self.classes = self.parts

    def views(self, image):
        return image, image.crop(plain_border_box(image))

    def pixels(self, image):
        return self.processor(images=image, do_pan_and_scan=False, return_tensors="pt")["pixel_values"]

    def evaluate(self, pixels):
        output = self.encoder(pixel_values=pixels.to(self.device))
        embeddings = normalize(output.last_hidden_state.float().mean(dim=1), dim=1).cpu()
        logits = self.probe(embeddings)
        scores = logits.softmax(dim=1)
        return embeddings, logits, scores, scores, None


def luminance(pixels):
    return 0.299 * pixels[:, :1] + 0.587 * pixels[:, 1:2] + 0.114 * pixels[:, 2:]


def downsample(view, long_edge):
    if max(view.size) <= long_edge:
        return view
    scale = long_edge / max(view.size)
    return view.resize(tuple(max(1, round(value * scale)) for value in view.size), Image.Resampling.LANCZOS)


def image_blur(pixels):
    image = Image.fromarray(((pixels[0].permute(1, 2, 0).numpy() + 1) * 127.5)
                            .clip(0, 255).round().astype("uint8"))
    blurred = image.filter(ImageFilter.GaussianBlur(radius=image.width / 30))
    return torch.from_numpy(np.array(blurred)).permute(2, 0, 1)[None].float() / 127.5 - 1


def region_variants(pixels, case):
    _, _, height, width = pixels.shape
    blur = image_blur(pixels)
    # Equal-width vertical strips. The interior control sits immediately inside the edge strips.
    band = width // 8
    for name, slices in (("edge_blur", [(0,band),(width-band,width)]),
                          ("neighbor_blur", [(band,2*band),(width-2*band,width-band)])):
        variant = pixels.clone()
        for x0, x1 in slices:
            variant[:, :, :, x0:x1] = blur[:, :, :, x0:x1]
        yield name, variant
    if not case["report_side"]:
        return
    bands = {"upper lobe": (0.15, 0.44), "middle lobe": (0.35, 0.65), "lower lobe": (0.52, 0.83)}
    y0, y1 = (round(height * value) for value in bands[case["report_lobe"]])
    # Assuming conventional frontal display: patient's right is image left.
    x0, x1 = round(width * .12), round(width * .48)
    left, right = (x0, x1), (width-x1, width-x0)
    report, mirror = (left,right) if case["report_side"]=="right" else (right,left)
    for name, (x0,x1) in (("report_side_blur", report), ("mirror_side_blur", mirror)):
        variant = pixels.clone()
        variant[:, :, y0:y1, x0:x1] = blur[:, :, y0:y1, x0:x1]
        yield name, variant


@torch.inference_mode()
def run_model(name, model, cases):
    stats, rows, vectors = [], [], []
    prepared = []
    for case in cases:
        view, alternate_crop = model.views(case["image_rgb"])
        pixels = model.pixels(view).float().cpu()
        light = luminance(pixels)
        prepared.append((view, alternate_crop, pixels, light.mean().item(), light.std(unbiased=False).item()))
    mean_target = float(np.median([entry[3] for entry in prepared[:20]]))
    contrast_target = float(np.median([entry[4] for entry in prepared[:20]]))
    target_i, normal_i = model.classes.index(TARGET), model.classes.index("Normal")
    for index, (case, (view, alternate, pixels, brightness, contrast)) in enumerate(zip(cases, prepared), 1):
        alternate_pixels = model.pixels(alternate).float().cpu() if alternate.size != view.size else pixels
        low = downsample(view, 512)
        low_pixels = model.pixels(low).float().cpu() if low.size != view.size else pixels
        # A brightness offset leaves contrast unchanged before pixel-range clipping.
        new_brightness = pixels + (mean_target - brightness)
        # Stretch or compress luminance around its current mean, keeping chroma fixed.
        new_contrast = pixels + (luminance(pixels) - brightness) * (contrast_target / max(contrast, 1e-8) - 1)
        variants = [
            ("baseline", pixels), ("resolution_cap_512", low_pixels), ("crop_alternate", alternate_pixels),
            ("brightness_match", new_brightness.clamp(-1, 1)), ("contrast_match", new_contrast.clamp(-1, 1)),
            *region_variants(pixels, case),
        ]
        if name == "MedGemma":
            gray = view.convert("L").convert("RGB")
            variants.insert(3, ("grayscale_only", model.pixels(gray).float().cpu()))
        stats.append({
            "model": name, "source": case["source"], "image": case["image"], "view_width": view.width,
            "view_height": view.height, "brightness": brightness, "contrast": contrast,
            "brightness_target_from_original": mean_target, "contrast_target_from_original": contrast_target,
            "brightness_clipped_fraction": float(((new_brightness < -1) | (new_brightness > 1)).float().mean()),
            "contrast_clipped_fraction": float(((new_contrast < -1) | (new_contrast > 1)).float().mean()),
        })

        baseline_embedding, baseline_logits, baseline_scores, baseline_probe, baseline_prompt = model.evaluate(pixels)
        if name == "MedSigLIP":
            live_result = live.predict_medsiglip(
                model.classifier, case["image_rgb"], live.DEFAULT_PROMPT, image_features=baseline_embedding, details=True
            )
        else:
            live_result = live.predict_medgemma(model.parts, case["image_rgb"], details=True)
        assert np.allclose(baseline_scores[0].tolist(), [live_result["scores"][key] for key in model.classes], atol=1e-5)
        vectors.append(baseline_embedding.cpu().numpy()[0].copy())
        for condition, image in variants:
            changed = not torch.equal(image, pixels)
            if changed:
                embedding, logits, scores, probe, prompt = model.evaluate(image)
            else:
                embedding, logits, scores, probe, prompt = (
                    baseline_embedding, baseline_logits, baseline_scores, baseline_probe, baseline_prompt
                )
            score = scores[0, target_i].item()
            winner = model.classes[scores[0].argmax().item()]
            rows.append({
                "model": name, "source": case["source"], "image": case["image"], "condition": condition,
                "pixels_changed": changed, "pneumonia_score": score,
                "pneumonia_score_change": score - baseline_scores[0, target_i].item(),
                "top_label": winner, "pneumonia_top": winner == TARGET,
                "pneumonia_probe_score": probe[0, target_i].item(),
                "pneumonia_prompt_score": prompt[0, target_i].item() if prompt is not None else "",
                "probe_pneumonia_minus_normal_logit": (logits[0, target_i] - logits[0, normal_i]).item(),
            })
        print(f"{name}: {index}/40 {case['image']}", flush=True)

    matrix = np.stack(vectors)
    head = model.classifier["probe"] if name == "MedSigLIP" else model.probe
    weight_gap = (head.weight[target_i] - head.weight[normal_i]).cpu().numpy()
    if name == "MedSigLIP":
        weight_gap = weight_gap / model.classifier["std"].numpy()
    displacement = matrix[20:].mean(axis=0) - matrix[:20].mean(axis=0)
    observed_logit_gap = (
        np.mean([r["probe_pneumonia_minus_normal_logit"] for r in rows if r["source"] == "IU_Indiana" and r["condition"] == "baseline"]) -
        np.mean([r["probe_pneumonia_minus_normal_logit"] for r in rows if r["source"] == "Chest_X-ray" and r["condition"] == "baseline"])
    )
    projected = float(displacement @ weight_gap)
    assert np.isclose(observed_logit_gap, projected, atol=2e-5)
    write_csv(OUT / f"{name.lower()}_conditions.csv", rows)
    write_csv(OUT / f"{name.lower()}_image_statistics.csv", stats)
    np.savez_compressed(OUT / f"{name.lower()}_embeddings.npz", vectors=matrix, head_gap_weight=weight_gap)
    (OUT / f"{name.lower()}_projection.json").write_text(json.dumps({
        "observed_mean_probe_logit_gap_IU_minus_original": observed_logit_gap,
        "embedding_centroid_shift_projected_onto_fixed_head": projected,
        "classifier_bias_delta": 0,
    }, indent=2)+"\n")


@torch.inference_mode()
def main():
    cases = cohort()
    write_csv(OUT / "cohort.csv", [{k:v for k,v in case.items() if k != "image_rgb"} for case in cases])
    print("Selected 20 + 20 distinct images using seed 42 before inference.", flush=True)
    for name, factory in (("MedSigLIP", Siglip), ("MedGemma", Gemma)):
        run_model(name, factory(), cases)
    print("Finished evaluating both models.", flush=True)


if __name__ == "__main__":
    main()
