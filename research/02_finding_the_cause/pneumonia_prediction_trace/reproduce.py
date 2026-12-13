"""Trace one held-out X-ray using the existing Streamlit classifiers.

From the project folder:
    PYTHONPATH=. ../.venv/bin/python -B research/02_finding_the_cause/pneumonia_prediction_trace/reproduce.py --dataset chest_xray
"""

import argparse
from contextlib import contextmanager
import csv
import hashlib
import json
from random import Random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
from PIL import Image, ImageFilter
import torch
from torch.nn.functional import normalize

from backend.clean_image import clean_xray
from backend.predict import PROBE_4_CLASSES, load_classifier
from frontend import prompt_classifiers as live

REPORT_DIR = Path(__file__).resolve().parent
OUT = REPORT_DIR
SELECTED_BLOCKS = (1, 9, 18, 27)
GRID = 4
TARGET = "Pneumonia"
CONTRAST = "Normal"


def write_csv(name, rows):
    with (OUT / name).open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def tensor_stats(tensor):
    tensor = tensor.detach().float().cpu()
    return {
        "shape": " × ".join(map(str, tensor.shape)),
        "mean": tensor.mean().item(),
        "rms": tensor.square().mean().sqrt().item(),
        "minimum": tensor.min().item(),
        "maximum": tensor.max().item(),
    }


@contextmanager
def trace(name, vision, traces, vectors, maps):
    """Record real tensors by observing layer outputs without altering them."""
    handles = []
    side = vision.config.image_size // vision.config.patch_size

    def register(stage, module, keep=False):
        def hook(_module, args, output):
            tensor = output[0] if isinstance(output, tuple) else output
            record = {"model": name, "stage": stage, **tensor_stats(tensor), "residual_change_rms": ""}
            if stage.startswith("Block ") and stage.split()[-1].isdigit():
                difference = tensor.float().cpu() - args[0].float().cpu()
                record["residual_change_rms"] = difference.square().mean().sqrt().item()
            traces.append(record)
            if keep:
                patches = tensor[0].float().cpu()
                vectors[f"{name}_{stage}"] = patches[(side // 2) * side + side // 2].numpy().copy()
                maps[stage] = patches.square().mean(dim=-1).sqrt().reshape(side, side).numpy()
        handles.append(module.register_forward_hook(hook))

    register("Patch and position embeddings", vision.embeddings, keep=True)
    for index, layer in enumerate(vision.encoder.layers, 1):
        register(f"Block {index}", layer, keep=index in SELECTED_BLOCKS)
    first = vision.encoder.layers[0]
    for name_part, module in (
        ("attention input norm", first.layer_norm1), ("attention output", first.self_attn),
        ("MLP input norm", first.layer_norm2), ("MLP expansion", first.mlp.fc1), ("MLP output", first.mlp),
    ):
        register(f"Block 1 {name_part}", module)
    register("Final layer norm", vision.post_layernorm, keep=True)
    if getattr(vision, "use_head", False):
        register("Attention pooled embedding", vision.head)
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


def processor_details(processor, original, cleaned, pixels):
    return {
        "original_size": list(original.size), "original_mode": original.mode,
        "before_model_resize": list(cleaned.size), "input_shape": list(pixels.shape),
        "pixel_min": float(pixels.min()), "pixel_max": float(pixels.max()),
        "resize": {"height": pixels.shape[-2], "width": pixels.shape[-1]}, "channel_mean": processor.image_mean,
        "channel_standard_deviation": processor.image_std,
        "rescale_factor": processor.rescale_factor,
    }


def to_image(pixels):
    # Both saved processors use RGB mean 0.5 and standard deviation 0.5.
    rgb = (pixels[0].float().cpu().permute(1, 2, 0) / 2 + 0.5).clamp(0, 1)
    return Image.fromarray((rgb.numpy() * 255).round().astype("uint8"))


def mask_boxes(height, width):
    return [
        (row, column, row * height // GRID, (row + 1) * height // GRID,
         column * width // GRID, (column + 1) * width // GRID)
        for row in range(GRID) for column in range(GRID)
    ]


def margin(scores):
    return scores[TARGET] - scores[CONTRAST]


def occlusion(name, pixels, forward, original):
    """Measure the original margin minus the masked margin for fixed image cells."""
    _, _, height, width = pixels.shape
    image = to_image(pixels)
    mean = pixels.mean(dim=(2, 3), keepdim=True)
    blur = np.array(image.filter(ImageFilter.GaussianBlur(radius=min(width, height) / 30)))
    blurred = torch.as_tensor(blur).permute(2, 0, 1)[None].float() / 127.5 - 1
    records = []
    heatmaps = {}
    for method, replacement in (("Image mean", mean), ("Local blur", blurred)):
        values = []
        for row, col, y0, y1, x0, x1 in mask_boxes(height, width):
            masked = pixels.clone()
            masked[:, :, y0:y1, x0:x1] = (
                replacement if method == "Image mean" else replacement[:, :, y0:y1, x0:x1]
            )
            scores = forward(masked)
            change = margin(original) - margin(scores)
            values.append(change)
            records.append({
                "model": name, "replacement": method, "row_from_top": row + 1,
                "column_from_left": col + 1, "pixel_x0": x0, "pixel_y0": y0,
                "pixel_x1_exclusive": x1, "pixel_y1_exclusive": y1,
                "pneumonia_score_after_mask": scores[TARGET], "normal_score_after_mask": scores[CONTRAST],
                "margin_drop": change,
            })
        heatmaps[method] = np.asarray(values).reshape(GRID, GRID)
        print(f"{name}: {method} attribution complete.", flush=True)
    return records, heatmaps


def head_contributions(name, probe, classes, head_input, logits):
    normal, pneumonia = classes.index(CONTRAST), classes.index(TARGET)
    weight_gap = probe.weight[pneumonia] - probe.weight[normal]
    bias_gap = (probe.bias[pneumonia] - probe.bias[normal]).item()
    terms = (weight_gap * head_input[0]).float().cpu().numpy()
    gap = float(logits[pneumonia] - logits[normal])
    assert np.isclose(float(terms.sum()) + bias_gap, gap, atol=5e-5)
    return {
        "probe_pneumonia_minus_normal_logit": gap,
        "bias_difference": bias_gap,
        "sum_of_embedding_contributions": float(terms.sum()),
        "largest_absolute_dimensions": [
            {"dimension_zero_based": int(i), "contribution": float(terms[i])}
            for i in np.argsort(-abs(terms))[:5]
        ],
    }, terms


def make_figures(original, cleaned, views, activations, heatmaps, patch_map):
    figure, axes = plt.subplots(1, 4, figsize=(12, 4), layout="constrained")
    for axis, title, image in zip(axes, ("Uploaded image", "MedSigLIP after crop", "MedSigLIP 448 px", "MedGemma 896 px"),
                                  (original, cleaned, *views.values())):
        axis.imshow(image)
        axis.set_title(title)
        axis.axis("off")
    figure.savefig(OUT / "preprocessing.png", dpi=160)
    plt.close(figure)

    figure, axes = plt.subplots(2, 5, figsize=(13, 5), layout="constrained")
    for row, (name, stages) in enumerate(activations.items()):
        for index, stage in enumerate(("Patch and position embeddings", *(f"Block {n}" for n in SELECTED_BLOCKS))):
            axis = axes[row, index]
            order = stages[stage].argsort(axis=None).argsort().reshape(stages[stage].shape)
            axis.imshow(order / (order.size - 1), cmap="viridis", vmin=0, vmax=1, interpolation="nearest")
            axis.set_title(f"{name} · {stage}" if index else f"{name} · Input patches", fontsize=10)
            axis.axis("off")
    figure.suptitle("Relative patch activation strength within each layer · darkness to brightness shows rank")
    figure.savefig(OUT / "feature_maps.png", dpi=170)
    plt.close(figure)

    figure, axes = plt.subplots(2, 2, figsize=(9, 9), layout="constrained")
    for row, (name, maps) in enumerate(heatmaps.items()):
        max_change = max(abs(values).max() for values in maps.values()) or 1.0
        for column, (method, values) in enumerate(maps.items()):
            axis = axes[row, column]
            axis.imshow(views[name], extent=(0, GRID, GRID, 0))
            overlay = axis.imshow(values, cmap="RdBu_r", norm=TwoSlopeNorm(0, -max_change, max_change),
                                  alpha=0.60, interpolation="nearest", extent=(0, GRID, GRID, 0))
            axis.set_title(f"{name} · {method}")
            axis.set_xticks(np.arange(0.5, GRID), range(1, GRID + 1))
            axis.set_yticks(np.arange(0.5, GRID), range(1, GRID + 1))
            axis.set(xlabel="Column from left", ylabel="Row from top")
        figure.colorbar(overlay, ax=axes[row], shrink=0.74, label="Drop in Pneumonia minus Normal score")
    figure.savefig(OUT / "occlusion_maps.png", dpi=160)
    plt.close(figure)

    figure, axes = plt.subplots(1, 2, figsize=(9, 4.3), layout="constrained")
    axes[0].imshow(views["MedGemma"])
    axes[0].set_title("MedGemma input")
    bound = abs(patch_map).max() or 1.0
    image = axes[1].imshow(patch_map, cmap="RdBu_r", vmin=-bound, vmax=bound, interpolation="nearest")
    axes[1].set_title("Signed contributions of final patch tokens")
    figure.colorbar(image, ax=axes[1], label="Contribution to Pneumonia minus Normal logit")
    for axis in axes:
        axis.axis("off")
    figure.savefig(OUT / "medgemma_patch_contributions.png", dpi=160)
    plt.close(figure)


def select_image(dataset):
    """Pick before reading any predicted labels; preserve the original test split."""
    rng = Random(42)
    if dataset == "chest_xray":
        roster = REPORT_DIR.parents[2] / "research/01_old_experiment/medgemma_first_head/dataset_splits.csv"
        with roster.open(newline="") as file:
            candidates = sorted(row["path"] for row in csv.DictReader(file)
                                if row["split"] == "Testing" and row["label"] == TARGET)
        return Path(rng.choice(candidates)), len(candidates), None
    source = REPORT_DIR.parents[2] / "data/external/IU_Indiana"
    with (source / "labels.csv").open(newline="") as file:
        candidates = sorted((row for row in csv.DictReader(file) if row["label"] == TARGET),
                            key=lambda row: row["relative_path"])
    row = rng.choice(candidates)
    path = source / row["relative_path"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == row["sha256"]
    return path, len(candidates), {"findings": row["report_findings"], "mesh": row["mesh_major"]}


@torch.inference_mode()
def main():
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("chest_xray", "iu_indiana"), required=True)
    args = parser.parse_args()
    OUT = REPORT_DIR / args.dataset
    OUT.mkdir(exist_ok=True)
    path, candidate_count, source_report = select_image(args.dataset)
    with Image.open(path) as file:
        source_mode = file.mode
        original = file.convert("RGB")
    cleaned = clean_xray(original)
    print(f"Random selection: {path.name} from {candidate_count} Pneumonia photos.", flush=True)

    sig = load_classifier(PROBE_4_CLASSES)
    sig_model = sig["model"]
    sig_vision = sig_model.vision_model
    gem_probe, gem_vision, gem_processor, gem_device, gem_classes = live.load_medgemma_classifier()
    sig_text = live.medsiglip_text_features(sig, live.DEFAULT_PROMPT, None)
    app_embedding = live.medsiglip_image_features(sig, [cleaned], normalize_on_cpu=True)

    sig_processor = sig["processor"]
    sig_pixels = sig_processor(images=[cleaned], return_tensors="pt")["pixel_values"]
    gem_pixels = gem_processor(images=original, do_pan_and_scan=False, return_tensors="pt")["pixel_values"]

    def sig_output(pixels):
        result = sig_model.get_image_features(pixel_values=pixels.to(sig_model.device, sig["number_type"]))
        raw = result.pooler_output.float().cpu()
        vector = normalize(raw, dim=1)
        head_input = (vector - sig["mean"]) / sig["std"]
        logits, probe, similarities, prompt = live.medsiglip_scores(sig, vector, sig_text)
        scores = dict(zip(sig["classes"], ((probe + prompt) / 2)[0].tolist()))
        return scores, raw, vector, head_input, logits[0], probe[0], similarities[0], prompt[0]

    def gem_output(pixels):
        hidden = gem_vision(pixel_values=pixels.to(gem_device)).last_hidden_state.float()
        raw = hidden.mean(dim=1)
        vector = normalize(raw, dim=1).cpu()
        logits = gem_probe(vector)[0]
        scores = dict(zip(gem_classes, logits.softmax(dim=0).tolist()))
        return scores, raw.cpu(), vector, logits, hidden.cpu()

    traces, vectors = [], {}
    activations = {"MedSigLIP": {}, "MedGemma": {}}
    with trace("MedSigLIP", sig_vision, traces, vectors, activations["MedSigLIP"]):
        sig_scores, sig_raw, sig_embedding, sig_scaled, sig_logits, sig_probe, sims, sig_prompt = sig_output(sig_pixels)
    with trace("MedGemma", gem_vision, traces, vectors, activations["MedGemma"]):
        gem_scores, gem_raw, gem_embedding, gem_logits, gem_hidden = gem_output(gem_pixels)

    # Confirm the instrumentation reproduces the predictions displayed in Streamlit.
    sig_live = live.predict_medsiglip(sig, original, live.DEFAULT_PROMPT, image_features=app_embedding, details=True)
    gem_live = live.predict_medgemma((gem_probe, gem_vision, gem_processor, gem_device, gem_classes),
                                   original, details=True)
    for actual, reference in ((sig_scores, sig_live), (gem_scores, gem_live)):
        assert reference["label"] == max(actual, key=actual.get)
        for label in actual:
            assert np.isclose(actual[label], reference["scores"][label], atol=5e-6)

    sig_gap, sig_terms = head_contributions("MedSigLIP", sig["probe"], sig["classes"], sig_scaled, sig_logits)
    gem_gap, gem_terms = head_contributions("MedGemma", gem_probe, gem_classes, gem_embedding, gem_logits)
    weight_gap = gem_probe.weight[gem_classes.index(TARGET)] - gem_probe.weight[gem_classes.index(CONTRAST)]
    spatial = (gem_hidden[0] @ weight_gap) / (gem_hidden.shape[1] * gem_raw.norm())
    assert np.isclose(spatial.sum().item(), gem_gap["sum_of_embedding_contributions"], atol=5e-6)
    patch_map = spatial.reshape(64, 64).numpy()

    write_csv("layer_outputs.csv", traces)
    for tensor_name, tensor in (
        ("medsiglip_pooled", sig_raw), ("medsiglip_normalized", sig_embedding), ("medsiglip_head_input", sig_scaled),
        ("medgemma_mean_pooled", gem_raw), ("medgemma_normalized", gem_embedding),
        ("medsiglip_text_vectors", sig_text), ("medgemma_final_patch_contributions", torch.from_numpy(patch_map)),
    ):
        vectors[tensor_name] = tensor.float().cpu().numpy().copy()
    for name, stages in activations.items():
        for stage, values in stages.items():
            vectors[f"{name}_{stage}_patch_rms"] = values
    np.savez_compressed(OUT / "intermediate_vectors.npz", **vectors)
    write_csv("embedding_contributions.csv", [
        {"dimension_zero_based": i, "medsiglip_probe_logit_contribution": float(sig_terms[i]),
         "medgemma_logit_contribution": float(gem_terms[i])}
        for i in range(len(sig_terms))
    ])

    sig_rows, sig_heatmaps = occlusion("MedSigLIP", sig_pixels, lambda x: sig_output(x)[0], sig_scores)
    gem_rows, gem_heatmaps = occlusion("MedGemma", gem_pixels, lambda x: gem_output(x)[0], gem_scores)
    write_csv("occlusion_region_scores.csv", sig_rows + gem_rows)
    make_figures(original, cleaned, {"MedSigLIP": to_image(sig_pixels), "MedGemma": to_image(gem_pixels)},
                 activations, {"MedSigLIP": sig_heatmaps, "MedGemma": gem_heatmaps}, patch_map)

    def best_regions(rows):
        return {method: sorted((row for row in rows if row["replacement"] == method),
                               key=lambda row: row["margin_drop"], reverse=True)[:3]
                for method in ("Image mean", "Local blur")}

    report = {
        "image_path": str(path), "image_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "original_file_mode": source_mode, "dataset_label": TARGET,
        "dataset": args.dataset, "seed": 42, "pneumonia_candidates": candidate_count,
        "selection": "Random choice from sorted Pneumonia images before scoring either model.",
        "source_report": source_report,
        "torch": str(torch.__version__), "devices": [str(sig_model.device), str(gem_device)],
        "model_weights_and_prompts_unchanged": True,
        "weights_sha256": {
            "medsiglip_probe": hashlib.sha256(PROBE_4_CLASSES.read_bytes()).hexdigest(),
            "medgemma_probe": hashlib.sha256(live.MEDGEMMA_CHECKPOINT.read_bytes()).hexdigest(),
        },
        "MedSigLIP": {
            "preprocessing": processor_details(sig_processor.image_processor, original, cleaned, sig_pixels),
            "predicted_label": sig_live["label"], "model_score": sig_scores, "pneumonia_minus_normal_score": margin(sig_scores),
            "score_breakdown": sig_live["raw_scores"], "text_input": [
                f"{live.config.CLASS_DESCRIPTIONS[label]}\n{live.DEFAULT_PROMPT}" for label in sig["classes"]
            ],
            "similarity_logit_scale": sig_model.logit_scale.float().exp().item(),
            "head_gap": sig_gap, "top_occlusion_regions": best_regions(sig_rows),
        },
        "MedGemma": {
            "preprocessing": processor_details(gem_processor, original, original, gem_pixels),
            "predicted_label": gem_live["label"], "model_score": gem_scores, "pneumonia_minus_normal_score": margin(gem_scores),
            "score_breakdown": gem_live["raw_response"], "head_gap": gem_gap,
            "sum_of_patch_logit_contributions": spatial.sum().item(),
            "top_occlusion_regions": best_regions(gem_rows),
        },
    }
    (OUT / "measurements.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("Saved", OUT, flush=True)


if __name__ == "__main__":
    main()
