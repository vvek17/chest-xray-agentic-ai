"""Compare the three correctly classified IU cases to their nearest original images."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image
import torch

from reproduce import Gemma, Siglip, image_blur, read_csv

OUT = Path(__file__).resolve().parent
SIDE_BY_IMAGE = {
    "CXR2547_IM-1055-4004.png": "right",
    "CXR3824_IM-1931-1001.png": "bilateral",
}


def rectangles(side):
    """Select the report side, using the usual frontal display convention."""
    left, right = (0.12, 0.48), (0.52, 0.88)
    spans = {"right": (left,), "left": (right,), "bilateral": (left, right)}[side]
    result = {
        "lower_report_side": [(x0, 0.52, x1, 0.83) for x0, x1 in spans],
        "upper_same_side": [(x0, 0.15, x1, 0.46) for x0, x1 in spans],
    }
    if side != "bilateral":
        result["lower_opposite_side"] = [(1 - x1, 0.52, 1 - x0, 0.83) for x0, x1 in spans]
    return result


@torch.inference_mode()
def region_scores(model, row, regions, recorded):
    with Image.open(row["path"]) as image:
        pixels = model.pixels(model.views(image.convert("RGB"))[0]).float().cpu()
    blurred = image_blur(pixels)
    _, _, height, width = pixels.shape
    index = model.classes.index("Pneumonia")

    def score(value):
        return float(model.evaluate(value)[2][0, index])

    baseline = score(pixels)
    recorded_score = float(recorded["pneumonia_score"])
    assert np.isclose(baseline, recorded_score, atol=1e-5), (row["image"], baseline, recorded_score)
    scores = {"baseline": baseline, "top_label": recorded["top_label"]}
    for name, boxes in regions.items():
        masked = pixels.clone()
        for x0, y0, x1, y1 in boxes:
            x0, x1 = round(width * x0), round(width * x1)
            y0, y1 = round(height * y0), round(height * y1)
            masked[:, :, y0:y1, x0:x1] = blurred[:, :, y0:y1, x0:x1]
        scores[name] = score(masked)
    return scores, (pixels[0].permute(1, 2, 0).numpy() / 2 + .5).clip(0, 1)


@torch.inference_mode()
def main():
    print("MPS available:", torch.backends.mps.is_available(), flush=True)
    cohort = read_csv(OUT / "cohort.csv")
    original = [index for index, row in enumerate(cohort) if row["source"] == "Chest_X-ray"]
    external = [index for index, row in enumerate(cohort) if row["source"] == "IU_Indiana"]
    records, images = [], []
    for name, factory in (("MedSigLIP", Siglip), ("MedGemma", Gemma)):
        stem = name.lower()
        rows = read_csv(OUT / f"{stem}_conditions.csv")
        baseline = {row["image"]: row for row in rows if row["condition"] == "baseline"}
        assert list(baseline) == [row["image"] for row in cohort]
        with np.load(OUT / f"{stem}_embeddings.npz", allow_pickle=False) as saved:
            vectors = saved["vectors"]
        similarities = vectors[external] @ vectors[original].T
        model = factory()
        for index, candidate in enumerate(external):
            iu = cohort[candidate]
            saved = baseline[iu["image"]]
            if saved["pneumonia_top"] != "True":
                continue
            best = int(np.argmax(similarities[index]))
            match = cohort[original[best]]
            # CXR808 is marked LT LAT (left lateral). Front-view coordinates do not transfer.
            side = SIDE_BY_IMAGE.get(iu["image"])
            regions = rectangles(side) if side else {}
            record = {
                "model": name, "IU": iu["image"], "original": match["image"],
                "IU_report_terms": iu["mesh_terms"],
                "IU_view": "frontal" if side else "left lateral (LT LAT marker)",
                "original_view": "frontal",
                "nearest_original_cosine": float(similarities[index, best]),
                "nearest_original_cosine_rank_among_IU": int(np.sum(similarities.max(axis=1) > similarities[index, best])) + 1,
                "IU_classifier_pneumonia_minus_normal_logit": float(saved["probe_pneumonia_minus_normal_logit"]),
                "original_classifier_pneumonia_minus_normal_logit": float(baseline[match["image"]]["probe_pneumonia_minus_normal_logit"]),
            }
            pair_images = []
            for source, row in (("IU", iu), ("original", match)):
                scores, image = region_scores(model, row, regions, baseline[row["image"]])
                record[f"{source}_scores"] = scores
                pair_images.append(image)
            records.append(record)
            images.append((pair_images, regions))
            print(name, iu["image"], match["image"], flush=True)
        del model

    assert len(records) == 3
    (OUT / "correct_IU_matches.json").write_text(json.dumps(records, indent=2) + "\n")
    figure, axes = plt.subplots(3, 2, figsize=(7.5, 10), layout="constrained")
    figure.suptitle("Three IU Pneumonia cases and their closest original images")
    for record, (pair_images, regions), row in zip(records, images, axes):
        for label, source, image, ax in zip(("IU", "original"), ("IU", "Original"), pair_images, row):
            ax.imshow(image, extent=(0, 1, 1, 0))
            view = " · side view" if label == "IU" and not regions else ""
            ax.set_title(f"{record['model']} · {source}{view}\n{record[label]}", fontsize=10)
            for name, color, style in (
                ("lower_report_side", "#f8aa42", "-"), ("upper_same_side", "#5ac3de", "--")
            ):
                for x0, y0, x1, y1 in regions.get(name, ()):
                    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=color, ls=style, lw=1.5))
            ax.axis("off")
    figure.supxlabel("Front-view pairs only · orange shows the lower test area and dashed blue the upper control", fontsize=9)
    figure.savefig(OUT / "correct_IU_matches.png", dpi=160)
    plt.close(figure)


if __name__ == "__main__":
    main()
