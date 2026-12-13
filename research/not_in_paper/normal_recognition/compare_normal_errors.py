"""Measure the images behind the original Bangladesh false Pneumonia calls."""

import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

OUT = Path(__file__).resolve().parent
INPUT = OUT.parents[1] / "08_final_test_bangladesh" / "first_run" / "bangladesh_pipeline_results.jsonl"
FEATURES = ("mean_brightness", "brightness_contrast", "visible_column_fraction", "edge_strength")


def properties(path):
    with Image.open(path) as image:
        # Measure the publisher's visible region without its uniform outer margin.
        cropped = image.convert("L").crop((160, 0, 1120, 720))
        pixels = np.asarray(cropped, dtype=np.float32) / 255
    return dict(zip(FEATURES, (
        float(pixels.mean()), float(pixels.std()), float((pixels.std(axis=0) > 5/255).mean()),
        float(np.abs(np.diff(pixels, axis=1)).mean() + np.abs(np.diff(pixels, axis=0)).mean()),
    ), strict=True))


def main():
    source = [json.loads(raw) for raw in INPUT.read_text().splitlines()]
    rows = []
    for row in source:
        if row["reference_label"] != "Normal":
            continue
        classifiers = row["pipeline"]["predictions"]
        rows.append({"file": row["file"], **properties(row["path"]),
                     **{name: classifiers[name]["label"] for name in ("MedSigLIP", "MedGemma")}})
    assert len(rows) == 100
    with (OUT / "original_normal_image_properties.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary = {}
    for model in ("MedSigLIP", "MedGemma"):
        summary[model] = {}
        for prediction in ("Normal", "Pneumonia"):
            batch = [r for r in rows if r[model] == prediction]
            summary[model][prediction] = {
                "count": len(batch), **{key: float(np.mean([r[key] for r in batch])) for key in FEATURES},
            }
    (OUT / "original_normal_image_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
