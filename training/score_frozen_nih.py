"""Score frozen MedSigLIP on the NIH development and validation splits."""

import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from PIL import Image

from backend import config
from backend.clean_image import clean_xray
from backend.medsiglip import MODEL_NAME, TEXTS, load_zero_shot, zero_shot_scores

ROOT = config.PROJECT_ROOT
MANIFESTS = ROOT / "data/external/NIH_development/manifests"
OUT = ROOT / "outputs/frozen_nih_threshold"
SPLITS = ("dev", "validation")
SEED = 42
CSV_FIELDS = [
    "image_id", "patient_id", "path", "true_label", "image_sha256",
    "sim_normal", "sim_pneumonia", "siglip_score", "siglip_nonfinite",
    "siglip_status", "siglip_error",
]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def atomic_json(path, value):
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_csv(path, rows, fields):
    with NamedTemporaryFile(mode="w", newline="", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
            handle.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def read_scores(split):
    rows = read_csv(OUT / f"{split}_scores.csv")
    expected = read_csv(MANIFESTS / f"{split}.csv")
    assert [(r["image_id"], r["true_label"]) for r in rows] == [(r["image_id"], r["true_label"]) for r in expected]
    assert len(rows) == len({r["image_id"] for r in rows}) == 200
    assert all(r["siglip_status"] == "ok" for r in rows)
    labels = np.array([int(r["true_label"] == "Pneumonia") for r in rows])
    scores = np.array([float(r["siglip_score"]) for r in rows])
    assert labels.sum() == 100
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite MedSigLIP scores")
    return rows, labels, scores


def image_path(case):
    return MANIFESTS.parent / "images" / Path(case["path"]).name


def load_cases():
    # Validate metadata without opening the final images or importing their old scores.
    plan = json.loads((MANIFESTS / "split_plan.json").read_text())
    final_rows = read_csv(MANIFESTS / "final_test.csv")
    assert final_rows == plan["splits"]["final_test"]
    final_ids = {r["image_id"] for r in final_rows}
    final_patients = {int(r["patient_id"]) for r in final_rows}
    parts = {}
    seen_ids, seen_patients = set(), set()
    for split in SPLITS:
        rows = read_csv(MANIFESTS / f"{split}.csv")
        assert rows == plan["splits"][split]
        assert Counter(r["true_label"] for r in rows) == {"Normal": 100, "Pneumonia": 100}
        ids = {r["image_id"] for r in rows}
        patients = {int(r["patient_id"]) for r in rows}
        assert len(ids) == len(rows) and not ids & (seen_ids | final_ids)
        assert not patients & (seen_patients | final_patients)
        seen_ids |= ids
        seen_patients |= patients
        parts[split] = rows
    return parts


def scoring_protocol():
    sources = ("training/score_frozen_nih.py", "backend/medsiglip.py", "backend/clean_image.py", "backend/config.py")
    return {
        "step": 1, "seed": SEED, "model": MODEL_NAME, "medsiglip_texts": list(TEXTS),
        "split_hashes": {split: digest(MANIFESTS / f"{split}.csv") for split in SPLITS},
        "source_hashes": {name: digest(ROOT / name) for name in sources},
        "score_definition": "Cosine similarity to Pneumonia minus cosine similarity to Normal",
        "final_test_inference": False,
    }


def verify_protocol():
    saved = json.loads((OUT / "step1_protocol.json").read_text())
    if saved != scoring_protocol():
        raise RuntimeError("Frozen scoring definition or split manifest changed")
    return saved


def cache_record(split, case):
    path = OUT / "cache" / split / f"{case['image_id']}_siglip.json"
    if not path.exists():
        return path, None
    record = json.loads(path.read_text())
    if record["image_id"] != case["image_id"] or record["image_sha256"] != digest(image_path(case)):
        raise ValueError(f"Cached score does not match image {case['image_id']}")
    return path, record


def score_cases(split, cases):
    """Reuse verified cache entries and retry failed entries with the frozen runtime."""
    runtime_path = OUT / "model_runtime.json"
    runtime = json.loads(runtime_path.read_text()) if runtime_path.exists() else None
    zero_shot = None
    rows = []
    for case in cases:
        path, record = cache_record(split, case)
        if record is None or record["status"] != "ok":
            if zero_shot is None:
                zero_shot = load_zero_shot(revision=runtime["medsiglip_revision"] if runtime else None)
                actual = {
                    "device": config.DEVICE,
                    "medsiglip_revision": getattr(zero_shot["model"].config, "_commit_hash", None),
                    "medsiglip_dtype": str(zero_shot["dtype"]),
                }
                if runtime is not None and runtime != actual:
                    raise RuntimeError("Model runtime/revision differs from cached scoring")
                if runtime is None:
                    atomic_json(runtime_path, actual)
                    runtime = actual
            original_path = image_path(case)
            record = {"image_id": case["image_id"], "image_sha256": digest(original_path)}
            path.parent.mkdir(parents=True, exist_ok=True)
            try:
                with Image.open(original_path) as original:
                    scores = zero_shot_scores(zero_shot, clean_xray(original.convert("RGB")))
                record.update(status="ok", sim_normal=scores["Normal"], sim_pneumonia=scores["Pneumonia"],
                              siglip_score=scores["Pneumonia"] - scores["Normal"])
            except Exception as error:
                record.update(status="error", error=f"{type(error).__name__}: {error}")
                atomic_json(path, record)
                raise
            atomic_json(path, record)
        score = record.get("siglip_score")
        rows.append({
            **{key: case[key] for key in ("image_id", "patient_id", "path", "true_label")},
            "image_sha256": record["image_sha256"], "sim_normal": record.get("sim_normal"),
            "sim_pneumonia": record.get("sim_pneumonia"), "siglip_score": score,
            "siglip_nonfinite": score is None or not math.isfinite(score),
            "siglip_status": record["status"], "siglip_error": record.get("error", ""),
        })
    return rows


def main():
    parts = load_cases()
    OUT.mkdir(parents=True, exist_ok=True)
    protocol_path = OUT / "step1_protocol.json"
    if protocol_path.exists():
        verify_protocol()
    else:
        atomic_json(protocol_path, scoring_protocol())
    summary = {}
    for split, cases in parts.items():
        destination = OUT / f"{split}_scores.csv"
        if destination.exists():
            rows = read_csv(destination)
        else:
            rows = score_cases(split, cases)
            write_csv(destination, rows, CSV_FIELDS)
        if [(row["image_id"], row["true_label"]) for row in rows] != [
            (case["image_id"], case["true_label"]) for case in cases
        ]:
            raise ValueError(f"Saved {split} scores do not match the frozen manifest")
        summary[split] = {
            "expected": len(cases), "completed": len(rows),
            "class_counts": dict(Counter(row["true_label"] for row in rows)),
            "siglip_nonfinite": sum(str(row["siglip_nonfinite"]) == "True" for row in rows),
            "errors": sum(row["siglip_status"] != "ok" for row in rows),
        }
    summary_path = OUT / "step1_summary.json"
    if not summary_path.exists():
        atomic_json(summary_path, summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
