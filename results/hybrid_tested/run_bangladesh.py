"""Run the unchanged Agent review workflow locally on the audited test cohort."""

import csv
import fcntl
import json
from pathlib import Path
from time import perf_counter

from PIL import Image

from backend import conditional_review as review, xray_check as safety
from backend.clean_image import clean_xray
from frontend.agent_review import decode_upload
from frontend.prompt_classifiers import load_medgemma_classifier
from training.train_medgemma import file_sha256

OUT = Path(__file__).resolve().parent
MANIFEST = OUT / "bangladesh_selected_manifest.csv"
RAW = OUT / "bangladesh_pipeline_results.jsonl"


def identity():
    files = [
        MANIFEST, Path(review.__file__), Path(safety.__file__),
        review.EVALUATION / "controller_validation_policy.json",
        review.EVALUATION / "independent_validation_metrics.json",
        *review.CHECKPOINTS.values(),
    ]
    fingerprints = {str(path): file_sha256(path) for path in files}
    target = OUT / "bangladesh_run_identity.json"
    if target.exists() and json.loads(target.read_text()) != fingerprints:
        raise ValueError("A model, rule, or the sampled images changed after the run started.")
    if not target.exists():
        target.write_text(json.dumps(fingerprints, indent=2) + "\n")


def completed_rows():
    if not RAW.exists():
        return {}
    rows = [json.loads(line) for line in RAW.read_text().splitlines()]
    done = {row["file"]: row for row in rows}
    if len(done) != len(rows):
        raise ValueError("Duplicate entries in existing batch results.")
    return done


def run():
    with MANIFEST.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 200 and len({r["group_id"] for r in rows}) == 200
    assert sum(r["reference_label"] == "Normal" for r in rows) == 100
    identity()
    done = completed_rows()
    if done.keys() - {row["file"] for row in rows}:
        raise ValueError("Unexpected image in the recorded batch.")
    for row in rows:
        if file_sha256(Path(row["path"])) != row["sha256"]:
            raise ValueError(f"Image changed: {row['path']}")
    if len(done) == len(rows):
        print("All 200 results already exist.", flush=True)
        return

    policy, validation = review.load_reference()
    heads = review.load_heads()
    checker = safety.load_checker()
    medgemma = load_medgemma_classifier()
    print("Vision encoders loaded on", medgemma[3], flush=True)
    classifiers = {
        "MedSigLIP": lambda image: review.classify_siglip(image, checker, heads),
        "MedGemma": lambda image: review.classify_gemma(image, medgemma, heads),
    }

    def check_agreement(original):
        # Streamlit uses the same checker and applies its initial cleaning before
        # the checker's own cleaning. Use the already loaded checker here.
        return safety.check_xray(checker, clean_xray(original))

    generator = None

    def generate(original):
        nonlocal generator
        if generator is None:
            generator = review.load_generator()
        return review.generate_analysis(generator, original)

    with RAW.open("a", encoding="utf-8", buffering=1) as output:
        for index, row in enumerate(rows, 1):
            if row["file"] in done:
                continue
            image = decode_upload(Path(row["path"]).read_bytes())
            start = perf_counter()
            # Ground-truth labels are added to the saved record after inference.
            # Neither the classifier nor the generator receives them.
            result = review.run_review(image, classifiers, policy, validation, check_agreement, generate)
            output.write(json.dumps({**row, "pipeline": result, "seconds": perf_counter() - start}, allow_nan=False) + "\n")
            preds = "/".join(entry["label"] for entry in result["predictions"].values())
            print(f"{index:03d}/200 {preds} -> {result['decision']} "
                  f"analysis={result['additional_analysis_status']} {perf_counter() - start:.1f}s", flush=True)


if __name__ == "__main__":
    with (OUT / ".bangladesh.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run()
