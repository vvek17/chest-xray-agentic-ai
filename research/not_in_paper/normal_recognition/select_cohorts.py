"""Select fresh Bangladesh groups for the binary Normal-recognition experiment."""

from collections import Counter, defaultdict
import csv
from hashlib import file_digest
import json
from pathlib import Path
import random
import shutil
from tempfile import TemporaryDirectory

from backend.research_code import load
audit = load("research/08_final_test_bangladesh/first_run/select_bangladesh.py", "select_bangladesh")

OUT = Path(__file__).resolve().parent
SEED = 42
QUOTA = 50
PHASES = {"validation": "Validation", "holdout": "Training"}


def sha(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def select():
    manifest = OUT / "selected_images.csv"
    if manifest.exists():
        raise FileExistsError(manifest)
    groups_prior, hashes_prior = set(), set()
    with (audit.OUT / "bangladesh_selected_manifest.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            groups_prior.add(row["group_id"])
            hashes_prior.add(row["sha256"])

    rng = random.Random(SEED)
    with TemporaryDirectory(prefix="bangladesh-normal-") as scratch:
        source, records = audit.extract_archive(Path(scratch))
        # Use existing image-overlap checks rather than adding a new definition of duplicate.
        previous = audit.index_previous()
        counts = {}
        stage, fingerprint = [], []
        for phase, split in PHASES.items():
            for label in audit.LABELS:
                grouped = defaultdict(list)
                for row in records:
                    if (row["split"] == split and row["label"] == label and not row["exact_duplicate_of"]
                            and row["group_has_both_labels"] == "no" and row["group_id"] not in groups_prior):
                        grouped[row["group_id"]].append(row)
                eligible = sorted(grouped)
                rng.shuffle(eligible)
                selected = 0
                for group in eligible:
                    # Use one representative of each publisher group.
                    row = min(grouped[group], key=lambda entry: entry["file"])
                    image = source / row["file"]
                    sentinel = audit.compare_candidate(image, row, previous)
                    fingerprint.append({"phase": phase, **sentinel})
                    if sentinel["overlap_reason"] or sentinel["sha256"] in hashes_prior:
                        continue
                    destination = OUT / "images" / phase / label / image.name
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    if destination.exists() and sha(destination) != sentinel["sha256"]:
                        raise ValueError(f"Existing image is different: {destination}")
                    if not destination.exists():
                        shutil.copyfile(image, destination)
                    stage.append({
                        "phase": phase, "publisher_split": split, "reference_label": label,
                        "group_id": group, "publisher_file": row["file"], "path": str(destination),
                        "sha256": sentinel["sha256"], "pixel_sha256": sentinel["pixel_sha256"],
                    })
                    selected += 1
                    if selected == QUOTA:
                        break
                if selected != QUOTA:
                    raise ValueError(f"Only {selected} eligible {phase} {label} cases.")
                counts[f"{phase}/{label}"] = selected
        for field in ("group_id", "sha256", "pixel_sha256"):
            assert len({row[field] for row in stage}) == len(stage)
        # Write the sample last so it also marks a completed audit.
        audit.write_csv(OUT / "overlap_checks.csv", fingerprint)
        (OUT / "data_audit.json").write_text(json.dumps({
            "seed": SEED, "counts": counts, "archive_sha256": sha(audit.ARCHIVE),
            "publisher_splits_used_as_holdouts": PHASES,
            "prior_distinct_file_hashes_screened": len(previous[0]),
            "prior_unreadable": previous[-1],
            "overlap_candidates_skipped": sum(bool(r["overlap_reason"]) for r in fingerprint),
            "prior_bangladesh_test_groups_excluded": len(groups_prior),
        }, indent=2) + "\n")
        audit.write_csv(manifest, stage)
        print("Verified both samples:", counts, flush=True)


if __name__ == "__main__":
    select()
