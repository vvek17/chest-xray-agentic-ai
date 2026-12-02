"""Verify the downloaded archive, screen prior-image overlap, and select test images."""

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import random
import shutil
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
from PIL import Image
from scipy.fft import dctn


OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
ARCHIVE = Path.home() / "Downloads/Bangladeshi_Chest_XRay_Pneumonia_Dataset.zip"
DEST = ROOT / "Hybrid_Tested_Dataset_Bangladesh"
LABELS = ("Normal", "Pneumonia")
SEED = 42
SOURCES = (
    ROOT.parent / "Chest_X-ray", ROOT / "data/processed", ROOT / "data/new_distribution",
    ROOT.parent / "Chest_X-ray_Multisource", ROOT.parent / "Chest_X-ray_Multisource_v2",
    ROOT / "data/external", ROOT.parent / "Chest_X-ray_Independent_IU",
    ROOT.parent / "Chest_X-ray_CheXpert_Unseen",
)
IMAGE_TYPES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def file_digests(path):
    data = path.read_bytes()
    return hashlib.sha256(data).hexdigest(), hashlib.md5(data).hexdigest()


def perceptual_hash(thumbnail):
    coefficients = dctn(thumbnail)[:8, :8]
    bits = coefficients > np.median(coefficients)
    return int.from_bytes(np.packbits(bits.reshape(-1)).tobytes(), "big")


def image_fingerprint(path):
    """Compare exact pixels plus small fingerprints before and after border removal."""
    with Image.open(path) as image:
        gray = image.convert("L")
        exact_pixels = hashlib.sha256(str(gray.size).encode() + gray.tobytes()).hexdigest()
        small = gray.resize((128, 128), Image.Resampling.LANCZOS)
        values = np.asarray(small, dtype=np.float32)
        rows = np.flatnonzero(values.std(axis=1) >= 5)
        columns = np.flatnonzero(values.std(axis=0) >= 5)
        crop = small
        if len(rows) and len(columns):
            crop = small.crop((int(columns[0]), int(rows[0]), int(columns[-1]) + 1, int(rows[-1]) + 1))
        images = [np.asarray(im.resize((64, 64), Image.Resampling.LANCZOS), dtype=np.float32) for im in (small, crop)]
        hashes = [perceptual_hash(pixels) for pixels in images]
        vectors = np.stack([pixels.ravel() - pixels.mean() for pixels in images])
        scales = np.linalg.norm(vectors, axis=1, keepdims=True)
        vectors = vectors / np.maximum(scales, 1)
    return exact_pixels, hashes, vectors


def index_previous():
    """Index local data already used for model development or evaluation."""
    paths = sorted({p.resolve() for source in SOURCES for p in source.rglob("*") if p.suffix.lower() in IMAGE_TYPES and p.is_file()})
    by_sha, by_md5, exact, staged, unreadable = {}, {}, {}, [], []
    with ThreadPoolExecutor(max_workers=5) as pool:
        for path, (sha, md5) in zip(paths, pool.map(file_digests, paths), strict=True):
            by_md5.setdefault(md5, str(path))
            if sha not in by_sha:
                by_sha[sha] = str(path)
                staged.append(path)

        def inspect(path):
            try:
                return image_fingerprint(path)
            except (OSError, ValueError, Image.DecompressionBombError) as error:
                return f"{type(error).__name__}: {error}"

        names, hashes, vectors = [], [], []
        for i, (path, fingerprint) in enumerate(zip(staged, pool.map(inspect, staged), strict=True), start=1):
            if isinstance(fingerprint, str):
                unreadable.append({"file": str(path), "error": fingerprint})
            else:
                decoded, fingerprints, px = fingerprint
                exact.setdefault(decoded, str(path))
                names.extend([str(path)] * 2)
                hashes.extend(fingerprints)
                vectors.extend(px)
            if i % 5000 == 0 or i == len(staged):
                print(f"Indexed {i}/{len(staged)} distinct prior files.", flush=True)
    return by_sha, by_md5, exact, names, np.array(hashes, dtype=np.uint64), np.stack(vectors), len(paths), unreadable


def extract_archive(folder):
    """Keep extraction local and require exact agreement between paths and labels."""
    with ZipFile(ARCHIVE) as archive:
        seen = set()
        for entry in archive.infolist():
            relative = PurePosixPath(entry.filename)
            if (relative.is_absolute() or ".." in relative.parts or entry.filename in seen
                    or (entry.external_attr >> 16) & 0o170000 == 0o120000):
                raise ValueError(f"Unsafe or duplicate archive entry: {entry.filename}")
            seen.add(entry.filename)
        archive.extractall(folder)

    roots = [path.parent for path in folder.rglob("metadata.csv")]
    if len(roots) != 1:
        raise ValueError("Expected exactly one source metadata.csv.")
    source = roots[0]
    with (source / "metadata.csv").open(newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    listed = set()
    group_splits = defaultdict(set)
    for row in rows:
        subpath = PurePosixPath(row["file"])
        if len(subpath.parts) != 3 or subpath.parts[:2] != (row["split"], row["label"]) or row["label"] not in LABELS:
            raise ValueError(f"Metadata split or label disagrees with the path: {row['file']}")
        listed.add(row["file"])
        group_splits[row["group_id"]].add(row["split"])
    actual = {path.relative_to(source).as_posix() for path in source.rglob("*.png")}
    if len(rows) != len(listed) or actual != listed or any(len(splits) > 1 for splits in group_splits.values()):
        raise ValueError("The archive inventory or duplicate grouping disagrees with the published split.")
    return source, rows


def compare_candidate(path, row, index):
    by_sha, by_md5, exact, names, hashes, vectors, _, _ = index
    sha, md5 = file_digests(path)
    if md5 != row["md5_current"]:
        raise ValueError(f"Incorrect archive checksum for {row['file']}")
    decoded, fingerprints, thumbnail = image_fingerprint(path)
    reason, match, best_corr = "", "", None
    if sha in by_sha or row["md5"] in by_md5 or decoded in exact:
        reason, match = "exact_prior_match", by_sha.get(sha) or by_md5.get(row["md5"]) or exact[decoded]
    else:
        # Hamming distance detects look-alikes. Compare pixels before excluding any.
        for key, pixels in zip(fingerprints, thumbnail, strict=True):
            candidates = np.flatnonzero(np.bitwise_count(hashes ^ np.uint64(key)) <= 6)
            if len(candidates):
                similarity = vectors[candidates] @ pixels
                at = int(similarity.argmax())
                value = float(similarity[at])
                if best_corr is None or value > best_corr:
                    best_corr, match = value, names[candidates[at]]
        if best_corr is not None and best_corr >= 0.98:
            reason = "possible_prior_near_duplicate"
    return {
        "file": row["file"], "label": row["label"], "group_id": row["group_id"],
        "sha256": sha, "md5": md5, "pixel_sha256": decoded,
        "publisher_duplicate": row["exact_duplicate_of"], "conflicting_labels": row["group_has_both_labels"],
        "overlap_reason": reason, "closest_prior_candidate": match, "candidate_correlation": best_corr,
    }


def main():
    if (OUT / "bangladesh_selected_manifest.csv").exists():
        raise FileExistsError("A Bangladesh sample is already recorded.")
    with TemporaryDirectory(prefix="bangladesh-xrays-") as temp:
        source, rows = extract_archive(Path(temp))
        test = [row for row in rows if row["split"] == "Test"]
        assert Counter(row["label"] for row in test) == dict.fromkeys(LABELS, 150)
        print("Verified 2,000 archive paths and labels, including 300 test images.", flush=True)
        previous = index_previous()
        audit = [compare_candidate(source / row["file"], row, previous) for row in test]
        write_csv(OUT / "bangladesh_overlap_audit.csv", audit)

        eligible = defaultdict(dict)
        for row in sorted(audit, key=lambda item: item["file"]):
            if not row["publisher_duplicate"] and row["conflicting_labels"] == "no" and not row["overlap_reason"]:
                eligible[row["label"]].setdefault(row["group_id"], row)
        by_label = {label: len(eligible[label]) for label in LABELS}
        print("Eligible single-group test images:", by_label, flush=True)
        if min(by_label.values()) < 100:
            raise ValueError(f"Only {by_label} eligible groups remain. Need at least 100 of each.")

        rng = random.Random(SEED)
        selected = [candidate for label in LABELS for candidate in rng.sample(list(eligible[label].values()), 100)]
        for field in ("group_id", "sha256", "pixel_sha256"):
            assert len({row[field] for row in selected}) == 200
        staged = []
        for row in selected:
            destination = DEST / row["label"] / Path(row["file"]).name
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.exists():
                assert file_digests(destination)[0] == row["sha256"]
            else:
                shutil.copyfile(source / row["file"], destination)
            staged.append({**row, "path": str(destination), "reference_label": row["label"]})

        summary = {
            "source": "https://data.mendeley.com/datasets/9mkbjw63rs/1", "seed": SEED,
            "archive_sha256": file_digests(ARCHIVE)[0],
            "archive_counts": {f"{split}/{label}": count for (split, label), count in Counter((r["split"], r["label"]) for r in rows).items()},
            "test_archive_checksums_verified": len(audit),
            "publisher_exact_duplicate_copies_in_test": sum(bool(r["publisher_duplicate"]) for r in audit),
            "publisher_conflicting_rows_in_test": sum(r["conflicting_labels"] != "no" for r in audit),
            "prior_files_scanned": previous[-2], "prior_distinct_file_hashes": len(previous[0]),
            "prior_unreadable": previous[-1], "local_source_roots": [str(p) for p in SOURCES],
            "exact_prior_matches_in_test": sum(r["overlap_reason"] == "exact_prior_match" for r in audit),
            "possible_near_prior_matches_in_test": sum(r["overlap_reason"] == "possible_prior_near_duplicate" for r in audit),
            "eligible_groups_by_label": by_label,
            "selected_counts": dict(Counter(row["label"] for row in staged)),
        }
        (OUT / "bangladesh_dataset_audit.json").write_text(json.dumps(summary, indent=2) + "\n")
        write_csv(OUT / "bangladesh_selected_manifest.csv", staged)
        print(f"Selected and saved {len(staged)} images.", flush=True)


if __name__ == "__main__":
    main()
