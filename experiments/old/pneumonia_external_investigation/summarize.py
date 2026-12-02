"""Summarize the paired perturbations and embedding tests from reproduce.py."""

from collections import Counter
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

OUT = Path(__file__).resolve().parent
IU_LABELS = OUT.parents[1] / "data" / "external" / "IU_Indiana" / "labels.csv"
SOURCES = ("Chest_X-ray", "IU_Indiana")
DISPLAY_SOURCE = dict(zip(SOURCES, ("Original dataset", "IU Indiana")))
MODELS = ("MedSigLIP", "MedGemma")
RNG = np.random.default_rng(42)


def read(name):
    with (OUT / name).open(newline="") as file:
        return list(csv.DictReader(file))


def write(name, rows):
    with (OUT / name).open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def mean_interval(values, reference=None):
    """Bootstrap image means; preserve pairing by resampling per-image differences."""
    first = RNG.choice(values, (5000, len(values)), replace=True).mean(axis=1)
    point = np.mean(values)
    if reference is not None:
        first -= RNG.choice(reference, (5000, len(reference)), replace=True).mean(axis=1)
        point -= np.mean(reference)
    low, high = np.quantile(first, (.025, .975))
    return dict(mean=float(point), low=float(low), high=float(high))


def embedding_test(vectors):
    """Compare dataset separation among Pneumonia images only."""
    assert vectors.shape == (40, 1152)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5)
    groups = np.repeat([0, 1], 20)
    indexed = np.arange(40)

    def separation(labels):
        return np.linalg.norm(vectors[labels == 0].mean(axis=0) - vectors[labels == 1].mean(axis=0))

    observed = separation(groups)
    random_values = [separation(RNG.permutation(groups)) for _ in range(5000)]
    correct = 0
    for index, vector in enumerate(vectors):
        centroids = [vectors[(groups == label) & (indexed != index)].mean(axis=0) for label in (0, 1)]
        correct += int(np.argmin([np.linalg.norm(vector - center) for center in centroids]) == groups[index])
    return {
        "dimensions": vectors.shape[1],
        "unit_embedding_centroid_distance": float(observed),
        "label_permutation_p": (1 + sum(bool(x >= observed) for x in random_values)) / (len(random_values) + 1),
        "leave_one_out_nearest_dataset_centroid_correct": correct, "total": 40,
    }


def paired(key, test, control, rows, exclude=()):
    sides = [{(r["source"], r["image"]):float(r["pneumonia_score"]) for r in rows if r["condition"] == name}
             for name in (test, control)]
    target, other = sides
    differences = [value - other[case] for case, value in target.items()
                   if case[0] == key and case in other and case[1] not in exclude]
    if not differences:
        return None
    return {"count": len(differences), **mean_interval(np.array(differences))}


def main():
    cohort = read("cohort.csv")
    assert Counter(r["source"] for r in cohort) == dict.fromkeys(SOURCES, 20)
    with IU_LABELS.open(newline="") as file:
        reports = {row["filename"]: row for row in csv.DictReader(file)}
    annotations = []
    for row in cohort:
        if row["source"] != "IU_Indiana":
            continue
        terms = [term.strip().lower() for term in row["mesh_terms"].split(";")]
        report = reports[row["image"]]
        annotations.append({
            "image": row["image"], "study_uid": report["study_uid"], "side": row["report_side"], "lobe": row["report_lobe"],
            "opacity": any(term.startswith("opacity/") for term in terms),
            "consolidation": any(term.startswith("consolidation/") for term in terms),
            "airspace_disease": any(term.startswith("airspace disease/") for term in terms),
            "patchy": any("patchy" in term for term in terms),
            "focal": any("focal" in term for term in terms),
            "severity_terms": " ".join(sorted({modifier for term in terms
                                               if term.split("/")[0] in {"opacity","consolidation","pneumonia","airspace disease"}
                                               for modifier in ("mild","moderate","severe") if modifier in term.split("/")})),
            "report_emphasizes_lateral_view": ("present in the lateral view" in report["report_findings"].lower()
                                              or "appreciated on lateral projection" in report["report_findings"].lower()),
        })
    assert len({row["study_uid"] for row in annotations}) == 20
    lateral_cases = {row["image"] for row in annotations if row["report_emphasizes_lateral_view"]}

    native = {}
    for source in SOURCES:
        subset = [row for row in cohort if row["source"] == source]
        native[source] = {
            "median_native_width": float(np.median([int(row["width"]) for row in subset])),
            "median_native_height": float(np.median([int(row["height"]) for row in subset])),
            "median_native_long_edge": float(np.median([max(int(row["width"]),int(row["height"])) for row in subset])),
            "median_width_over_height": float(np.median([float(row["aspect_width_over_height"]) for row in subset])),
            "mean_native_brightness_0_to_1": float(np.mean([float(row["mean_luminance"]) for row in subset])),
            "mean_native_contrast_0_to_1": float(np.mean([float(row["luminance_std"]) for row in subset])),
            "known_individual_ages": sum(bool(row["patient_age"]) for row in subset),
        }

    overview = {
        "native_image_statistics": native,
        "IU_reference": {
            "documented_location_eligible_for_region_pair": sum(bool(row["side"]) for row in annotations),
            "lobe_counts_in_localized_cases": dict(Counter(row["lobe"] for row in annotations if row["side"])),
            "side_counts_in_localized_cases": dict(Counter(row["side"] for row in annotations if row["side"])),
            "appearance_counts": {key: sum(row[key] for row in annotations)
                                  for key in ("opacity", "consolidation", "airspace_disease", "patchy", "focal")},
            "explicit_severity_count": sum(bool(row["severity_terms"]) for row in annotations),
            "reports_emphasizing_lateral_view": sorted(lateral_cases),
        },
    }

    conditions = []
    for model in MODELS:
        filename = model.lower()
        table = read(f"{filename}_conditions.csv")
        initial = [row for row in table if row["condition"] == "baseline"]
        assert len(initial) == 40
        baseline = {}
        for source in SOURCES:
            subset = [row for row in initial if row["source"] == source]
            assert len(subset) == 20
            baseline[source] = {
                "pneumonia_top": sum(row["pneumonia_top"] == "True" for row in subset),
                "top_labels": dict(Counter(row["top_label"] for row in subset)),
                **{key: float(np.mean([float(row[key]) for row in subset]))
                   for key in ("pneumonia_score", "pneumonia_probe_score",
                               "pneumonia_prompt_score", "probe_pneumonia_minus_normal_logit") if subset[0][key]},
            }

        source_scores = {
            source: np.array([float(row["pneumonia_score"]) for row in initial if row["source"] == source])
            for source in SOURCES
        }
        change = {}
        for condition in dict.fromkeys(row["condition"] for row in table if row["condition"] != "baseline"):
            change[condition] = {}
            for source in SOURCES:
                subset = [row for row in table if row["condition"] == condition and row["source"] == source]
                if not subset:
                    continue
                values = np.array([float(row["pneumonia_score_change"]) for row in subset])
                change[condition][source] = {
                    "images": len(subset), "changed_pixels": sum(row["pixels_changed"] == "True" for row in subset),
                    **mean_interval(values),
                }
                conditions.append({"model": model, "source": source, "condition": condition, **change[condition][source]})
        with np.load(OUT / f"{filename}_embeddings.npz", allow_pickle=False) as records:
            embeddings = embedding_test(records["vectors"])
        statistics = read(f"{filename}_image_statistics.csv")
        component_gaps = {
            field: mean_interval(*(
                np.array([float(row[field]) for row in initial if row["source"] == source])
                for source in reversed(SOURCES)
            ))
            for field in ("pneumonia_probe_score", "pneumonia_prompt_score")
            if initial[0][field]
        }
        iu_scores = {row["image"]: float(row["pneumonia_score"]) for row in initial if row["source"] == "IU_Indiana"}
        iu_groups = {
            "opacity_tag": [row["image"] for row in annotations if row["opacity"]],
            "consolidation_tag": [row["image"] for row in annotations if row["consolidation"]],
            "upper_lobe_tag": [row["image"] for row in annotations if row["lobe"] == "upper lobe"],
            "lower_lobe_tag": [row["image"] for row in annotations if row["lobe"] == "lower lobe"],
        }
        overview[model] = {
            "baseline": baseline,
            "component_score_gaps_IU_minus_original": component_gaps,
            "baseline_IU_minus_original": mean_interval(source_scores["IU_Indiana"], source_scores["Chest_X-ray"]),
            "gap_after_same_intervention": {
                condition: (
                    baseline["IU_Indiana"]["pneumonia_score"] + changes["IU_Indiana"]["mean"]
                    - baseline["Chest_X-ray"]["pneumonia_score"] - changes["Chest_X-ray"]["mean"]
                )
                for condition, changes in change.items() if set(changes) == set(SOURCES)
            },
            "paired_interventions": change,
            "report_minus_mirror_IU": paired("IU_Indiana", "report_side_blur", "mirror_side_blur", table),
            "report_minus_mirror_IU_excluding_lateral_notes": paired(
                "IU_Indiana", "report_side_blur", "mirror_side_blur", table, exclude=lateral_cases
            ),
            "descriptive_IU_report_groups": {
                group: {"count": len(images), "mean_pneumonia_score": float(np.mean([iu_scores[image] for image in images]))}
                for group, images in iu_groups.items()
            },
            "edge_minus_neighbor": {source: paired(source, "edge_blur", "neighbor_blur", table) for source in SOURCES},
            "embedding_shift": embeddings,
            "fixed_head_projection": json.loads((OUT / f"{filename}_projection.json").read_text()),
            "mean_clipped_fraction": {
                source: {quantity: float(np.mean([float(row[quantity]) for row in statistics if row["source"] == source]))
                         for quantity in ("brightness_clipped_fraction", "contrast_clipped_fraction")}
                for source in SOURCES
            },
        }
    write("condition_summary.csv", conditions)
    write("iu_reference_annotations.csv", annotations)
    (OUT / "summary.json").write_text(json.dumps(overview, indent=2, allow_nan=False) + "\n")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    names = {
        "resolution_cap_512": "Cap resolution at 512 px",
        "crop_alternate": "Alternate border crop",
        "grayscale_only": "Grayscale only",
        "brightness_match": "Match brightness",
        "contrast_match": "Match contrast",
    }
    for ax, model in zip(axes, MODELS):
        changes = overview[model]["paired_interventions"]
        for index, (source, color) in enumerate(zip(SOURCES, ("#24676b", "#b55b32"))):
            filtered = [(condition, changes[condition][source]) for condition in names if condition in changes]
            mean = 100 * np.array([values["mean"] for _, values in filtered])
            low = 100 * np.array([values["low"] for _, values in filtered])
            high = 100 * np.array([values["high"] for _, values in filtered])
            ax.errorbar(mean, np.arange(len(filtered)) + (.10 if index else -.10), xerr=[mean-low, high-mean],
                        fmt="o", capsize=3, color=color, label=DISPLAY_SOURCE[source])
        ax.set_yticks(range(len(filtered)), [names[condition] for condition, _ in filtered])
        ax.axvline(0, color="#637082", lw=1)
        ax.invert_yaxis()
        ax.set(title=model, xlabel="Change in Pneumonia score (percentage points)")
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.legend(loc="best", fontsize="small")
    fig.suptitle("One change at a time · separate horizontal scales")
    fig.savefig(OUT / "paired_effects.png", dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), layout="constrained")
    for ax, model in zip(axes, MODELS):
        with np.load(OUT / f"{model.lower()}_embeddings.npz", allow_pickle=False) as records:
            vectors = records["vectors"]
        centered = vectors - vectors.mean(axis=0)
        _, singular_values, basis = np.linalg.svd(centered, full_matrices=False)
        projection = centered @ basis[:2].T
        explained = singular_values**2 / np.sum(singular_values**2)
        for source, indices, color, marker in (
            ("Chest_X-ray", slice(0, 20), "#24676b", "o"), ("IU_Indiana", slice(20, 40), "#b55b32", "^"),
        ):
            ax.scatter(*projection[indices].T, label=DISPLAY_SOURCE[source], c=color, marker=marker, s=35)
        ax.set(title=model, xlabel=f"Component 1 ({explained[0]:.1%} of spread)",
               ylabel=f"Component 2 ({explained[1]:.1%} of spread)")
        ax.legend(loc="best", fontsize="small")
    fig.suptitle("Pneumonia image embeddings · two-dimensional view")
    fig.savefig(OUT / "embedding_comparison.png", dpi=170)
    plt.close(fig)
    print("Verified 40 images and saved cohort summaries, matching-region comparisons, and the plot.")


if __name__ == "__main__":
    main()
