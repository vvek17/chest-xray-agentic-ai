# 03. MedSigLIP model (paper Sections VI-A, VI-B and VII-A)

**Question.** Does a probe trained on source-balanced data generalise to hospitals it has not seen?

**Status.** Live. The app loads [multisource_probe.pth](multisource_probe.pth) as its MedSigLIP head.

## Data protocol

- **Training set.** 700 Guangzhou and 700 NIH images, with Normal and Pneumonia balanced inside each source, so the source alone cannot predict the label.
- **Validation and test sets.** 300 images each, built the same way.
- **Splits.** Grouped by patient, with no patient in two splits. Exact and near duplicates were removed first.
- **Formatting.** Every image was converted to greyscale, padded to a square, resized to 512 by 512 and saved as PNG.

## Model

The model is a frozen MedSigLIP backbone with one linear layer on its normalised 1,152-dimensional embedding. The layer has 2,306 trainable parameters.

## Results (balanced accuracy)

| Test set | Images | Initial probe | Corrected probe |
|---|---|---|---|
| Original internal test | 1,400 | 0.985 | 0.916 |
| New held-out test | 300 | 0.850 | 0.897 |
| Indiana (unseen hospital) | 80 | 0.650 | 0.888 |
| NIH held-out | 600 | 0.625 | 0.677 |

The original internal test carries the same shortcut as the old training data, so the lower score there is expected. The Indiana gain is significant: exact McNemar p < 0.001, and the 95% interval of the gain is 0.15 to 0.32. Frozen embeddings still identify the source hospital with 99.67% balanced accuracy, so balancing is what removes the shortcut.

## What is in this folder

| File | Contents |
|---|---|
| `multisource_probe.pth` | The live head |
| `control_probe.pth`, `guangzhou_350_probe.pth`, `nih_350_probe.pth` | Comparison probes for the source experiments |
| `dataset_manifest.csv`, `split_csvs/`, `patient_overlap_report.json` | The data and the overlap audit |
| `individual_predictions.csv`, `results.csv`, `cross_source_results.csv` | Per-image and summary results on all test sets |
| `gate_results.json`, `source_prediction_results.json` | Metadata baseline and source prediction checks |
| `training_history.csv` | Loss and accuracy per round |
| [findings.md](findings.md) | The full write-up |
| `scripts/` | `choose_pictures_v2.py` selects images, `make_images.py` reformats them, `train_all_v2.py` trains, and `evaluate_v2.py` scores the test sets |

## How to rerun

The images must be in `../Chest_X-ray_Multisource_v2/`. The scripts contain the full paths they used. Read the header of each script before running it, because retraining overwrites the live head.
