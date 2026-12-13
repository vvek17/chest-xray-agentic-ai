# MedGemma on the corrected Guangzhou and NIH dataset

MedGemma got **107 of 120 test images right (89.17%)**. It caught **48 of 60 Pneumonia cases** and kept **59 of 60 Normal images** correctly labeled. Twelve of the 13 errors were missed Pneumonia cases.

## Data and setup

This was one local experiment on the Mac GPU. We selected 220 images from `Chest_X-ray_Multisource_v2` using seed 42 and only the `role = main` rows of the [corrected manifest](../03_medsiglip_model/dataset_manifest.csv).

| Split | Guangzhou per class | NIH per class | Normal | Pneumonia | Total |
|---|---:|---:|---:|---:|---:|
| Training | 7 | 8 | 15 | 15 | 30 |
| Validation | 18 | 17 | 35 | 35 | 70 |
| Testing | 30 | 30 | 60 | 60 | 120 |

We used one image per recorded patient group. All 220 group IDs, image paths, processed hashes, and source hashes were distinct, and all processed files matched the manifest. The grouping check depends on the dataset's identifiers. Guangzhou groups are derived from filenames. Both sources appear in every split, so the test measures generalization to held-out groups from the same two sources.

The training recipe matches the earlier [20/40/70 MedGemma experiment](../01_old_experiment/medgemma_first_head/README.md). We used the locally cached `google/medgemma-1.5-4b-it`, revision `91850547d9f0b2fdd21aa7c5f4f3d1a8a52c243b`. Its frozen vision encoder supplied a 1,152-number vector per image by averaging the final vision tokens and applying L2 normalization. A fresh `nn.Linear(1152, 2)` head learned Normal and Pneumonia using Adam at 0.001, cross-entropy loss, and one full-batch update per epoch for 20 epochs. Epoch 20 had the lowest validation loss. The head was fixed before the test images were encoded and scored.

## Training and validation

| Split | Correct | Accuracy | Loss at epoch 1 | Loss at the selected epoch |
|---|---:|---:|---:|---:|
| Training | 27 / 30 | 90.00% | 0.69296 | 0.68059 |
| Validation | 56 / 70 | 80.00% | 0.69275 | 0.68494 |

## Test results

Precision, sensitivity, and F1 use Pneumonia as the positive class. Specificity is the share of Normal images correctly labeled.

| Source | Correct | Incorrect | Accuracy | Balanced accuracy | Precision | Sensitivity | Specificity | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Overall | 107 / 120 | 13 | 89.17% | 89.17% | 97.96% | 80.00% | 98.33% | 0.881 | 0.970 |
| Guangzhou | 56 / 60 | 4 | 93.33% | 93.33% | 100.00% | 86.67% | 100.00% | 0.929 | 0.996 |
| NIH | 51 / 60 | 9 | 85.00% | 85.00% | 95.65% | 73.33% | 96.67% | 0.830 | 0.969 |

| Actual class | Predicted Normal | Predicted Pneumonia |
|---|---:|---:|
| Normal | 59 | 1 |
| Pneumonia | 12 | 48 |

The head missed 4 of 30 Pneumonia cases from Guangzhou and 8 of 30 from NIH. The high ROC-AUC means the Pneumonia scores usually put Pneumonia images ahead of Normal images. At the decision rule used here, the model still missed one in five Pneumonia cases. The previous 20/40/70 run reached 94.29% on its original test images. The two tests used different images and sample sizes, so that comparison is descriptive.

## Saved work

- [Selected image manifest](dataset_splits.csv), [training script](train_experiment.py), and [checkpoint](linear_probe.pt)
- [Full evaluation metrics](evaluation_metrics.json), [per-image predictions](predictions.csv), and [epoch history](epoch_history.csv)
- [Accuracy](accuracy.png), [loss](loss.png), [confusion matrix](confusion_matrix.png), and [ROC curves](roc_curve.png)
