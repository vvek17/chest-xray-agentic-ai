# 06. CheXpert check (paper Section VII-C)

**Question.** How does the corrected MedSigLIP head do on a hospital that was not used in training or tuning?

## Results on 100 CheXpert images (50 per class)

| Measure | Value |
|---|---|
| Accuracy | 75.0% (95% interval 66 to 83%) |
| Sensitivity | 90% |
| Specificity | 60% |
| ROC-AUC | 0.876 |

The head called 20 of 50 healthy images Pneumonia. These images were less similar to the training Normal images (0.668 against 0.750, p = 0.005), but no closer to the training Pneumonia images (p = 0.94). The model failed to recognise them as normal rather than seeing pneumonia in them.

## What is in this folder

| Folder | Contents |
|---|---|
| [chexpert_test/](chexpert_test/) | The test: image selection (`scripts/build_chexpert.py`), scoring (`scripts/run_test.py`), per-image predictions and metrics |
| [normal_misclassification_analysis/](normal_misclassification_analysis/) | Why healthy images were called Pneumonia: embedding similarity, burned-in text and region maps |

## How to rerun

The images must be in `../Chest_X-ray_CheXpert_Unseen/`. The script takes the image folder and an output folder. Use a new output folder, so the saved results are not overwritten.

```sh
python research/06_chexpert_check/chexpert_test/scripts/run_test.py ../Chest_X-ray_CheXpert_Unseen outputs/chexpert_rerun
```
