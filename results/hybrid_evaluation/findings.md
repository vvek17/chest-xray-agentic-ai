# MedSigLIP and MedGemma hybrid evaluation

MedSigLIP alone and the equal-weight hybrid each got **56 of 64** test images right. The full controller got **52 right, 8 wrong, and returned Uncertain on 4**. It found fewer Pneumonia cases than MedSigLIP alone on this set.

## What ran

The primary classifier was MedSigLIP with `results/multisource_corrected/multisource_probe.pth`. The second opinion was MedGemma with `results/medgemma_multisource_15_35_60/linear_probe.pt`. Both encoders and both trained heads were frozen. Each model used its original image preparation and saw the same selected files. The standalone results used each saved head's original decision.

The controller-validation and test sets each had 64 X-rays, with 12 Guangzhou and 20 NIH images per class. Selection used seed 42 and the corrected dataset's main test pool. All 128 recorded groups and image hashes were distinct. We excluded groups and hashes used anywhere in the small MedGemma experiment and excluded the corrected MedSigLIP training and validation groups. Guangzhou groups depend on filename-based identifiers. The corrected pool had been used in earlier MedSigLIP reporting, so this was a separate test for the controller, drawn from a previously evaluated pool. Both sources occur in both phases.

## How the controller works

1. **MedSigLIP only** and **MedGemma only** report their original head's label.
2. **Equal weight** averages two separately calibrated scores.
3. **Reliability weight** gives more weight to the model with the lower error in its calibrated scores on validation. Four-fold out-of-fold validation scores were used to estimate those errors. The weights were **40.22% MedSigLIP** and **59.78% MedGemma**.
4. **Agreement only** issues a label when both original calls agree. Otherwise it returns Uncertain.
5. **Full controller** checks for invalid values, low image contrast, and sufficient support for the answer. It can keep an agreement or resolve a disagreement using the calibrated weighted score. It withholds a call if the weighted score opposes a native agreement. Validation chose a **60% support threshold** for both agreement and disagreement. No test image failed the contrast guard. A logic check exercised the low-contrast and invalid-value branches.

The validation policy was saved before the test scores were generated. The threshold search aimed for fewer wrong answers among issued calls while requiring at least 80% validation coverage when possible. The selected policy answered 57 of 64 validation cases with two errors. The scores are specific to this balanced research sample. The image check tests for basic input problems. This study did not measure rejection of other diseases or non-X-rays.

## Test results

Accuracy, balanced accuracy, precision, sensitivity, specificity, and F1 use the cases each setting answered. The ROC-AUC column uses the underlying score on all 64 cases. Agreement-only uses the equal-weight score for that ranking. Coverage is the share of all images that received a class.

| Configuration | Correct | Wrong | Uncertain | Coverage | Accuracy | Balanced accuracy | Precision | Sensitivity | Specificity | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MedSigLIP only | 56 | 8 | 0 | 100.00% | 87.50% | 87.50% | 87.50% | 87.50% | 87.50% | 0.875 | 0.934 |
| MedGemma only | 49 | 15 | 0 | 100.00% | 76.56% | 76.56% | 84.00% | 65.63% | 87.50% | 0.737 | 0.889 |
| Equal weight | 56 | 8 | 0 | 100.00% | 87.50% | 87.50% | 87.50% | 87.50% | 87.50% | 0.875 | 0.920 |
| Reliability weight | 55 | 9 | 0 | 100.00% | 85.94% | 85.94% | 87.10% | 84.38% | 87.50% | 0.857 | 0.916 |
| Agreement only | 47 | 6 | 11 | 82.81% | 88.68% | 88.43% | 91.30% | 84.00% | 92.86% | 0.875 | 0.920 |
| Full controller | 52 | 8 | 4 | 93.75% | 86.67% | 86.65% | 86.21% | 86.21% | 87.10% | 0.862 | 0.916 |

Across all 32 Pneumonia images, the six settings detected **28, 21, 28, 27, 21, and 25** respectively. The full controller withheld three Pneumonia images and one Normal image. Its four abstentions were 6.25% of the test. Agreement-only withheld 17.19%.

## What agreement and the second opinion changed

The heads agreed on **53 of 64** images and were right on **47 of those 53**. Both were wrong on six images. All six shared errors were on NIH. Of the **11 disagreements**, MedSigLIP was right on **nine**, and MedGemma was right on **two**. The full controller decided seven disagreements, got five right, and withheld four.

On validation, MedGemma was right on five of seven disagreements. That pattern reversed on the test set. This helps explain why validation put more weight on MedGemma and why the weighted test result fell by one correct image compared with the equal-weight result. The number of disagreements was small.

| Configuration | Fixed MedSigLIP errors | New errors vs MedSigLIP | MedSigLIP wrong deferred | MedSigLIP right deferred | Fixed MedGemma errors | New errors vs MedGemma |
|---|---:|---:|---:|---:|---:|---:|
| MedSigLIP only | 0 | 0 | 0 | 0 | 9 | 2 |
| MedGemma only | 2 | 9 | 0 | 0 | 0 | 0 |
| Equal weight | 1 | 1 | 0 | 0 | 8 | 1 |
| Reliability weight | 1 | 2 | 0 | 0 | 7 | 1 |
| Agreement only | 0 | 0 | 2 | 9 | 0 | 0 |
| Full controller | 1 | 1 | 0 | 4 | 4 | 1 |

The equal-weight hybrid traded one MedSigLIP mistake for another. The full controller also fixed one and introduced one, and it deferred four cases MedSigLIP had right. MedSigLIP was correct on 24 of 24 Guangzhou images and 32 of 40 NIH images. MedGemma was correct on 21 of 24 and 28 of 40 respectively. These are comparisons on this test sample.

## Saved files

- [Evaluation script](evaluate_hybrid.py), [controller rules](controller.py), and [saved validation policy](controller_validation_policy.json)
- [Selected splits](dataset_splits.csv), [raw validation scores](independent_validation_scores.csv), and [raw test scores](independent_test_scores.csv)
- [All metrics by split and source](results.csv), [full JSON](evaluation_metrics.json), and [per-image decisions and reasons](individual_predictions.csv)

The run used locally cached weights on the Mac GPU. Both checkpoint hashes were verified before and after the experiment.
