# 05. Hybrid model (paper Sections VI-E and VII-B)

**Question.** Does combining the two heads, with an option to defer to a human, beat either head alone?

**Status.** Live. The app loads [controller.py](controller.py) and [controller_validation_policy.json](controller_validation_policy.json).

## Method

1. Each head's logit margin is turned into a probability with Platt calibration. The calibration is fitted out of fold on 64 validation images.
2. Each head is weighted by the inverse of its Brier score: 0.402 for MedSigLIP and 0.598 for MedGemma.
3. When the heads agree and the weighted support is at least 0.60, the system answers. Otherwise it may defer the case to a human.

## Results (64 validation and 64 test images)

| Configuration | Validation accuracy | Test accuracy |
|---|---|---|
| MedSigLIP only | 85.9% | 87.5% |
| MedGemma only | 90.6% | 76.6% |
| Full controller | 96.5% (57 answered) | 86.7% (60 answered) |

The controller did not beat MedSigLIP alone on the test set. All 95% intervals overlap, and the heads disagreed on only 7 validation images, so no configuration can be shown to be better than another.

## What is in this folder

| File | Contents |
|---|---|
| `controller.py` | Calibration, weighting and decision rules |
| `evaluate_hybrid.py` | Evaluates the six configurations offline |
| `controller_validation_policy.json` | The fitted weights and thresholds |
| `dataset_splits.csv` | The 128 images. None of them was used to train either head. |
| `independent_*_scores.csv`, `individual_predictions.csv`, `results.csv` | Scores and per-image decisions |
| `medgemma_*_embeddings.pt` | Saved MedGemma features for these images |
| [findings.md](findings.md) | The full write-up |

## How to rerun

```sh
python research/05_hybrid_model/evaluate_hybrid.py --run
```

The deployed decision path is [backend/conditional_review.py](../../backend/conditional_review.py).
