# 04. MedGemma model (paper Sections VI-B and VI-C)

**Question.** Can a linear head on frozen MedGemma vision features act as a second, independent classifier?

**Status.** Live. The app loads [linear_probe.pt](linear_probe.pt) as its MedGemma head.

## Method

- **Backbone.** `google/medgemma-1.5-4b-it`, frozen. Its vision encoder's final hidden states are mean-pooled and normalised.
- **Head.** One linear layer with 2,306 trainable parameters.
- **Data.** The same corrected sources as the MedSigLIP head. 30 training images (15 per class), 70 validation and 120 test.

## Results

| Measure | Value |
|---|---|
| Test accuracy | 107/120 (89.2%) |
| Guangzhou test | 56/60 |
| NIH test | 51/60 |

## Known weakness

The head underfits. Over 20 epochs the training loss fell only from 0.693 to 0.681, and its logit margins stay within about 0.06 of zero. Calibration later stretches these small margins into confident probabilities. Section VIII-C of the paper and [../10_post_hoc_review](../10_post_hoc_review/) show that this calibration did not hold on the Bangladesh hospital.

## What is in this folder

| File | Contents |
|---|---|
| `linear_probe.pt` | The live head |
| `train_experiment.py` | The experiment script. It reuses [training/train_medgemma.py](../../training/train_medgemma.py). |
| `dataset_splits.csv`, `split_csvs/` | The exact images used |
| `predictions.csv`, `evaluation_metrics.json`, `epoch_history.csv` | Results and training history |
| `loss.png`, `accuracy.png`, `confusion_matrix.png`, `roc_curve.png` | Figures |
| [findings.md](findings.md) | The full write-up |

## How to rerun

```sh
python research/04_medgemma_model/train_experiment.py --run
```

The images must be in `../Chest_X-ray_Multisource_v2/`. Rerunning overwrites the live head.
