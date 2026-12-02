# Results

The main numbers, in one place. Every figure here is read from a saved result file, and the
file is named so you can check it. Nothing was retrained to write this page.

## What is actually running

The app answers one question: **Normal or Pneumonia**. It declines on anything else.

Two frozen models, each with one small trained layer on top, and a controller that decides
whether to answer or ask for a human.

| Part | Checkpoint | Trained on |
|---|---|---|
| MedSigLIP head | `results/multisource_corrected/multisource_probe.pth` | 1,400 images, Guangzhou + NIH |
| MedGemma head | `results/medgemma_multisource_15_35_60/linear_probe.pt` | 30 images |
| Controller | `results/hybrid_evaluation/controller_validation_policy.json` | tuned on 64 held-out images |

**MedSigLIP and MedGemma were never fine-tuned.** Both stay frozen. The only trained part is a
single `nn.Linear(1152, 2)` layer, which is why each checkpoint is about 25 KB.

## The main head, Normal vs Pneumonia

`multisource_probe.pth` on every test set it has been scored against.

| Test set | Images | Accuracy | Sensitivity | Specificity | ROC AUC |
|---|---|---|---|---|---|
| Guangzhou, new test | 150 | **96.00%** | 94.67% | 97.33% | 0.9973 |
| Original internal test | 1,400 | **91.64%** | 91.43% | 91.86% | 0.9742 |
| Indiana, hospital never seen | 80 | **88.75%** | 82.50% | 95.00% | 0.9300 |
| Guangzhou + NIH together | 300 | **89.67%** | 88.00% | 91.33% | 0.9530 |
| NIH, new test | 150 | **83.33%** | 81.33% | 85.33% | 0.8999 |
| NIH, larger evaluation set | 600 | **67.67%** | 60.00% | 75.33% | 0.7244 |

Source: `results/multisource_corrected/results.csv`

## The hybrid pipeline

Both heads plus the controller. The controller may refuse to answer and ask for a human, so
accuracy is counted only on the images it answered.

| Test set | Images | Answered | Asked for a human | Correct | Accuracy on answered |
|---|---|---|---|---|---|
| Held-out, validation | 64 | 57 | 7 | 55 | **96.49%** |
| Held-out, test | 64 | 60 | 4 | 52 | **86.67%** |
| Bangladesh | 200 | 175 | 25 | 108 | **61.71%** |

Source: `experiments/current/hybrid_pipeline/` — three CSVs split by the route each image takes,
with a README.

## The finding that matters most

**The four-class classifier does not survive leaving its own data.**

| Classifier | Internal test | External NIH, 200 images |
|---|---|---|
| Four-class (Covid-19, Normal, Pneumonia, Tuberculosis) | 95.63% | **6.50%** (13 of 200) |
| Two-class (Normal, Pneumonia) | 98.35% | **67.00%** (134 of 200) |

On those 200 NIH images the four-class probe answered **Covid-19 for 179 of them**. It was
wrong 187 times, and its average confidence when wrong was **0.91**. It was wrong while more
than 80% sure on 155 images.

That is the main result of this project, not a footnote. The internal classes came from
different sources, so the model learned the hospital and the equipment alongside the disease.
A separate check confirmed it: file size and image dimensions alone, with no model at all,
reached 98.0% on Normal against Pneumonia.

Source: `metrics_results/evaluations/nih_external_metrics.csv` and
`metrics_results/evaluations/softmax_vs_sigmoid_metrics.csv`

## One more unseen hospital

100 CheXpert images, never used in training or tuning.

| Metric | Value |
|---|---|
| Accuracy | 75.00% (66% to 83% at 95% confidence) |
| Sensitivity | 90.00% |
| Specificity | 60.00% |
| F1 | 78.26% |
| ROC AUC | 0.8756 |
| Confusion | TN=30, FP=20, FN=5, TP=45 |

Source: `results/unseen_external_evaluation/metrics.json`

## Honest limits

- **Agreement is not proof.** On the Bangladesh set, 171 images took the direct path because
  both models agreed. In 65 of those the models agreed and were **both wrong**. Nothing flags
  those, because there was no disagreement to notice.
- **The extra analysis rarely settles a disagreement.** Of 29 Bangladesh disagreements, the
  written analysis supported the correct answer 8 times, the wrong answer 3 times, and was
  inconclusive 18 times.
- **Specificity is the weak side.** The models find pneumonia well and call too many healthy
  chests sick. On Bangladesh, specificity was 23% for MedSigLIP and 29% for MedGemma.
- **Training data is frozen.** No model is trained on new data. New datasets are used for
  testing only.

## Not for clinical use

This is a student research project. It is not a medical device and must not be used to make
decisions about a real patient.

## Where everything else is

| Looking for | Go to |
|---|---|
| Every experiment, current and old | `experiments/README.md` |
| Old and superseded experiments | `experiments/old/README.md` |
| The hybrid split three ways | `experiments/current/hybrid_pipeline/README.md` |
| Summary CSVs made for other people | `reports/` |
| How to run the thing | `docs/USAGE.md` |
