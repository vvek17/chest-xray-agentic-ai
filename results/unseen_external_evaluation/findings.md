# Test on a brand new hospital: CheXpert

Run 30 November 2026.

One model, one new dataset, nothing else. The model was not retrained, no
threshold was changed, no prompt method was used, and it was not mixed with
any other model.

## What was tested

| | |
|---|---|
| Model | `results/multisource_corrected/multisource_probe.pth` |
| Trained on | 700 Guangzhou + 700 NIH pictures |
| Backbone | MedSigLIP, frozen |
| New dataset | **CheXpert**, Stanford Hospital, USA |
| Pictures | 50 Normal + 50 Pneumonia, 100 different patients |
| Patients | median age 55 (range 20 to 90), 63 male, 37 female, 52 AP and 48 PA views |

CheXpert has never been used anywhere in this project. Every picture was
checked against all 16,242 X-rays we have used before, by exact file bytes and
by a look-alike code. **Nothing overlapped.** Not one picture was rejected.

Labels come from CheXpert's own report labeller:
- **Pneumonia** = the radiology report says pneumonia is present.
- **Normal** = the report says "No Finding" is present and pneumonia is not.

Pictures were prepared exactly as in training: grey, centred in a black
square, 512 x 512, saved as PNG.

## The result

| Measure | Score |
|---|---:|
| Accuracy | **0.7500** (95% range 0.66 to 0.83) |
| Balanced accuracy | 0.7500 |
| Precision | 0.6923 |
| Sensitivity (pneumonia found) | **0.9000** |
| Specificity (healthy kept) | **0.6000** |
| F1 | 0.7826 |
| ROC-AUC | **0.8756** |

**Confusion matrix**

| | said Normal | said Pneumonia |
|---|---:|---:|
| **really Normal** | 30 | **20** |
| **really Pneumonia** | 5 | 45 |

## What this means, in plain words

**The good part.** It found 45 of the 50 pneumonia cases at a hospital it had
never seen, in a different country, with adult patients. The old probe found
12 of 40 on Indiana. This one is clearly doing something real.

**The bad part.** It called 20 of the 50 healthy people pneumonia. That is a
false alarm for 2 out of every 5 healthy patients. In a hospital that would
mean a lot of unnecessary worry and unnecessary follow-up tests.

**The interesting part.** Look at the ROC-AUC: 0.8756. That number ignores
where the deciding line sits and only asks whether sick pictures get higher
scores than healthy ones. 0.88 is good. But the accuracy is only 0.75.

The two numbers disagree, and that tells us something useful: **the model
sorts the pictures well, but its deciding line is in the wrong place for this
hospital.**

You can see it in the scores:

| | Median pneumonia score |
|---|---:|
| really healthy pictures | 0.369 |
| really pneumonia pictures | 0.935 |

The deciding line is 0.5. Most healthy pictures sit below it, but enough of
them drift above it to cause 20 false alarms. The model is leaning towards
saying "pneumonia" on CheXpert pictures.

We did **not** move the line, because the instruction was to change nothing.
But the gap between 0.88 and 0.75 says that a line chosen for this hospital
would score noticeably better. That is a finding, not a fix.

## How this compares

| Test set | Hospital | Balanced accuracy |
|---|---|---:|
| new held-out test | Guangzhou + NIH (seen in training) | 0.897 |
| Indiana 80 | Indiana, unseen | 0.888 |
| **CheXpert 100** | **Stanford, unseen** | **0.750** |
| NIH held-out 600 | NIH (seen in training) | 0.677 |

CheXpert is harder than Indiana but easier than the NIH held-out set. So the
model has not simply memorised two hospitals - it carries real signal to a
third one - but it also has not solved the problem.

## Things that make this test harder than it looks

- **CheXpert labels are machine-made.** A computer read the reports and
  decided the label. Some will be wrong.
- **"No Finding" does not mean healthy.** It means the report mentioned
  nothing. A real problem can be missed by the report.
- **The pictures are small.** CheXpert images here are roughly 320 x 390,
  smaller than our training pictures, and were enlarged to 512 x 512.
- **AP and PA views are mixed.** 52 pictures were taken with the patient lying
  or facing away, which changes how the chest looks.
- **100 pictures is not many.** The accuracy range is 0.66 to 0.83, so the true
  value could be anywhere in there.

## Honest summary

The model transfers to a third hospital, but not well enough to use. It misses
few pneumonia cases, which is the safer direction to fail, and it raises far
too many false alarms. The strong ROC-AUC against the weaker accuracy says the
main problem is where the deciding line sits, not what the model has learned.

Research prototype. Not checked for clinical use.

## Files

| File | What it holds |
|---|---|
| `metrics.json` | every number above |
| `individual_predictions.csv` | all 100 pictures with scores, age, sex, view |
| `roc_points.csv` | the ROC curve points |
| `dataset_labels.csv` | the 100 chosen pictures and where each came from |
| `dataset_rejected.csv` | pictures excluded for overlap (none) |
| `scripts/` | how the set was built and tested |

Pictures live outside the repository at `Chest_X-ray_CheXpert_Unseen/`.
Source: CheXpert, via `danjacobellis/chexpert` on Hugging Face,
file `train-00000-of-00023.parquet`.
