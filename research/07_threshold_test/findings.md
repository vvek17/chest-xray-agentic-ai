# Should the deciding line move from 0.5 to 0.7?

Run 2 December 2026. **Answer: no. The line stays at 0.5.**

Measurement only. Nothing was trained. No checkpoint, threshold, prompt, app
page or model file was changed anywhere in the project. This folder only
re-reads predictions that were already saved and scores them again at different
deciding lines.

## Why the question was asked

The model turns every X-ray into one number between 0 and 1: how much it looks
like pneumonia. A deciding line turns that number into an answer. Today the
line is 0.5, so a score of 0.51 means "pneumonia".

The CheXpert investigation
([research/06_chexpert_check/normal_misclassification_analysis/findings.md](../06_chexpert_check/normal_misclassification_analysis/findings.md))
found that the model calls many healthy chests "pneumonia". It showed that a
line at 0.7 would fix most of those false alarms on CheXpert, and it ended with
a warning:

> A line at 0.7 would cut false alarms from 20 to 9 and still find 41 of 50
> pneumonia cases. **But choosing it from this table would be cheating**,
> because we would be picking the line using the very pictures we are scoring.
> It has to be chosen on separate data.

So that is what this folder does: it measures 0.7 on seven other test sets it
was **not** chosen from.

## The result

The live head (`research/03_medsiglip_model/multisource_probe.pth`), measured
on every test set we have.

| Test set | Images | Balanced at **0.5** | Balanced at **0.7** | Change |
|---|---:|---:|---:|---:|
| **chexpert_unseen** | 100 | 0.7500 | **0.8200** | **+0.0700** |
| nih_existing_eval | 600 | **0.6767** | 0.6683 | -0.0083 |
| original_internal_test | 1400 | **0.9164** | 0.9021 | -0.0143 |
| new_test_nih | 150 | **0.8333** | 0.8133 | -0.0200 |
| new_test_all | 300 | **0.8967** | 0.8667 | -0.0300 |
| new_test_guangzhou | 150 | **0.9600** | 0.9200 | -0.0400 |
| indiana_80 | 80 | **0.8875** | 0.8250 | -0.0625 |
| indiana_40 | 40 | **0.9000** | 0.8000 | -0.1000 |

**0.7 wins on one test set out of eight: the one it was chosen from.** It loses
on all seven others.

That is exactly what the warning predicted. 0.7 is not a better line. It is a
line shaped to the quirks of 100 particular CheXpert pictures, and it does not
survive being carried to another hospital.

Note the two unseen-hospital rows, `indiana_80` and `indiana_40`. Carrying the
line to a new hospital is the one job it was supposed to do, and those are the
two biggest losses in the table.

## What the move would actually buy and cost

Counted on the 2,380 distinct images in `original_internal_test`,
`nih_existing_eval`, `new_test_all` and `indiana_80`. Those four sets do not
overlap each other. The other three rows above are not added in, because
`new_test_guangzhou` and `new_test_nih` sit inside `new_test_all`, and
`indiana_40` sits inside `indiana_80`.

| Moving 0.5 to 0.7 | Count |
|---|---:|
| False alarms removed | **54** |
| Extra pneumonia cases missed | **93** |

So it would stop frightening 54 healthy people, and tell 93 people with
pneumonia that they are fine.

Specificity does improve everywhere, which is real. But it is paid for with
sensitivity, and here the exchange rate is bad: roughly two missed illnesses
for every false alarm removed. A false alarm costs a patient a second opinion.
A missed pneumonia costs them treatment they needed. This trade runs the wrong
way.

## The full CheXpert sweep, for completeness

This is the table the idea came from, reproduced on the 100-image evaluation
set rather than the 50 healthy images used in the original investigation.

| Line | Accuracy | Sensitivity | Specificity | Balanced | False alarms | Missed |
|---:|---:|---:|---:|---:|---:|---:|
| 0.50 | 0.75 | 0.90 | 0.60 | 0.7500 | 20 | 5 |
| 0.55 | 0.77 | 0.86 | 0.68 | 0.7700 | 16 | 7 |
| 0.60 | 0.77 | 0.82 | 0.72 | 0.7700 | 14 | 9 |
| 0.65 | 0.79 | 0.82 | 0.76 | 0.7900 | 12 | 9 |
| **0.70** | 0.82 | 0.82 | 0.82 | **0.8200** | 9 | 9 |
| 0.75 | 0.81 | 0.76 | 0.86 | 0.8100 | 7 | 12 |
| 0.80 | 0.79 | 0.68 | 0.90 | 0.7900 | 5 | 16 |
| 0.85 | 0.78 | 0.64 | 0.92 | 0.7800 | 4 | 18 |
| 0.90 | 0.76 | 0.58 | 0.94 | 0.7600 | 3 | 21 |

Read on its own, this table is persuasive. That is the trap. A line picked from
a table like this has been fitted to that table.

## Decision

**The deciding line stays at 0.5.** No file in the project was changed.

This is recorded as a tested and rejected idea, not as an untried option. The
honest version of the finding is:

> A deciding line of 0.7 raises balanced accuracy on CheXpert from 0.750 to
> 0.820. Measured on seven other test sets it was not chosen from, it was worse
> on every one, including both unseen-hospital sets. Across 2,380 distinct
> images it would remove 54 false alarms at the cost of 93 extra missed
> pneumonia cases. It was not adopted.

## Limitations

- **This does not fix the false alarms.** The CheXpert investigation measured
  the cause: the wrong pictures are further from the training normals
  (p = 0.005), not more pneumonia-like (p = 0.94). The model's idea of "healthy"
  is too narrow. A deciding line cannot widen it. That needs healthy X-rays
  from more hospitals in training, which is outside what this project is
  allowed to add.
- **One line for everything.** Only a single global line was tested. A line
  chosen per hospital was not, and could not be used in the live app anyway,
  because the app does not know which hospital an upload came from.
- **No line was fitted honestly.** The correct method is to choose the line on
  one hospital and report it on another. That was not done here, because the
  result above already shows the ranking does not transfer. If it is ever
  attempted, it must not be judged on CheXpert, which has now been looked at
  twice.
- **The scores are not calibrated.** 0.7 does not mean a 70% chance of
  pneumonia, so the line is not a probability and should not be read as one.
- **The hybrid was not re-measured.** These numbers are the MedSigLIP head
  alone, which is where the deciding line lives. The hybrid controller has its
  own separate thresholds in
  `research/05_hybrid_model/controller_validation_policy.json`, and they were
  not touched.
- **The labels are machine-made.** CheXpert labels come from software reading
  reports, so some of the "healthy" pictures may not be healthy.

## Files

| File | What it holds |
|---|---|
| `summary.json` | the question, the answer and the totals |
| `zero_five_against_zero_seven.csv` | the 0.5 against 0.7 comparison, one row per test set |
| `threshold_sweep.csv` | all 9 lines on all 8 test sets, with full confusion counts |
| `scripts/threshold_sweep.py` | how it was done; read-only, re-runnable |

Reproduce from the project root:

```sh
python research/07_threshold_test/scripts/threshold_sweep.py
```

Research prototype. Not checked for clinical use.
