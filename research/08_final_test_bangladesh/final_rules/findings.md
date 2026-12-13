# Bangladesh external evaluation — current result

Date: 2026-12-01. This is the project's reported result for the Bangladesh cohort.
Research prototype. Not a clinical diagnosis.

Dataset: 200 audited chest X-rays from Dhaka Medical College Hospital
(`Hybrid_Tested_Dataset_Bangladesh`), 100 Normal and 100 Pneumonia, 200 distinct
patient groups, screened against 19,996 prior image hashes with no known exact match.

System: the hybrid decision rules in `backend/conditional_review.py`.

1. Both models predict the same class, that class is the answer, whatever the scores.
2. The models disagree, all three additional analysis steps run.
3. The class with the highest combined score wins if that score is above 70%, unless
   the extra analysis points at the other class. Otherwise human review.

## Result

| | Count | Share |
|---|---:|---:|
| Answered | **175** of 200 | 87.5% |
| Sent to human review | 25 of 200 | 12.5% |
| Correct among answered | **108** of 175 | **61.7%** |
| Wrong among answered | 67 of 175 | 38.3% |
| Correct out of all 200 | 108 | 54.0% |

| Route | Images | Answered | Correct |
|---|---:|---:|---:|
| Models agreed, accepted at once | 171 | 171 | 106 (62.0%) |
| Disagreed, resolved above 70% | 4 | 4 | 2 |
| Disagreed, still human review | 25 | 0 | - |

## The answers it gave

| | Called Normal | Called Pneumonia |
|---|---:|---:|
| Truly Normal (82 answered) | **16** | **66** |
| Truly Pneumonia (93 answered) | 1 | 92 |

- Pneumonia found: 92 of 93, **98.9%**
- Normal kept: 16 of 82, **19.5%**

Four out of five healthy chests from this hospital are called Pneumonia. This is the
dominant error and it is the same failure measured on CheXpert, where specificity was
60%. Here it is far worse. Almost all of the 67 wrong answers are one mistake repeated:
a healthy chest called sick.

This is a property of the models, not of the decision rules. Each model alone shows it
too: MedSigLIP keeps 23 of 100 Normal images, MedGemma keeps 29 of 100.

## The extra analysis did not add accuracy

On the 175 images the system answered, compared against each model on its own on
exactly those same 175 images:

| On the same 175 images | Correct | Accuracy | Pneumonia found | Normal kept |
|---|---:|---:|---:|---:|
| MedSigLIP alone | 108 | 61.7% | 91/93 | 17/82 |
| MedGemma alone | 108 | 61.7% | 91/93 | 17/82 |
| Hybrid | 108 | 61.7% | 92/93 | 16/82 |

All three score the same. 171 of the 175 are cases where the two models already agreed,
so all three must match there. On the 4 resolved disagreements each got 2 right and 2
wrong. The three additional analysis steps changed the answer on 4 images out of 200 and
produced no net gain.

Counting all 200, where an unanswered image cannot be correct:

| On all 200 images | Correct | Accuracy |
|---|---:|---:|
| MedSigLIP alone | 116 | 58.0% |
| MedGemma alone | 125 | **62.5%** |
| Hybrid | 108 | 54.0% |

MedGemma on its own, answering every image, is the best single number on this cohort.
The hybrid is behind it because it withholds 25 answers. No claim is made that model
collaboration improved performance here, because the measured numbers do not show that.

## The disagreements in detail

29 of the 200 produced a disagreement: 20 truly Normal, 9 truly Pneumonia.

- 4 cleared the 70% cutoff and were answered. All 4 resolved to **Pneumonia**; 2 right,
  2 wrong. On this cohort the combined score never put Normal above 70%.
- 25 stayed below. Their scores run from 0.6969 down to 0.5074. One image missed the
  cutoff by 0.003, and 9 of the 25 sit between 0.60 and 0.70.

The strict parser in the code read an explicit class from **0 of the 29** free-text
reports, so the "extra analysis points at the other class" rule never fired on these 200
images. A separate hand annotation of the same 29 reports
(`research/08_final_test_bangladesh/first_run/bangladesh_text_support.csv`) judged 8 to lean toward the correct
class, 3 toward the wrong class and 18 inconclusive. The code only accepts an explicit,
consistent statement such as "Impression: Pneumonia" and rejects hedged wording. The two
counts measure different things and both are recorded.

## How this was measured

The decision rules are a function of numbers that were already saved for all 200 images:
each model's two raw outputs, each model's calibrated score, and the free text MedGemma
wrote for every disagreement. Those saved numbers were fed back into the real
`run_review` function, so the decision is exact rather than estimated. No model was
loaded and nothing was re-predicted.

Three checks ran on every image, and all 200 passed all three:

1. Every model label came out the same as the saved one.
2. Every calibrated score matched to within 1e-9.
3. Every image contrast matched to within 1e-9.

The policy file, the validation metrics file, both checkpoints and the image manifest
were confirmed byte-identical by SHA-256 to the run that produced the saved numbers.
Every image was confirmed byte-identical to its manifest checksum.

Script: `replay_bangladesh.py`. Per-image table: `bangladesh_new_rule.csv` (200 rows).
All counts: `bangladesh_new_rule_summary.json`.

## Limitations

- One hospital, 200 images, one external source. Nothing here generalises to other
  hospitals.
- 61.7% accuracy on a 50/50 cohort is close to guessing. A system that keeps only 19.5%
  of healthy chests should probably not be answering at all on this distribution, so
  higher coverage is not by itself a better system.
- The measurement is exact for the decision but would not detect a change in the models
  or in image preprocessing. Neither was changed.
- The 70% cutoff was given as a requirement, not fitted to data. The saved policy's own
  threshold, fitted on validation data, was 0.60. At 0.60, 13 of the 29 disagreements
  would have been resolved instead of 4. The cutoff has not been changed.
- All scores are model scores. They are not clinically validated probabilities, and no
  generated text has been checked by a clinician.
- An earlier run of this same cohort used older decision rules and is kept unchanged in
  `research/08_final_test_bangladesh/first_run/` for reference.
