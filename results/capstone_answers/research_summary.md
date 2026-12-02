# Capstone research summary — five questions, answered from measured results

Date: 2026-12-01. Research prototype. Not a clinical diagnosis.

Every number below comes from a file already in this repository. Nothing was retrained,
no checkpoint, threshold or prompt was changed, and no earlier result file was
overwritten. The tables are `01` to `07` in this folder, and `scripts/build_answers.py`
rebuilds them all.

**Verification:** all six configurations in `01_hybrid_evaluation.csv` were recomputed
from the per-image records and match `results/hybrid_evaluation/results.csv` exactly,
with zero mismatches across correct, incorrect, TP, FP, TN, FN, coverage and accuracy.

---

## Question 1. Does the hybrid approach improve performance?

**On the validation cohort, yes. On the locked test cohort, no.**

All six settings in `evaluate_hybrid.py` were already complete: MedSigLIP alone,
MedGemma alone, equal-weight average, reliability-weighted average, agreement-only, and
the full controller. Each ran on 64 validation and 64 test images, patient-group
disjoint, 32 Normal and 32 Pneumonia in each. Nothing needed re-running.

| Configuration | Validation accuracy (answered) | Test accuracy (answered) | Test coverage |
|---|---:|---:|---:|
| MedSigLIP alone | 0.8594 | **0.8750** | 100% |
| MedGemma alone | 0.9062 | 0.7656 | 100% |
| Equal weight | 0.9062 | **0.8750** | 100% |
| Reliability weighted | 0.9219 | 0.8594 | 100% |
| Agreement only | 0.9298 | 0.8868 | 83% |
| Full controller | **0.9649** | 0.8667 | 94% |

On validation every hybrid setting beat MedSigLIP alone, and the full controller beat it
by 10.5 points. On the test cohort that reversed: the best hybrid setting that answers
every image ties MedSigLIP at 0.8750, and the reliability-weighted setting, which the
deployed policy uses, is **below** it at 0.8594.

The two settings that score higher on test do so only by refusing to answer. Agreement-only
reaches 0.8868 while declining 11 of 64 images, and the full controller reaches 0.8667
while declining 4.

MedGemma is the clearest case of the reversal: 0.9062 on validation, 0.7656 on test. The
weights and thresholds were chosen on the validation cohort and did not carry over.

**Answer:** the hybrid did not improve accuracy on the held-out test cohort. Where it
appears better it is buying accuracy with coverage, not with better predictions.

Full per-configuration metrics, including precision, recall, F1, sensitivity, specificity
and the confusion matrix, split Overall / Guangzhou / NIH: `01_hybrid_evaluation.csv`.

---

## Question 2. How effectively do MedSigLIP and MedGemma collaborate?

**Barely, and on the test cohort MedGemma's own answers made things worse.**

Two different things have to be separated, and `02_model_collaboration.csv` keeps them
apart: what MedGemma predicts on its own, and what the hybrid controller actually changes.

On the test 64, of MedSigLIP's 8 errors:

| Compared with | Errors fixed | Correct answers broken | Net |
|---|---:|---:|---:|
| MedGemma's own prediction | 2 | 9 | **−7** |
| Equal weight controller | 1 | 1 | 0 |
| Reliability weighted controller | 1 | 2 | −1 |
| Agreement only | 0 | 0 | 0 |
| Full controller | 1 | 1 | 0 |

On validation the same comparison is positive (MedGemma's own prediction: 5 fixed, 2
broken, net +3; reliability weighted: 4 fixed, 0 broken, net +4). The sign flips between
the two cohorts.

On the Bangladesh external cohort, of MedSigLIP's 84 errors the complete agent fixed
**1** and broke **1**. Net zero.

Both models were correct together on 47 of 64 test images and wrong together on 6. On
Bangladesh they were correct together 106 times and wrong together 65 times. There is no
case anywhere where they disagree and both are wrong, because with two classes a
disagreement means one of them is right.

**Answer:** the room to gain is real but small, and nothing in the project captures it.
Correction rate and error-introduction rate are close enough that net improvement is zero
or negative on every held-out cohort.

---

## Question 3. How reliable are agreement and disagreement?

**Agreement is reliable inside the training distribution and unreliable outside it.**

| Cohort | Agreement rate | Accuracy when both agree | Wrong agreements |
|---|---:|---:|---:|
| Validation 64 | 89.1% | 92.98% | 4 of 57 |
| Test 64 | 82.8% | 88.68% | 6 of 53 |
| **Bangladesh 200 (external)** | **85.5%** | **61.99%** | **65 of 171** |

The agreement rate hardly moves between cohorts, 83% to 89%, but the accuracy behind it
collapses from 93% to 62% once the images come from a different hospital. The two models
agree just as often and are right far less often, because they share the same blind spot.

On Bangladesh, of the 29 disagreements the current rules resolved **4** through the extra
analysis and sent **25** to a human. Of the 25, the class the combined score favoured was
the true class in **13**: correct answers that were withheld.

The offline cohorts cannot be scored this way, because that run predates the three-step
analysis and never generated the written report, so there is no step-3 output to replay.
`03_agent_reliability.csv` marks those cells "not available" rather than filling them in.

**Answer:** agreement should not be treated as confirmation. On external data it carries
very little information, and the one external number that matters, 61.99%, is barely
above chance on a balanced cohort.

---

## Question 4. Does it generalise to other datasets?

**It transfers unevenly, and the failure is concentrated in one class.**

Measured with the corrected multisource probe (`04_external_generalization.csv`, section A):

| Dataset | Images | Accuracy | Sensitivity | Specificity | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Original internal test | 1,400 | 0.9164 | 0.9143 | 0.9186 | 0.9742 |
| Guangzhou holdout | 150 | 0.9600 | 0.9467 | 0.9733 | 0.9973 |
| NIH holdout | 150 | 0.8333 | 0.8133 | 0.8533 | 0.8999 |
| IU Indiana (80) | 80 | 0.8875 | 0.8250 | 0.9500 | 0.9300 |
| CheXpert (Stanford) | 100 | 0.7500 | 0.9000 | **0.6000** | 0.8756 |
| Bangladesh (MedSigLIP) | 200 | 0.5800 | 0.9300 | **0.2300** | not measured |
| Bangladesh (MedGemma) | 200 | 0.6250 | 0.9600 | **0.2900** | not measured |

Sensitivity holds everywhere, between 0.81 and 0.96. Specificity falls from 0.97 on the
home hospital to 0.60 on CheXpert and 0.23 on Bangladesh. Almost every external error is
a healthy chest called Pneumonia.

### Experimentally confirmed

- **Shortcut learning.** A decision tree using only file size and image dimensions, with no
  pixels at all, reached 98.00% on Normal vs Pneumonia against the original model's 98.35%.
- **Dataset shift.** A classifier predicting the hospital from the frozen embeddings reached
  99.67% balanced accuracy. Hospital identity is strongly present in the embeddings.
- **The cause was source-class correlation, not hospital diversity.** A single-hospital probe
  trained on 700 balanced images scored 0.900 on Indiana, the best of five probes.
- **Linear probe generalisation.** NIH to Guangzhou 0.860, Guangzhou to NIH 0.853, within
  Guangzhou 0.953, within NIH 0.847.
- **Preprocessing is not the cause.** The same probe on the same images scored 0.650 with the
  original preparation and 0.6375 with the tidied one.
- **Confidence distribution is miscalibrated off-distribution.** On CheXpert the model ranks
  well (ROC-AUC 0.8756) but places its 0.5 line badly: 90% sensitivity, 60% specificity.
- **Why healthy images fail.** Wrong Normals sat further from the training Normal images than
  right ones (0.668 against 0.750, p = 0.005), while closeness to the training Pneumonia
  images did not differ (0.597 against 0.611, p = 0.94). Unfamiliarity, not pneumonia-likeness.
- **Safety check effectiveness.** The legacy four-class scope gate flagged 171 of 171
  Bangladesh agreements. Offline replay shows 94 would have passed the remaining gates, 66
  right and 28 wrong. The gate blocks nearly everything external and is not part of the
  current agent.
- **Prompt-based classification.** 0.900 against the probe's 0.985 on the internal test, and
  on Indiana the four-class prompt path answered Covid-19 or Tuberculosis on 43 of 80 images.

### Suspected but not isolated

- **Pediatric against adult.** Guangzhou is pediatric; NIH, Indiana, CheXpert and Bangladesh
  are adult, and performance drops on all of them. No experiment varied age while holding
  hospital, equipment and labelling constant, so age is not isolated as the cause.
- **Frontal against lateral.** Indiana contains lateral views and the model has no lateral
  training data. No experiment compared the two on a matched set.

**Answer:** it generalises for finding pneumonia and fails at recognising healthy chests.
The shortcut and the shift are measured facts; the age and view explanations are plausible
but untested here.

---

## Question 5. How does the complete agent perform end to end?

Measured on the Bangladesh 200, the only cohort that has been through the whole workflow:
upload, validity check, both models, agreement or disagreement, extra analysis when needed,
then a final answer or human review (`05_end_to_end_evaluation.csv`).

| Configuration | Answered | Coverage | Accuracy (answered) | Correct / all 200 | Sensitivity | Specificity | Wrong answers given |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1. MedSigLIP alone | 200 | 100% | 0.5800 | 0.5800 | 0.930 | 0.230 | 84 |
| 2. MedGemma alone | 200 | 100% | **0.6250** | **0.6250** | 0.960 | 0.290 | 75 |
| 3. Hybrid, no extra analysis | 200 | 100% | 0.5950 | 0.5950 | 0.980 | 0.210 | 81 |
| 4. Complete agent | 175 | 87.5% | 0.6171 | 0.5400 | 0.989 | 0.195 | **67** |

Timing, measured on that run: **3.20 s** per image when the models agree and no text is
generated, **18.49 s** when they disagree and the report is written, **5.42 s** averaged
over all 200. The inference figure still includes the legacy safety check, which the
current agent no longer runs, so the current agent is slightly faster than that.

Two explicit definitions, both reported in the table:

- **Incorrect acceptance rate** — answered and wrong, divided by all images. Complete agent:
  **0.335**, the lowest of the four, against 0.420, 0.375 and 0.405.
- **Incorrect rejection rate** — sent to a human although the class its combined score
  favoured was the true class, divided by all images. Complete agent: **0.065**, 13 images.

**Answer:** the complete agent does not win on accuracy. MedGemma alone, answering
everything, gets more images right. What the agent does is give out **17 fewer wrong
answers than MedSigLIP and 8 fewer than MedGemma**, by escalating 25 cases instead of
guessing. The price is 13 correct answers withheld. That is a safety trade, not an
accuracy gain, and it should be presented as one.

---

## What is not in these tables

- **MedSigLIP prompt scores** per image. The prompt path is not used by the agent or by the
  offline hybrid experiment, so `06_individual_predictions.csv` marks that column "not
  available" rather than inventing numbers. The prompt path's own measured results are in
  question 4 above.
- **Per-image timings for the offline cohorts.** That run did not record them. Only the
  Bangladesh run did, and those are the figures quoted.
- **The three extra analysis steps on the offline cohorts.** That run predates them.
- **ROC-AUC on Bangladesh per model.** Not computed in the saved run.
- Requirement 8 in the brief was cut off mid-sentence at "Use identical test". These tables
  use identical test images across every configuration within each cohort, which is the
  reading that makes the comparisons valid.

## Files in this folder

| File | Contents |
|---|---|
| `01_hybrid_evaluation.csv` | 36 rows: 6 configurations × 2 cohorts × Overall/Guangzhou/NIH |
| `02_model_collaboration.csv` | 13 rows: correction and error-introduction rates per cohort |
| `03_agent_reliability.csv` | 3 rows: agreement buckets and resolution counts per cohort |
| `04_external_generalization.csv` | 26 rows: per-dataset performance, then 13 findings marked confirmed or suspected |
| `05_end_to_end_evaluation.csv` | 5 rows: four configurations plus the superseded legacy-gate agent |
| `06_individual_predictions.csv` | 1,568 rows: one per image per configuration |
| `07_master_comparison.csv` | 25 rows: the headline comparison across questions 1, 4 and 5 |
| `bangladesh_agent_detail.csv` | 200 rows: every field the current agent produced per image |
| `scripts/build_answers.py` | rebuilds all of the above from the saved experiments |
