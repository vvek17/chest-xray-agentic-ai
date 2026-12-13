# Hybrid pipeline results

Three CSV files. They all describe the same pipeline, split by the road an image takes.

No training was done to make these files. Every number is read from result files that were
already saved. Where a number was never saved, the cell says "Not available".

## How the pipeline decides

```
X-ray comes in
   |
   +-- MedSigLIP head gives a label
   +-- MedGemma head gives a label
   |
   +-- Both said the same?
   |      YES -> answer given straight away. No extra analytics.      -> file 3
   |      NO  -> MedGemma does extra analysis, scores are combined.   -> file 2
   |             Clears the cutoff? answer given. If not -> human review.
```

## The three files

| File | What is in it | Rows |
|---|---|---|
| `Hybrid_Full_Pipeline_Results.csv` | The whole hybrid, all settings, all metrics. Start here. | 42 |
| `Hybrid_MedGemma_Extra_Analytics.csv` | Only the images where MedGemma did extra analysis. | 62 |
| `Hybrid_Direct_Result_No_Extra_Analytics.csv` | Only the images where both models agreed and the answer came straight out. | 288 |

Each file has a `Row type` column. `Summary` rows are group totals. `One image` rows are one
X-ray each.

## Two test sets are in these files

**Multisource v2 held-out cohort, 128 images.** Guangzhou and NIH. Split into 64 validation
and 64 test. The 64 validation images were used to tune the controller. The 64 test images
were never used for tuning.

**Bangladesh test set, 200 images.** 100 Normal and 100 Pneumonia. Test only. The models were
never trained on it.

## The headline numbers

| Test set | Images | Answered | Sent to human | Correct | Accuracy on answered |
|---|---|---|---|---|---|
| Held-out, validation | 64 | 57 | 7 | 55 | 96.49% |
| Held-out, test | 64 | 60 | 4 | 52 | 86.67% |
| Bangladesh | 200 | 175 | 25 | 108 | 61.71% |

Accuracy is counted only on the images the agent answered. The images it sent to a human have
no answer, so they cannot be right or wrong.

## Two kinds of "extra analytics"

The two test sets used a different extra step. File 2 has a column
`Kind of extra analytics` that tells you which one.

- **Held-out 128 cohort:** numbers only. The two head scores are combined with saved weights.
  No written text.
- **Bangladesh 200:** MedGemma also writes a description of the X-ray, and that text is read
  for support. This is the version that runs in the live app.

## What the extra analysis actually achieved on Bangladesh

29 of the 200 images were disagreements. Extra analysis ran on all 29.

| Outcome | Count | Share of the 29 |
|---|---|---|
| Written analysis supported the correct answer | 8 | 27.59% |
| Written analysis supported the wrong answer | 3 | 10.34% |
| Written analysis was inconclusive | 18 | 62.07% |
| Failed to run | 0 | 0% |

After the extra step only 4 of the 29 cleared the 70 percent combined score. 2 of those 4 were
correct. The other 25 went to human review.

Read plainly: on this test set the extra analysis mostly did not settle the disagreement.

## The weak spot of the direct path

On Bangladesh, 171 images took the direct path. Of those, **65 were cases where both models
agreed and both were wrong**. Agreement is not proof of being right. Nothing in the pipeline
flags those 65, because there was no disagreement to notice.

## Where the numbers come from

Every row has a `Source file` column with the saved file it was read from. The main ones:

- `research/05_hybrid_model/results.csv` and `individual_predictions.csv`
- `research/05_hybrid_model/controller_validation_policy.json`
- `research/08_final_test_bangladesh/first_run/bangladesh_summary.json` and `bangladesh_truth_table.csv`
- `research/08_final_test_bangladesh/final_rules/bangladesh_new_rule.csv` and `bangladesh_new_rule_summary.json`

## One superseded row

The last row of file 1 is the first Bangladesh run. It answered 0 of 200, because the old
four-class scope gate called 171 images out of scope. That gate was fixed. The row is kept so
the change is visible, and it is marked SUPERSEDED.

## What is not saved anywhere

- Training time for the MedSigLIP head and for the controller. Never written to disk.
- Per-image inference time for the 128 cohort.
- ROC AUC for the Bangladesh hybrid runs.

The MedGemma head training time is saved: 0.0117 seconds. The whole Bangladesh pipeline took
1083.5 seconds for 200 images, which is 5.42 seconds per image.
