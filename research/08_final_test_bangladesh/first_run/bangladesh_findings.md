# Bangladesh hybrid pipeline test (superseded run)

> **Superseded.** This run used the older decision rules, which sent every disagreement to a
> human and also applied the four-class scope gate. The project's current Bangladesh result is
> [research/08_final_test_bangladesh/final_rules/findings.md](../final_rules/findings.md). This file is kept
> unchanged below as the record of that earlier run.

The agent gave **0 direct answers out of 200** and requested human review on **200**. Of its direct answers, **0 were correct and 0 were wrong**. No reviewer submitted a decision in this batch.

## Dataset

The sample contains 100 Normal and 100 Pneumonia images taken only from the publisher's Test split, using seed 42. The ZIP has 700 images per class in Training and 150 per class in Validation and Test. The metadata agreed with the label folders, and all 300 Test file checksums matched. The publisher describes the labels as based on radiology reports from Dhaka Medical College Hospital. [Original dataset and license](https://data.mendeley.com/datasets/9mkbjw63rs/1)

The sample has 200 distinct publisher groups, byte hashes, and grayscale pixel hashes. The selection excluded 35 publisher-marked copies. Comparison with 19,996 distinct prior file hashes and their decoded images found 0 exact matches and 1 possible near match, which was excluded. The near-match screen compared perceptual fingerprints and pixel correlation. Patient IDs are unavailable across datasets, so this checks for repeated images. The selected PNGs were copied byte-for-byte.

## Initial predictions

| Outcome | Images | Share of all 200 |
|---|---:|---:|
| Both correct and agree | 106 | 53.00% |
| Both wrong and agree | 65 | 32.50% |
| Only MedSigLIP correct | 10 | 5.00% |
| Only MedGemma correct | 19 | 9.50% |
| Missing model result | 0 | 0.00% |
| Any agreement | 171 | 85.50% |
| Any disagreement | 29 | 14.50% |

When the models agreed, their shared label was correct **61.99%** of the time.

| Model | Correct | Wrong | Missing | Correct out of 200 |
|---|---:|---:|---:|---:|
| MedSigLIP | 116 | 84 | 0 | 58.00% |
| MedGemma | 125 | 75 | 0 | 62.50% |

## Additional MedGemma analysis

The existing workflow called for extra analysis on **29 images (14.50%)**. The following outcomes compare the direction of the generated text with the dataset label. Text that clearly favors Pneumonia counts as support for Pneumonia. A clear-lung interpretation with no competing positive finding counts as support for Normal. Text with both sides, a different abnormality, alternatives without a preference, or a cutoff before a clear direction counts as inconclusive. This is scoring the text for the experiment. The described findings remain unverified. Human review is tracked separately.

| Text outcome | Images | Share of analysis cases | Share of all 200 |
|---|---:|---:|---:|
| Supports correct answer | 8 | 27.59% | 4.00% |
| Supports wrong answer | 3 | 10.34% | 1.50% |
| Inconclusive | 18 | 62.07% | 9.00% |
| Unsuccessful | 0 | 0.00% | 0.00% |

## Agent answers and human involvement

| Outcome | Images | Share of all 200 | Share of direct answers |
|---|---:|---:|---:|
| Direct answers | 0 | 0.00% | — |
| Direct answers correct | 0 | 0.00% | — |
| Direct answers wrong | 0 | 0.00% | — |
| Human review required | 200 | 100.00% | — |
| Human reviews completed | 0 | 0.00% | — |
| Human reviews still pending | 200 | 100.00% | — |

The agent issued no final class labels, so accuracy on direct answers could not be calculated. The agent gave a correct answer on **0.00%** of all 200 images. Its coverage was **0.00%**.

| Dataset label | Answered Normal | Answered Pneumonia | Uncertain |
|---|---:|---:|---:|
| Normal | 0 (0.00%) | 0 (0.00%) | 100 (100.00%) |
| Pneumonia | 0 (0.00%) | 0 (0.00%) | 100 (100.00%) |

One case can trigger more than one review rule. The CSV contains the exact reason and model output for each image.

| Reason for human review | Images | Share of reviews | Share of all 200 |
|---|---:|---:|---:|
| Outside supported class scope | 171 | 85.50% | 85.50% |
| Models disagreed | 29 | 14.50% | 14.50% |
| Shared label support below threshold | 3 | 1.50% | 1.50% |
| Weighted score conflicts with shared label | 2 | 1.00% | 1.00% |

The existing scope check uses the combined COVID-19 and Tuberculosis scores. In 171 cases, that sum met or exceeded the rejection threshold of 0.20. It ranged from 0.352 to 1.966 in the cases with this review reason. The check adds two separate model scores, so the sum can exceed 1.

## Saved files

- [Selected images and labels](bangladesh_selected_manifest.csv) and [dataset audit](bangladesh_dataset_audit.json)
- [Per-image truth table, review reasons, and text](bangladesh_truth_table.csv) and [all counts and percentages](bangladesh_summary.json)
- [Raw saved pipeline output](bangladesh_pipeline_results.jsonl) and [text support scoring](bangladesh_text_support.csv)

The batch used the installed checkpoints, saved policy, and existing Agent review function on the Mac. Dataset labels were used for scoring after inference. No reviewer decisions were generated by the batch.
