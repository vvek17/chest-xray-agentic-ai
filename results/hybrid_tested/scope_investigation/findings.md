# Why the Bangladesh class-scope check sent every agreement to review

I reproduced the saved scope score and decision on all 171 Bangladesh agreements, one image at a time. The old four-class MedSigLIP head ranked Tuberculosis first on 145 images and COVID-19 first on 16. On the other 10, Normal or Pneumonia ranked first, but the combined COVID-19 and Tuberculosis score still exceeded the 0.20 cutoff. All 171 passed the X-ray similarity check before reaching scope.

## Which checkpoint runs this check?

The class-scope check uses the original `models/probe_medsiglip-448.pth`. It runs on the same frozen MedSigLIP image encoder, with its own feature scaling and four-class linear layer. It adds two independent sigmoid scores, one for COVID-19 and one for Tuberculosis. Each score can reach 1, so their sum can reach 2. The check also flags an image if one of those two labels ranks first.

The new hybrid's MedSigLIP classifier is `results/multisource_corrected/multisource_probe.pth`, and its MedGemma classifier is a separate binary head. The old head can run alongside both. Its scope score was selected separately on the original dataset, and the hybrid's saved calibration applies only to its two binary heads. This replay shows that the old scope rule did not transfer reliably to these binary test images.

## Why were the scores high?

The old head's median Bangladesh scores were **0.977 for Tuberculosis** and **0.358 for COVID-19**. On the original Normal/Pneumonia sample, the medians were **0.016** and **0.077** respectively. The median combined score rose from **0.102** to **1.271**.

I compared Normal images with Normal images, and Pneumonia images with Pneumonia images. The same feature encoder and fixed classifier produced much higher raw numbers for Tuberculosis on Bangladesh images. The increase was 6.81 raw score units for reference Normal and 9.20 for reference Pneumonia. The differences in the encoded images reproduced those increases. This is evidence that the old classifier responds differently to these datasets. The comparison leaves the exact image cue unresolved.

An offline comparison converted the same four raw scores with softmax, which makes them add up to 1. The unchanged cutoff and top-class rule would still flag 167 of 171. This helps explain why the independent sigmoid sum is only part of the effect. The live score conversion and rules were left untouched.

## What preprocessing did

The saved result reproduced with the app's grayscale conversion and two passes of its border cleaner. The Bangladesh PNGs already had identical color channels. The cleaner cropped 149 images and kept 22 at full size because the candidate crop would retain less than half the frame. A second cleaning changed two images. The class-scope check failed for every case with one pass as well.

| Offline input comparison | Scope rule flagged |
|---|---:|
| Existing two cleaning passes | 171 / 171 |
| One cleaning pass | 171 / 171 |
| Grayscale only | 171 / 171 |
| Remove only the publisher's black side margins | 171 / 171 |
| Use the new binary model's square input preparation for the old scope head | 171 / 171 |

These are isolated input comparisons. They show that the tested crop and padding differences do not explain the mass scope failure.

## Comparison with earlier datasets

These rows contain images labeled Normal or Pneumonia. The corrected hybrid, NIH, and CheXpert rows are scope replays on the earlier saved cohorts. The original corrected hybrid evaluation used a different set of controller checks.

| Cohort | Scope stopped | Rate |
|---|---:|---:|
| Original regression-test sample | 3 / 20 | 15.0% |
| Corrected Guangzhou test | 8 / 24 | 33.3% |
| Corrected NIH test | 40 / 40 | 100.0% |
| Earlier IU Indiana test | 37 / 40 | 92.5% |
| Earlier external NIH test | 197 / 200 | 98.5% |
| Earlier CheXpert test | 100 / 100 | 100.0% |
| Bangladesh agreements | 171 / 171 | 100.0% |

At the same time, scope flagged all 20 originally tested COVID-19 and Tuberculosis examples. This shows it served its intended purpose on those examples, while sending most supported images to review in several external cohorts. The external cohorts here test rejection of images labeled Normal or Pneumonia. External detection of truly out-of-scope diseases remains unevaluated.

## How many were blocked only by scope?

**166 of 171** showed scope as the only recorded reason. The other five also failed the saved hybrid reliability checks. The old checker stops at the scope rule, so its report does not show failures of its later checks.

I recalculated the scores for the later checks offline, using one image at a time. **94 of the 171 would pass all other rules.** Of those 94 shared labels, 66 matched the dataset and 28 were wrong. These remain review cases in the original evaluation.

| First other blocker in the offline replay | Cases |
|---|---:|
| Original two-class score below 0.80 | 42 |
| Original two-class label disagreed with the shared label | 30 |
| Saved hybrid reliability checks withheld the answer | 5 |
| Passed every other rule | 94 |

The replay used local images with the saved checkpoints. The Bangladesh result file was verified by hash before and after the audit.

- [Scores by image and preprocessing](scope_scores.csv)
- [Exact downstream checks](downstream_checks.csv)
- [Summary and raw score comparisons](scope_summary.json)
- [Checkpoint and rule provenance](provenance.json)
