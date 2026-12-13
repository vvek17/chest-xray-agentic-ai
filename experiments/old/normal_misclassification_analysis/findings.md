# Why the model called 20 healthy CheXpert X-rays "pneumonia"

Run 30 November 2026. Investigation only. Nothing was changed: no retraining,
no new threshold, no edit to the model, the app, the prompts or the checkpoints.

## The short answer

**The wrong pictures do not look like pneumonia to the model. They look like
"not one of my normals".**

The model has only a two-way choice. When a healthy X-ray falls outside its
narrow idea of healthy, the leftover score has nowhere to go but Pneumonia.

This is supported by measurement, and it is the only explanation that is.

## What we compared

50 healthy CheXpert X-rays. The model got 30 right and 20 wrong. We measured
16 things about every picture and tested each one.

### Things that ARE different (measured)

| Measurement | Wrong (20) | Right (30) | p-value |
|---|---:|---:|---:|
| Closeness to the training **Normal** pictures | 0.668 | **0.750** | 0.005 |
| Normal closeness minus Pneumonia closeness | 0.071 | **0.139** | 0.001 |
| Closeness to the nearest training picture of any kind | 0.750 | **0.806** | 0.007 |
| Closeness to the training **Pneumonia** pictures | 0.597 | 0.611 | **0.94** |

Read the last row carefully. **The wrong pictures are no closer to pneumonia
than the right ones.** They are simply further away from the normals the model
was trained on, and further from the training data as a whole.

So the model did not see pneumonia. It failed to recognise health.

### Things that are NOT different (measured, all ruled out)

| Measurement | Wrong | Right | p-value |
|---|---:|---:|---:|
| Patient age | 55 | 46.5 | 0.22 |
| Sex is male | 13/20 | 19/30 | 1.00 |
| View is AP | 10/20 | 11/30 | 0.39 |
| Width / height / aspect ratio | 390 / 320 / 1.22 | 371 / 320 / 1.16 | 0.17 / 0.09 / 0.23 |
| Contrast | 0.290 | 0.290 | 0.90 |
| Sharpness | 751 | 782 | 0.91 |
| Black borders | 0.046 | 0.047 | 0.34 |
| Very bright pixels (metal, tubes, labels) | 0.053 | 0.054 | 0.30 |
| Padding added to make a square | 0.180 | 0.138 | 0.13 |
| Has support devices (CheXpert label) | 9/20 | 8/30 | 0.23 |

None of the obvious image faults explains it. Not resolution, not brightness
contrast, not sharpness, not borders, not visible equipment, not age, not sex,
not the view.

One measurement, brightness, came out "significant" at p = 0.0025 — but the
actual difference is 0.5055 against 0.5092, which is four thousandths on a
0-to-1 scale. That is a real difference that is far too small to matter. It is
a good reminder that a small p-value does not mean a large effect.

## The scores tell the same story

![score distribution](figures/score_distribution.png)

Look at the right-hand chart. The **pneumonia** pictures (orange) pile up hard
against 1.0 — the model is sure about them. The **healthy** pictures (blue) are
spread thinly all the way from 0 to 0.7.

That shape is the whole problem. The model has a sharp, confident idea of
pneumonia and a vague, spread-out idea of healthy. Any healthy picture that
drifts past 0.5 becomes a false alarm, and on a new hospital plenty of them
drift.

The median scores say it plainly: healthy pictures get 0.369, pneumonia
pictures get 0.935. The two groups do separate — the ROC-AUC is 0.876 — but the
healthy group has a long tail that crosses the line.

## What the deciding line would do (we did not move it)

| Deciding line | Healthy kept | False alarms | Pneumonia found | Balanced accuracy |
|---:|---:|---:|---:|---:|
| **0.5 (current)** | 30/50 | 20 | 45/50 | **0.750** |
| 0.6 | 36/50 | 14 | 41/50 | 0.770 |
| **0.7** | 41/50 | 9 | 41/50 | **0.820** |
| 0.8 | 45/50 | 5 | 34/50 | 0.790 |
| 0.9 | 47/50 | 3 | 29/50 | 0.760 |

A line at 0.7 would cut false alarms from 20 to 9 and still find 41 of 50
pneumonia cases. **But choosing it from this table would be cheating**, because
we would be picking the line using the very pictures we are scoring. It has to
be chosen on separate data. This table shows the size of the opportunity, not a
decision.

**Followed up on 2 December 2026, and the warning was right.** 0.7 was measured
on the seven other test sets it was not chosen from. It was worse on every one
of them, including both unseen-hospital sets. The line stays at 0.5. See
[experiments/current/threshold_validation/findings.md](../../current/threshold_validation/findings.md).

## Looking at the pictures, and reading every label

![examples](figures/example_comparison.png)

Top row: the six worst mistakes. Bottom row: the six most confident correct
answers.

In the top row the white text burned into the picture reads **PORT AP
SEMI-ERECT**, **PORT;SUPINE**, **PORT/SEMI-UP**, **AP PORT SEMI-UPRIGHT**.
"PORT" means portable - a machine wheeled to the bedside of a patient too
unwell to walk to the X-ray department.

That looked like the answer. **It was not.** No OCR tool was installed, so the
text strip of all 50 healthy pictures was cropped and read by eye
(`figures/text_strips_page1.png` to `page5.png`, readings in
`burned_in_text_readings.csv`).

| Feature | Wrong (20) | Right (30) | p-value |
|---|---:|---:|---:|
| Text contains "PORT" | 5 (25%) | 5 (17%) | **0.49** |
| Any bedside wording (PORT, SUPINE, SEMI-ERECT, SITTING) | 8 (40%) | 6 (20%) | **0.20** |

Neither is close to significant. **Portable films are not more likely to be
wrong.** The impression came from looking at the six worst mistakes, and it did
not survive looking at all fifty. This is recorded here as a corrected lead,
not a finding.

One real thing did survive. Among the 20 mistakes, the portable ones are scored
far more confidently:

| Among the 20 mistakes | Mean pneumonia score |
|---|---:|
| with "PORT" text (n=5) | **0.841** - the scores are 0.97, 0.93, 0.93, 0.86, 0.51 |
| without (n=15) | 0.650 |
| | p = **0.033** |

Across all 50 healthy pictures the same comparison gives 0.562 against 0.381,
p = 0.107, which is not significant.

So portable films are not wrong more often, but when they are wrong the model
is much surer of itself. The four most confident false alarms are all portable.
Confident mistakes are the dangerous kind, so this is worth remembering even
though the headline hypothesis failed.

## What our training data contains

Checked while following this up:

| Source | Images | AP | PA | Portable recorded |
|---|---:|---:|---:|---|
| NIH | 700 | 299 (43%) | 401 (57%) | no |
| Guangzhou | 700 | - | - | **no view field at all** |

Half the training set carries no view information and neither source marks
portable films. So we cannot count how many bedside X-rays the model was
trained on. That is a gap in what we can know, not a measurement.

## Which regions moved the score

![region maps](figures/region_maps.png)

We hid one block of the picture at a time and watched the score.

| Case | Score | Biggest effect | Size |
|---|---:|---|---:|
| worst mistake | 0.97 | row 1, col 2 (top) | 0.060 |
| 2nd worst mistake | 0.93 | row 2, col 3 | 0.148 |
| most confident correct | 0.02 | row 4, col 1 | 0.005 |
| 2nd most confident | 0.04 | row 4, col 4 | 0.005 |

On the mistakes, hiding a block changes the score by 0.06 to 0.15. On the
correct answers it changes almost nothing, 0.005. So the wrong answers rest on
a few specific areas, while the correct answers are stable wherever you poke
them.

**This does not show a medical abnormality and must not be read as one.** It
shows which parts of the image the score depends on, nothing more.

## Summary of what is proved and what is not

**Proved by measurement**
- The wrong pictures are further from the training normals (p = 0.005).
- Their margin between normal and pneumonia is half as large (p = 0.001).
- They are further from the training set as a whole (p = 0.007).
- They are **not** more pneumonia-like (p = 0.94).
- Age, sex, view, size, shape, contrast, sharpness, borders, bright objects,
  padding and labelled support devices do **not** explain it.

**Tested and NOT supported**
- Portable bedside films are not more likely to be misclassified
  (25% against 17%, p = 0.49). This was my initial hypothesis and it is wrong.
- Visible equipment, tubes and lines do not explain it, by two separate
  measures: the CheXpert Support Devices label (p = 0.23) and the share of very
  bright pixels (p = 0.30).

**Not proved, still open**
- Portable films are the most confident mistakes (p = 0.033 within the error
  group, but p = 0.107 across all 50). With 5 pictures in that group this could
  still be chance. It needs a larger sample.
- CheXpert labels are made by software reading reports. "No Finding" may hide a
  real problem, so some of the 20 may not be truly healthy. Only a clinician
  reviewing the 20 can settle this.
- The scores are not calibrated. 0.9 does not mean a 90% chance of pneumonia.
- We cannot say how many portable films the model was trained on, because
  neither training source records it.

## Limitations of this investigation

Read the conclusions with these in mind.

- **Small numbers.** 20 wrong against 30 right. Only a large difference can
  show up at this size. Several comparisons that look suggestive, such as
  bedside wording at 40% against 20%, would need roughly four times the data
  before they could be called real.
- **Many comparisons.** 19 measurements were tested. At p < 0.05 you expect
  about one false alarm by chance alone. The embedding results survive this
  concern because they are far below 0.05 and they agree with each other; the
  brightness result almost certainly does not.
- **Statistically significant is not the same as important.** Brightness
  differed at p = 0.0025 but by four thousandths on a 0-to-1 scale. It cannot
  matter.
- **The labels are machine-made.** CheXpert labels come from software reading
  reports, not from a doctor looking at the picture. Some of the 20 "healthy"
  images may not be healthy, which would mean the model was partly right and
  the comparison is measuring the wrong thing.
- **No clinical reading.** Nobody with medical training looked at these
  pictures. We cannot say whether any of the 20 shows a genuine finding.
- **The region maps show sensitivity, not disease.** Hiding a block changes the
  score. That tells you where the score comes from. It does not show an
  abnormality, and must never be presented as one.
- **The text was read by eye.** No OCR was available. Faint or partly cut text
  may have been missed, which would understate the portable counts in both
  groups.
- **These pictures are now used.** The 50 healthy CheXpert images have been
  examined in detail. They can no longer serve as an untouched test for any fix
  that comes out of this investigation.
- **One model, one hospital.** Everything here describes the corrected
  multisource probe on CheXpert. It may not hold for another model or another
  hospital.

## What might help, and how to check it honestly

| Idea | Why it might work | How to test it without cheating |
|---|---|---|
| Add healthy X-rays from more hospitals, especially portable films | Widens the model's idea of healthy, which is the measured problem | Train again, test on CheXpert and Indiana, both untouched |
| ~~Choose the deciding line on a validation set from a new hospital~~ **Tested 2 Dec 2026. Rejected.** | The ranking is good (AUC 0.876); only the line is misplaced | Done: 0.7 was measured on 7 other test sets and was worse on all 7. [threshold_validation](../../current/threshold_validation/findings.md) |
| Add a third answer, "not sure", for pictures far from the training data | Distance from training normals already predicts the mistakes | Measure how many false alarms become "not sure" instead |
| Calibrate the scores | 0.9 should mean 90% | Check on held-out data from a hospital not used for fitting |

The first idea attacks the cause. The second and third manage the symptom but
would help patients sooner. None of them should be judged on the CheXpert
pictures used here, because they have now been looked at.

## Files

| File | What it holds |
|---|---|
| `group_comparison.csv` | all 19 comparisons with p-values |
| `normal_images_measured.csv` | every measurement for all 50 healthy pictures |
| `predictions_with_all_labels.csv` | the 100 test pictures with every CheXpert label |
| `threshold_what_if.json` | the deciding-line table (nothing was changed) |
| `region_map_results.json` | the block-hiding numbers |
| `chexpert_normal_embeddings.npz` | the 50 healthy pictures as numbers |
| `figures/` | the three charts above |
| `scripts/` | how it was done |

Research prototype. Not checked for clinical use.
