# Old experiments

These are kept on purpose. They are the record of what was tried and what was learned.
Each folder still holds its own CSVs and JSONs, so you can open one and show that one result.

Nothing here is loaded by the running app. Nothing here was retrained to put it in this folder.

## Replaced by something newer

### `multisource_rebuild_superseded/`
30 November 2026. Asked: did mixing two hospitals fix the pneumonia classifier?

It found two separate things. The retrained probes were much better on a hospital they had
never seen: pneumonia detection on the Indiana images went from 12 of 40 to 33 of 40. But
mixing two hospitals was **not** what caused the gain, because the single-hospital control
probe improved just as much.

**Why it is here:** this run had a data leakage problem. `results/multisource_corrected/`
is the clean rerun and is what the app uses. Read `findings.md` inside for the detail.

### `medsiglip_first_runs/`
29 November 2026. The first MedSigLIP probe comparison: k-NN, logistic regression, a linear
probe and zero-shot text matching, all on frozen features. Keeps the original validation and
test metrics, per-class results, confusion matrices and learning curves, plus 9 checkpoints.

**Why it is here:** replaced by `results/multisource_corrected/`.

### `medgemma_covid19_archived/`
29 November 2026. The four-class Covid-19 MedGemma work, in three sub-runs:
`medgemma/`, `medgaama/` and `medgemma_prompt/`. Holds 8 checkpoints and the dataset splits.

**Why it is here:** replaced by `results/medgemma_multisource_15_35_60/`, the two-class head
the app loads today.

### `prompt_and_fusion_experiments/`
November 2026. The whole prompt-engineering and combined-model line of work in one folder:
criteria-hint ensembles, zero-shot sentence ensembles, the 20/40/70 MedGemma splits, the
score fusion attempt, the combined-model metrics and figures, and the raw prompt logs.

**Why it is here:** the trained linear heads replaced the prompt approach completely.

## One-off investigations, never replaced

These answered a question once. They were not meant to become part of the pipeline.

### `normal_recognition/`
1 December 2026. Tested whether the two frozen binary classifiers could recognise Normal
Bangladesh X-rays better using only their own scores. The app's safety rules were left alone.

### `normal_misclassification_analysis/`
30 November 2026. Asked why the model called 20 healthy CheXpert X-rays "pneumonia".
Investigation only: no retraining, no new threshold, no edit to the model or the app.
Includes a burned-in-text check, because text printed on an X-ray can shift the answer.

### `pneumonia_external_investigation/`
30 November 2026. Both models missed most of the 20 IU Indiana Pneumonia images. Found two
separate causes: MedSigLIP's classifier score fell sharply, while MedGemma's score moved only
a little, but that little was enough to cross its 50% boundary.

### `pneumonia_prediction_trace/`
30 November 2026. A two-image walkthrough of how each model reaches its answer, from image
patches to the final number. Seed 42 picked the two images before any prediction was made.
Includes occlusion maps. Good for explaining the models to someone.

### `iu_indiana_medsiglip/`
30 November 2026. The four-class MedSigLIP zero-shot text matching on 80 IU Indiana images.

| Prompt style | Correct | Accuracy | Out-of-scope answers |
|---|---|---|---|
| Editable guidance | 32 of 80 | 40.00% | 43 |
| Four descriptions | 33 of 80 | 41.25% | 41 |

The important part is not the accuracy. It is that **Pneumonia was found in only 1 of the 40
pneumonia images**. Most were called Covid-19 or Tuberculosis, which are classes this data
does not contain.

### `iu_indiana_medgemma/`
30 November 2026. The same 80 IU Indiana images through MedGemma. 43 of 80 correct, 53.75%.
All 40 Normal images were called Normal. But 37 of the 40 Pneumonia images were also called
Normal, so only 3 pneumonia cases were found.

Together these two folders are the clearest evidence of the external generalisation problem.
