# Prompt engineering and the combined model

This is one line of work, now finished and replaced. It was the attempt to get good answers by
writing better prompts for MedGemma, and by fusing MedGemma and MedSigLIP scores together.

The trained linear heads replaced all of it. Nothing here is loaded by the app.

## What is in each folder

| Folder | What it tested |
|---|---|
| `criteria_ensemble_v2/` | Giving MedGemma explicit criteria in the prompt, then voting |
| `criteria_ensemble_v2_softened/` | The same idea with softer wording |
| `zero_shot_ensemble/` | Several class sentences voting, instead of one sentence |
| `nih_zero_shot_ensemble/` | The same ensemble on NIH images |
| `nih_zero_shot_ensemble_20_each/` | The NIH ensemble with 20 images per class |
| `medgemma_20_40_70/` | An early MedGemma split, 20 train, 40 validation, 70 test per class |
| `medgemma_fresh_20_40_70/` | A rerun of that split |
| `hybrid_original_testing_20_40_70/` | The first hybrid test on that split |
| `new_distribution_fusion/` | Fusing MedSigLIP and MedGemma scores on the new distribution |
| `prompt_logs/` | Saved prompts and the answers that came back |
| `prompt_run_logs/` | Raw run logs |

## Loose files

The `combined_model_*` files are the metrics, the full score dump and the confusion and curve
figures for the fused model. The `prompt_test_*` and `prompt_pipeline_*` files compare the
combined model against MedGemma alone. The `.log` files are run output.

## Why it was replaced

Prompting a frozen model gave answers that moved around with the wording. A linear layer on
frozen features was both steadier and far cheaper: it trains in well under a second and the
checkpoint is about 25 KB. The current heads are in `results/multisource_corrected/` and
`results/medgemma_multisource_15_35_60/`.

The code that produced these files is still in `prompt_engineering/` at the top of the repo.
It was left there because Python imports it by that path.
