# Every experiment in this project

One folder per experiment. Each folder keeps its own CSVs, JSONs and its own notes file,
so you can open one folder and understand that experiment on its own.

Nothing here was retrained to build this index. These are the saved runs.

## How to read this page

- **Live** means the running app loads this file today.
- **Current** means the numbers are still quoted in the write-ups.
- **Old** means something newer replaced it, or it was a one-off investigation.

Old experiments are kept on purpose. They are the record of what was tried.

## Current experiments

They live in `results/`. The folder name is not changed, because code imports some of
these paths. See `results/README.md`.

| Folder | Date | Status | What it answers |
|---|---|---|---|
| `results/multisource_corrected/` | 30 Nov 2026 | **Live** | The main Normal vs Pneumonia head. Holds `multisource_probe.pth`, which the app loads. |
| `results/medgemma_multisource_15_35_60/` | 30 Nov 2026 | **Live** | The MedGemma head. Holds `linear_probe.pt`, which the app loads. |
| `results/hybrid_evaluation/` | 1 Dec 2026 | **Live** | The controller that combines the two heads. Also imported as Python code. |
| `results/conditional_review/` | 1 Dec 2026 | **Live** | The review session database the app writes to. Not an experiment. |
| `results/medgemma/` | 29 Nov 2026 | **Live** | The first MedGemma head. The Streamlit evaluation page still reads it. |
| `results/hybrid_tested/` | 1 Dec 2026 | Current | The 200 Bangladesh X-rays through the whole pipeline. |
| `results/hybrid_rule_update/` | 1 Dec 2026 | Current | The same 200 images re-decided with the fixed rule. |
| `results/unseen_external_evaluation/` | 30 Nov 2026 | Current | 100 CheXpert images the models had never seen. |
| `results/capstone_answers/` | 1 Dec 2026 | Current | The CSVs answering the five capstone questions. |
| `experiments/current/hybrid_pipeline/` | 2 Dec 2026 | Current | Three CSVs splitting the hybrid by the route each image takes. |
| `experiments/current/threshold_validation/` | 2 Dec 2026 | Current | Tests the 0.7 deciding line on all 8 test sets. It was rejected. The line stays at 0.5. |

Also current, but not under `results/`:

| Folder | What is in it |
|---|---|
| `metrics_results/evaluations/frozen_nih_threshold/` | The frozen NIH cut-off protocol, step 1 to step 6 |
| `metrics_results/evaluations/` loose files | Softmax against sigmoid, and the NIH external numbers |
| `metrics_results/evaluations/medsiglip_saved_scores/` | Saved MedSigLIP scores and the upload check numbers |
| `reports/` | The summary CSVs made for other people to read |

## Old experiments

They live in `experiments/old/`. See `experiments/old/README.md` for why each one is there.

| Folder | Date | Replaced by |
|---|---|---|
| `multisource_rebuild_superseded/` | 30 Nov 2026 | `results/multisource_corrected/` |
| `medsiglip_first_runs/` | 29 Nov 2026 | `results/multisource_corrected/` |
| `medgemma_covid19_archived/` | 29 Nov 2026 | `results/medgemma_multisource_15_35_60/` |
| `iu_indiana_medsiglip/` | 30 Nov 2026 | Folded into `multisource_corrected` as the Indiana test sets |
| `iu_indiana_medgemma/` | 30 Nov 2026 | Folded into the hybrid evaluation |
| `normal_recognition/` | 1 Dec 2026 | One-off investigation, not replaced |
| `normal_misclassification_analysis/` | 30 Nov 2026 | One-off investigation, not replaced |
| `pneumonia_prediction_trace/` | 30 Nov 2026 | One-off investigation, not replaced |
| `pneumonia_external_investigation/` | 30 Nov 2026 | One-off investigation, not replaced |
| `prompt_and_fusion_experiments/` | Nov 2026 | The trained linear heads replaced the whole prompt approach |

## Old code, left where it is

This code is **not** moved, because Python imports it by its folder path. Moving it would
break the tests and the app.

| Folder | What it is |
|---|---|
| `old_experiments/` | The first model code, before MedSigLIP |
| `prompt_engineering/` | The 9 scripts that ran the old prompt tests |
| `prompt_enginnering/` | 3 newer scripts. The name is misspelled, but `frontend/prompt_classifiers.py` imports it, so it cannot be renamed on its own. |
| `backend/medgemma.py`, `backend/zero_shot_ensemble.py`, `backend/dual_backbone.py`, `backend/frozen_scores.py` | Old modules. Still imported by `prompt_engineering/` and some tests. |

## A note on what was never trained

MedSigLIP and MedGemma were never fine-tuned anywhere in this project. Both stay frozen.
The only thing ever trained is a single linear layer on top of frozen features,
`nn.Linear(1152, number_of_classes)`. The checkpoints are 21 to 30 KB for that reason.
