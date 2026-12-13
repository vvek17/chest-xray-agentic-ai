# 08. Final test on an unseen hospital (paper Sections VIII-A and VIII-B)

**Question.** How does the complete, frozen system perform on a hospital that was kept out of all training and model selection?

**Data.** 200 adult chest X-rays, 100 Normal and 100 Pneumonia, from the Dhaka Medical College Hospital archive in Bangladesh. Checksums were verified, publisher duplicates were grouped, and the images were screened against 19,996 images used earlier in the project.

## Results

| System | Answered | Correct | Errors | Deferred |
|---|---|---|---|---|
| MedSigLIP head alone | 200 | 116 | 84 | 0 |
| MedGemma head alone | 200 | 125 | 75 | 0 |
| Complete system | 175 | 108 | 67 | 25 |

- **Pneumonia.** 92 of 100 found, 1 missed, 7 deferred. Sensitivity among answered cases is 98.9%.
- **Normal.** Only 16 of 100 kept as normal, 66 called Pneumonia, 18 deferred. Specificity among answered cases is 19.5%.
- **Same deferral budget.** If MedGemma alone deferred its 25 least confident images, it would make 65 errors. The fusion therefore added nothing beyond deferral.

## A rule change to know about

The first run still used an older scope check, which rejected every case where the heads agreed, so it answered none of the 200 images. That check was removed. The saved model outputs of the same run were then decided again under the final rules, and no model output was recomputed. This makes the test near-blind rather than fully blind.

## What is in this folder

| Folder | Contents |
|---|---|
| [first_run/](first_run/) | Image selection (`select_bangladesh.py`), the pipeline run (`run_bangladesh.py`), raw model outputs (`bangladesh_pipeline_results.jsonl`), audits and the scope-check investigation |
| [final_rules/](final_rules/) | `replay_bangladesh.py` decides the saved outputs again under the final rules. It checks file fingerprints first and loads no model. |
| [routes/](routes/) | The 200 results split by route: models agreed, or models disagreed and MedGemma wrote an analysis |

## How to rerun the final decision

```sh
python research/08_final_test_bangladesh/final_rules/replay_bangladesh.py
```

The images are not in this repository, because the dataset is not ours to redistribute. They are expected in `Hybrid_Tested_Dataset_Bangladesh/`.
