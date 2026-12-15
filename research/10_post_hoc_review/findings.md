# Paper review audit (2026-12-10)

A critical review of `paper/main.tex` against the saved project results. No model was trained, retrained or rerun. All new numbers come from saved prediction files and are reproduced by `audit.py`, which writes `results.json`. `make_calibration_figure.py` draws `paper/figures/bangladesh_calibration.png`.

Backups of the paper from before this review were stored in `paper/backup/`. That folder is no longer part of the repository, but the files remain in its git history.

## Verified: paper numbers that match the saved files

- Comparison table of the initial and corrected probes (all five rows).
- Bangladesh counts: 175 answered, 108 correct, 16/66/1/92 confusion, 116 and 125 correct for the single heads, ROC-AUC 0.680 and 0.768.
- Threshold study: 2,380 images, 54 false alarms removed and 93 extra misses at 0.7.
- Fusion weights 0.402 and 0.598 follow from the stated Brier scores.
- Few-shot MedGemma 127/140 matches the fresh run in `docs/medgemma_fresh_results.md`.
- No image or patient overlap between the hybrid 64 + 64 images and the training or validation data of either head.

## New findings added to the paper

1. **The original internal test is confounded.** All 700 Pneumonia images are paediatric Guangzhou images. 542 of 700 Normal images are adult (502 COVID-19 Radiography Normal, 32 Shenzhen, 8 Montgomery). The drop from 0.985 to 0.916 is therefore expected and is not a real loss.
2. **The file format mattered.** The initial probe scores 0.941, not 0.985, on reformatted files. Its Pneumonia misses rise from 15 to 80.
3. **The Indiana gain is significant.** 21 against 2 discordant images, exact McNemar p < 0.001, gain 95% interval 0.15 to 0.32. Indiana was used for model selection, so it is not fully independent.
4. **The 64-image hybrid differences are noise.** All six intervals overlap. The heads disagreed on 7 validation images (p = 0.45) and 11 test images (p = 0.065).
5. **The fusion added nothing beyond deferral.** With the same 25 deferrals, MedGemma alone makes 65 errors and the complete system 67.
6. **Calibration did not transfer to Bangladesh.** All MedGemma margins lie within -0.036 to 0.055. The saved calibration slope is about 93. Mean confidence is 0.83 while accuracy is 0.58 to 0.60, with ECE about 0.24.
7. **The MedGemma advantage on Bangladesh is not significant.** 19 against 10 discordant images, p = 0.14.
8. **Precision depends on prevalence.** Precision is 58% at 50% prevalence and would be about 12% at 10% prevalence.
9. **Two runs of the same few-shot prompt differ.** The first test run scored 123/140 and the fresh run 127/140.
10. **The WHO TB figures were corrected.** The 2023 report gives 10.6 million cases and 1.3 million deaths in 2022. The earlier 1.13 million deaths figure could not be confirmed.

## Not verified: open points stated in the paper as untested

- The cause of the NIH held-out gap: 0.677 on the held-out set against 0.833 on the NIH part of the new test.
- Run-to-run variation, because every model was trained with a single seed.
- Which image regions drive the predictions. No saliency or occlusion study is in the paper.

## Proposed experiments, not run

- Compare the decision rules against single-head deferral at equal coverage on a larger validation set.
- Recalibrate per site, or on several hospitals, and test on a source not used in any decision.
- Repeat training with several seeds.
- Run occlusion or saliency maps on Bangladesh false alarms.

Any experiment that adds training data is out of scope, because training data is frozen.
