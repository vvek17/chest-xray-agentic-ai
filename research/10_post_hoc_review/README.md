# 10. Post hoc review (paper Sections VI-D and VIII-C)

**Question.** Do the paper's claims hold up under confidence intervals, paired tests and a calibration check?

**Method.** Both scripts read only saved predictions. No model is loaded, trained or run.

## Main findings

- The original internal test set carries the shortcut. Its Pneumonia images are all children from Guangzhou, while 542 of its 700 Normal images are adults.
- The Indiana gain of the corrected probe is significant (p < 0.001).
- The 64-image hybrid comparisons are within sampling noise.
- With the same deferral budget, MedGemma alone makes 65 errors on Bangladesh and the complete system makes 67.
- Calibration did not transfer to Bangladesh. Mean confidence was 0.83 while accuracy was about 0.60.

## What is in this folder

| File | Contents |
|---|---|
| `audit.py` | All checks. It writes `results.json`. |
| `make_calibration_figure.py` | Draws Figure 8 of the paper |
| [findings.md](findings.md) | Verified findings, open points and proposed experiments, kept separate |

## How to rerun

```sh
python research/10_post_hoc_review/audit.py
python research/10_post_hoc_review/make_calibration_figure.py
```
