# 07. Threshold test (paper Section VII-D)

**Question.** CheXpert specificity was low. Should the decision threshold move from 0.5 to 0.7?

**Answer.** No. The threshold of 0.7 raised balanced accuracy on CheXpert, where it was chosen, from 0.750 to 0.820. It lowered balanced accuracy on all seven other test sets, four of which are independent. Across 2,380 distinct images it would remove 54 false alarms but miss 93 more pneumonia cases. The threshold stays at 0.5.

## What is in this folder

| File | Contents |
|---|---|
| `scripts/threshold_sweep.py` | Reads saved scores and compares the thresholds. No model is run. |
| `threshold_sweep.csv`, `zero_five_against_zero_seven.csv` | Results per test set |
| `summary.json` | The decision and the totals |
| [findings.md](findings.md) | The full write-up |

## How to rerun

```sh
python research/07_threshold_test/scripts/threshold_sweep.py
```
