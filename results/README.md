# Live experiment results

These folders are **loaded by the running app**. Do not rename them.

Four of them are referenced directly in code:

| Folder | Read by |
|---|---|
| `multisource_corrected/` | `backend/conditional_review.py` line 33, loads `multisource_probe.pth` |
| `medgemma_multisource_15_35_60/` | `backend/conditional_review.py` line 34, loads `linear_probe.pt` |
| `hybrid_evaluation/` | `backend/conditional_review.py` lines 27 and 31. Line 27 is a Python **import**, so this folder is also a module path. |
| `conditional_review/` | `frontend/agent_review.py` line 16, the review session database |
| `medgemma/` | `frontend/evaluation.py` line 12 and `frontend/prompt_classifiers.py` line 21 |

The others hold current results that nothing imports: `hybrid_tested/`, `hybrid_rule_update/`,
`unseen_external_evaluation/`, `capstone_answers/`.

Old experiments were moved to `experiments/old/`. See `experiments/README.md` for the full index.

## Why these did not move

`backend/conditional_review.py` line 27 says:

```python
from results.hybrid_evaluation.controller import LABELS, calibrate, decisions
```

That makes `results/hybrid_evaluation` a Python import path, not just a data folder. A folder
Python imports cannot be renamed freely, and cannot be given a number prefix like `03_`,
because a module name may not start with a digit. Moving these would break the app for no gain.
