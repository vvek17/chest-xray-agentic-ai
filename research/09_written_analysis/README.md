# 09. Written analysis, a negative result (paper Section VIII-D)

**Question.** When the heads disagree, MedGemma writes a short analysis of the image. Does that text help decide the case?

**Answer.** No. On the 29 Bangladesh disagreements, the code could read a class from none of the replies. A 192-token limit cut 27 replies mid-sentence, and the prompt told the model not to state a diagnosis. With both fixed in a test run, MedGemma concluded "Normal" for all 29 images, including all 9 Pneumonia images. The change was reverted.

## What is in this folder

| File | Contents |
|---|---|
| `regenerate_disagreement_analyses.py` | Regenerates the 29 analyses with the fixed prompt and token limit. It trains nothing. |
| `regenerated_29_analyses.csv`, `.json` | The 29 new replies |
| [findings.md](findings.md) | The full write-up |

The script contains the absolute paths of the machine it ran on. Change `ROOT` and `OUT` at the top before rerunning it elsewhere.
