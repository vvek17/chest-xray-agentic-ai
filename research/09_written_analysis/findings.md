# Does MedGemma's written analysis read the X-ray?

Run 7 December 2026. **Answer: no.** The change tested here was reverted.

## Background

When the two heads disagree, the hybrid asks MedGemma to write an analysis of
the X-ray. On the 29 Bangladesh disagreements, the code could read a label from
0 of the 29 saved reports. Two causes were found:

1. `max_new_tokens=192` cut 27 of the 29 reports off mid-sentence.
2. The prompt said "do not force a diagnosis", while the parser only accepts a
   report that states one.

## What was tried

Both causes were fixed for one test run: the token limit was raised to 512 and
the prompt asked for a final line, `Impression: Pneumonia` or
`Impression: Normal`. The 29 disagreement images were run again. No model was
trained.

## Result

| Measure | Before | After |
|---|---:|---:|
| Reports the parser could read | 0 of 29 | 28 of 29 |
| Final line "Impression: Normal" | - | **29 of 29** |
| Pneumonia images called Normal | - | **9 of 9** |

The model answered Normal for every image. The 20 "correct" answers among the
28 parsed are simply the 20 Normal images in the set.

The same opening sentence, "The lung fields appear clear. There is no evidence
of consolidation...", appeared in 16 of the 29 replies. It was given to 13
Normal and 3 Pneumonia images. One Pneumonia reply described "increased
opacity... consistent with pneumonia" and then concluded "Impression: Normal".

## Decision

Reverted. The analysis step can only block an answer, never choose one, so a
reply that always says Normal would have blocked every Pneumonia answer in a
disagreement. The original code, which reads nothing, is safer.

The honest conclusion is that this step does not add information and should
be removed rather than repaired.

## Files

| File | What it holds |
|---|---|
| `regenerated_29_analyses.csv` / `.json` | all 29 replies with labels |
| `regenerate_disagreement_analyses.py` | the script that produced them |

Research prototype. Not checked for clinical use.
