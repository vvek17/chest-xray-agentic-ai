# Speaker notes — How the hybrid chest X-ray app decides

Companion to `Hybrid_Workflow_Walkthrough.pptx` (21 slides).
Every screenshot is a real capture of the running app. Every number comes from a saved project file.

## Slide 1 — How the hybrid chest X-ray app decides

This deck answers one question: what actually happens between dropping an X-ray into the app and seeing an answer.

There are three possible endings, and I will show all three on real images from the Bangladesh test set.

Say the disclaimer out loud once: this is a research prototype. It is not a diagnosis and it has not been validated with clinicians.

## Slide 2 — Part 1 — What you see on screen

_No notes._

## Slide 3 — Step 1. Open the app

Point at the tab bar first. Analyze X-ray is the hybrid tab and it is the default.

The important thing on this screen is what is NOT happening. Streamlit has loaded, but no model weights have been read. MedSigLIP, MedGemma and the language model are all loaded lazily, on the first Analyze press, and then cached.

The upload box only accepts PNG and JPEG, and only a single frame. That check runs before anything else.

## Slide 4 — Step 2. Drop in an X-ray, then press Analyze

This is a real upload. The file chip, the preview and the Analyze button are exactly what you see on the machine.

Walk down the four numbered steps. The order matters: validity, preparation, scoring, calibration. If step one fails the user gets an error and no model is ever called.

Mention the privacy point at the bottom: the SQLite record stores the result and a hash of the image, never the image itself.

## Slide 5 — The whole workflow on one page

This is the slide to come back to if anyone gets lost.

Read it left to right along the top: image in, two models score it, do they say the same class? If yes, that is the answer and we are done. No extra analysis, no human.

If no, drop into the orange band. All three checks run, every time, whatever the scores were. That is deliberate: we do not want a confident-looking disagreement to skip the checks.

Then the last diamond. Above 70 percent and no contradiction from the written report, the system answers. Otherwise a human decides.

The line at the bottom is the one people get wrong. High confidence does not skip anything, and low confidence does not force a review. Only whether the two labels match decides the route.

## Slide 6 — Part 2 — Route A: both models agree

_No notes._

## Slide 7 — Both models said Pneumonia, so that is the answer

Walk them through the panel from the top. Final classification: Pneumonia. Outcome: Answered. The caption under it states the rule in plain words.

Then the scores table, and this is the teaching moment. Look at MedGemma's raw score for Pneumonia: 0.5024. That is almost exactly a coin toss. And it still does not matter, because rule one never consults the score. Two models naming the same class is the whole condition.

Somebody will ask whether that is safe. Honest answer: on Bangladesh, agreement was right 106 times out of 171, about 62 percent. Agreement is not proof. We come back to that at the end.

## Slide 8 — Rule 1, in the actual code

Nine lines. That is the entire agreement rule.

The early return is the part worth emphasising. Once those three lines run, nothing further in the function executes, so there is no way for a later check to overturn an agreement.

The table maps each thing on the screen back to the variable that produced it, in case anyone asks where a number came from.

## Slide 9 — Part 3 — Route B: they disagree, so three checks run

_No notes._

## Slide 10 — The three checks, and what each one is for

Three checks, three different kinds of evidence. That is the point of the design: they are not three versions of the same number.

Check one is history. It asks what this model's track record is when it says this particular class.

Check two is arithmetic. It merges the two calibrated scores using weights that were fitted on validation data, not chosen by hand. MedGemma gets the larger weight because it had the lower Brier score on validation.

Check three is independent evidence. This is the one people care about. MedGemma gets the image and a fixed instruction, and it is deliberately not told what either classifier said. If we fed it the scores it would just agree with them.

## Slide 11 — The panel opens by itself when the labels differ

Everything in the Model Disagreement Analysis box appeared on its own. The user did not press anything else.

Start at the caption, because it names the route in plain words. That sentence lives in the code, not in the slide.

Then the scores table, and the third card is the one to dwell on. MedGemma's raw Pneumonia score is 0.5041. That is a coin toss. Calibrated against the validation set it becomes 0.8890. Without calibration you cannot meaningfully add two models' scores together, because they are not on the same scale.

The next slide follows the same panel further down to checks one and three.

## Slide 12 — Checks 1 and 3, further down the same panel

This is the same panel, further down. Nothing new was run.

On the left, check one. Read one row out loud: when MedSigLIP says Normal it was right 27 times out of 31 calls. That is a track record, not a score for this image, and that is exactly why it is useful alongside the score.

Check two is folded behind the grey bar by default. Open it in a live demo if someone asks to see the weights.

On the right, check three. MedGemma lists cardiomegaly, a possible right lower lobe opacity, no obvious effusion. Then it says the subtle opacity could be consistent with pneumonia, and immediately that the lack of other findings makes pneumonia less likely. Read that aloud. It is a hedge, so the parser reads no class from it, and the combined score is left to decide.

## Slide 13 — The 70% rule gives the final answer

This is the arithmetic behind the single number that decides the case.

0.4022 times 0.4476, plus 0.5978 times 0.8890, gives 0.7115. Above the line, so the app answers.

If someone asks why MedGemma carries more weight, the answer is on the right: it had the lower Brier score on validation, 0.0702 against 0.1044. The weight is earned, not assigned.

Be careful with the word probability here. These are calibrated model scores. Calibration was fitted on one validation cohort and there is no evidence it transfers to another hospital.

## Slide 14 — Rules 2 and 3, in the actual code

The structure here is worth describing out loud, because it is unusual and it is deliberate.

There is no big if-else tree. Each condition that fails appends a sentence to a list. At the end, an empty list means answer, a non-empty list means human review. The same sentences are what the user reads on screen, so the explanation can never drift out of step with the decision.

The orange card is the subtle rule. Hedged text does not block an answer. Only text that explicitly names the opposite class does. On Bangladesh that distinction mattered: none of the 29 reports named a class clearly, so the score decided all of them.

## Slide 15 — Part 4 — Route C: still not sure, a human decides

_No notes._

## Slide 16 — 0.6969. Three thousandths short

This is the most useful slide for a question-and-answer session, because it shows the rule failing in a way that is easy to argue about.

The score was 0.6969. The cutoff is 0.70. The image really is pneumonia. Three thousandths of a point sent a true positive to a human.

Do not defend this as the right threshold. The defensible position is the one in the lower card: 70 percent was given as a requirement, it was not fitted to data, and the policy that was fitted to validation data landed on 0.60. At 0.60, thirteen of the twenty-nine disagreements would have been resolved instead of four.

And note what the system did here: it refused to answer rather than answer wrongly. A human sees the case.

## Slide 17 — The human review form, and what gets stored

The form itself is three fields: a class, optional reasoning, and submit.

The design decision worth explaining is the separation. The AI record is saved before the human ever sees the form, in its own table, and it is never updated. The human's answer lands in a second table that points back at it. So you can always reconstruct what the system said on its own, independently of what a person later decided.

The CHECK constraint at the bottom of the SQL is the part I would highlight to an examiner. It makes it impossible, at the database level, to record a reviewer's opinion as verified ground truth. We never collected verified labels, so the schema refuses to pretend we did.

And the image is not stored. Only a hash, so you can tell whether the same file was seen twice.

## Slide 18 — Part 5 — What this workflow does on real data

_No notes._

## Slide 19 — The three routes on 200 external X-rays

Start with the three route cards. 171, 4, 25. That is where the two hundred images went.

Then the left table. 87.5 percent coverage, 61.7 percent accuracy on what it answered.

Be precise about the claim at the bottom: the workflow decides when to answer, and on this cohort it answered 175 and escalated 25. That is a coverage result, not an accuracy result.

Now the red box, and do not soften it. On the same 175 images each model on its own also scores 108. The hybrid matched them exactly. The extra analysis changed four answers and gained nothing. If someone claims model collaboration improved performance here, the data does not support it.

The red row in the table is the real finding: sixteen of eighty-two healthy chests kept. Four in five healthy people would be told they have pneumonia. No amount of routing fixes that; it needs better Normal recognition.

Finish on the bar at the bottom. Coverage improved. Accuracy did not. Those are different claims and only one of them is true.

## Slide 20 — What this does not prove

Read these out rather than skipping them. A capstone audience trusts a presenter who names the limits before being asked.

The two I would spend the most time on are the cutoff and the specificity. The 70 percent line was handed to the system as a requirement, and the number that validation data actually supported was 0.60. And a system that keeps only a fifth of healthy chests should arguably not be answering on this distribution at all.

The last point protects the rest of the project: nothing was retrained, no checkpoint moved, and the earlier experiment files are intact.

## Slide 21 — One rule, three endings

Close on the three endings. If the audience remembers one thing, it should be that the route is chosen by whether the two labels match, and nothing else.

If you are asked what to do next: fix Normal recognition. Sensitivity is already 98.9 percent. Every remaining error is in one class.
