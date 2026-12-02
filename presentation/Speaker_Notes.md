# Speaker notes

**An Autonomous Agentic AI System for Chest X-ray Reading Using Frozen Medical Vision-Language Models**

Master's capstone presentation. 29 slides (24 content + 5 section dividers).
Estimated speaking time: 35-45 minutes at about 1.5 minutes per slide, plus questions.

Every figure in this deck was verified against saved result files in the project. Two items are marked **Not verified**, because the project holds no evidence for them: the Streamlit interface screenshots, and a saved run of the conditional-review workflow.

---

## Slide 1 — MASTER'S CAPSTONE PROJECT

Introduce the project in one sentence: we are building an agent that reads chest X-rays using two frozen Google medical models, and decides when to answer and when to ask a human.

Set expectations honestly up front: this presentation includes our failures and the investigations that followed them. The headline finding is that high internal accuracy did not survive contact with other hospitals, and that combining two models did not fix it.

Every number in this deck was verified against saved result files in the project. Where something could not be verified it is marked.

---

## Slide 2 — What we found

This is the whole deck in five lines. Say them plainly and do not soften point five.

Points one and two are the success story: we diagnosed a real defect and fixed a large part of it. Points three, four and five are the open problems, and they are the reason this is still a research prototype.

If the professor only remembers one thing, it should be point one - because it explains why the original 95.63% was never what it appeared to be.

---

## Slide 3 — Why chest X-ray classification is hard

Spend most of the time on the fourth box - the hidden source problem. That is the defect we actually found in our own data, and everything in Parts 3 and 4 follows from it.

The fifth box matters for scope: we deliberately narrowed the final work to Normal versus Pneumonia because COVID versus other viral pneumonia is not reliably separable on a plain film. If a model appears to do it well, that is a warning sign, not a success.

The orange box is the argument for the agent: the value is not only accuracy, it is knowing when to stop.

---

## Slide 4 — Why MedSigLIP, MedGemma and an agent

Explain the colour code here, because it runs through the whole deck: blue is MedSigLIP, green is MedGemma, purple is the agent controller, orange is human review, red is an incorrect prediction.

The key sentence is in the grey box. A two-class classifier has no way to express 'this is unfamiliar'. Its score must go somewhere, so an unfamiliar healthy chest gets pushed toward pneumonia. We measured that, and it is the single most useful explanatory result in the project.

Stress that nothing was fine-tuned. The entire project trains only a 1,152-to-2 linear layer.

---

## Slide 5 — Part 2 — The original MedSigLIP experiments

Transition: this is where the project began, before any of the generalisation work.

---

## Slide 6 — Original MedSigLIP architecture

Walk the top row left to right - this is the architecture in seven boxes.

The two coloured boxes are the only parts that matter for the story. Blue is frozen: MedSigLIP never learns anything in this project. Orange is the only thing that trains: a single linear layer of 1,152 inputs to k outputs, about 21 kilobytes.

Mention the abandoned DenseNet and ResNet work briefly - it shows the frozen-backbone choice was tested, not assumed.

---

## Slide 7 — Original results: excellent, and misleading

Give the left side about twenty seconds. The internal numbers are genuinely good and nobody disputes them.

Then move to the red panel and slow down. The same model, same weights, no changes - 6.5% on NIH. It answered COVID-19 for 179 of 200 images, and when it was wrong it was on average 91% confident.

That combination - high accuracy at home, near-zero accuracy away, high confidence while wrong - is the signature of shortcut learning. Part 3 is how we proved it.

---

## Slide 8 — Part 3 — Dataset bias investigation

Transition: we did not guess at the cause. This section is the diagnosis.

---

## Slide 9 — Proof: a model with no pixels reaches 98%

This is the most important slide in Part 3 and probably the strongest single result in the project.

The argument is simple: if a model that never sees a pixel can score 98.00% on our data, then our data can be separated without looking at lungs. That does not by itself prove the neural model used that route - say so - but combined with the Indiana prediction pattern on the right it is very hard to explain any other way.

The model does not read file extensions. But JPEG compression leaves visible texture, and a 1.49 ratio image is squashed differently when everything is resized to 448 square. Both are in the pixels.

---

## Slide 10 — Proven, ruled out, and still possible

The three columns are the honesty of this project: what we proved, what we eliminated, and what we still cannot separate.

The middle column contains an experiment that failed and is worth describing. We tried converting external images to look like training images - resize, re-encode, match brightness. It moved under one point of a forty-one point gap. You can edit a file; you cannot edit a patient's anatomy.

The bottom table is self-criticism and you should present it as a strength. An independent review found that our first corrected dataset had test images in its training data. We fixed it, kept both runs, and documented the fault.

---

## Slide 11 — Part 4 — The corrected MedSigLIP model

Transition: this is the fix, and the evidence for whether it worked.

---

## Slide 12 — Corrected training workflow

Walk the top row first - that is data selection and the exclusion gates. Then the second row - that is what happens to each image.

The important design decision is in the third box of row two: MedSigLIP is frozen. We extract an embedding once and never touch the backbone. Standardisation statistics come from training data only, which matters because computing them on the test set would leak information.

Spend a moment on the grey gate band. Gates A and B are diagnostics we expected to fail; Gate C is a hard stop and it did stop us once, on three duplicate images hidden in the source dataset.

---

## Slide 13 — Corrected model: internal and external results

Read the Indiana rows first - that is the headline. 0.650 to 0.900 balanced accuracy, and 12 of 40 pneumonia cases found becoming 33 of 40.

Then be honest about the first row: internal accuracy fell from 0.985 to about 0.92. Frame it correctly - the old number was partly earned by file properties, so a lower honest number that transfers is worth more.

The grey box at the bottom is where a careful professor will push. Our control probe, trained on one hospital, did as well as the two-hospital probe. So the mechanism is not diversity of hospitals - it is that source stopped predicting class. Do not claim the two are statistically equivalent; say the study cannot separate them.

---

## Slide 14 — CheXpert: a hospital never seen before

Read the four stat cards left to right, then stop on specificity. Two false alarms for every five healthy patients would be unacceptable in a clinic.

The orange panel is the insight. Accuracy and AUC disagree, and that disagreement is informative: the model's ranking is good, its decision point is wrong for this hospital. A threshold of 0.7 would cut false alarms from 20 to 9 while still finding 41 of 50 pneumonia cases.

Be emphatic about the red line at the bottom. We did not move the threshold, because choosing it from this table would be fitting to the test set. It must be chosen on separate validation data from another hospital.

---

## Slide 15 — Why 20 healthy images were called pneumonia

The third row of the table is the one to dwell on. The wrong images are no closer to pneumonia than the right ones, with a p-value of 0.94. That rules out the obvious explanation.

What IS different is distance from the training normals. That is a dataset-shift problem, not a disease-recognition problem.

The orange box is a hypothesis I formed and then disproved. I thought portable bedside films were the cause, based on the six worst errors. Reading all fifty showed 25 percent versus 17 percent, nowhere near significant. Present this as the method working - the cheap check killed a wrong idea before it reached a conclusion.

Do not skip the limitations list. The professor will ask about multiple comparisons, and we have already accounted for it.

---

## Slide 16 — Part 5 — MedGemma as a second opinion

Transition: one model was not enough, so we built a second with a different architecture.

---

## Slide 17 — MedGemma: architecture and results

The architecture is deliberately the same shape as MedSigLIP's: frozen backbone, 1,152 numbers, one linear layer. Only the backbone differs. That makes the comparison fair.

Note the small training set - 15 images per class. That was a deliberate low-data test.

The two coloured boxes at the bottom are the setup for the whole hybrid section. MedGemma is cautious: 98.33% specificity but only 80% sensitivity, and twelve of its thirteen errors were missed pneumonia. MedSigLIP on CheXpert was the mirror image. Two models failing in opposite directions is exactly the situation where combining them should help.

The orange box explains a technical necessity: MedGemma's raw scores span a range about 107 times narrower, so you cannot simply average the two models' outputs. They must be calibrated first.

---

## Slide 18 — Parts 6–9 — Hybrid architecture and the agentic controller

Transition: now we combine them, and test honestly whether the combination is better.

---

## Slide 19 — Hybrid architecture and the saved policy

Explain the three responsibilities with the colour code: blue MedSigLIP is the primary classifier, green MedGemma is an independent second opinion, purple is the controller that decides what to do with them.

The weights are not arbitrary. They come from the Brier score on validation - MedGemma was better calibrated, 0.0702 against 0.1044, so it received the larger weight of 59.78%.

The important methodological point is in the italics at the bottom right: every parameter was fitted on validation and frozen before any test image was scored. That is what makes the next slide's result trustworthy, even though the result is disappointing.

---

## Slide 20 — Six configurations on the same 64 images

Read the table row by row. Configuration one is the baseline: MedSigLIP alone, 56 correct out of 64.

Now the key point: no configuration beats it. Equal weighting matches it at 56. Reliability weighting, which was the better choice on validation, drops to 55. The full agentic controller gets 52 correct and abstains on 4.

The grey box on the right is worth explaining carefully, because it is a real methodological lesson. On validation, MedGemma scored 58 and the reliability-weighted hybrid 59, both better than MedSigLIP's 55. On test it completely reversed. We selected a policy on validation that did not hold up. That is exactly what a held-out test set is for, and it is why we are not claiming an improvement.

---

## Slide 21 — Model collaboration truth table (64 images)

The 2x2 grid is the clearest way to see why the hybrid did not help.

Top left: 47 images where both models are right - a second opinion adds nothing. Bottom right: 6 where both are wrong - a second opinion cannot help either. That is 53 of 64 images, 83 percent, where the collaboration is irrelevant.

The entire opportunity is the other 11 images. And there MedSigLIP is right 9 times to MedGemma's 2. So any rule that lets MedGemma override MedSigLIP loses on balance - the net is minus seven images.

The red bar at the bottom is the sentence to remember: agreement feels like confirmation but carries little information, because the two models share blind spots.

---

## Slide 22 — Enhanced agentic workflow with conditional review

Follow the diagram top to bottom. One image, two models, then the agreement question splits the path.

On the left, agreement is not enough on its own - the safety checks and the reliability threshold still have to pass. That is deliberate, because Part 8 showed the models agreed and were both wrong on six images.

On the right, the three steps. Step two is worth emphasising because it uses a capability we have not used elsewhere: MedGemma's generative side, which writes a description of the X-ray. That is a different code path from its trained classifier head, and it runs only on disagreements, because it is slow.

The box on the far right is an important design principle. The agent does not resolve disagreements by itself, and the human's answer is stored as unverified feedback - it never feeds back into training.

Be honest that the conditional_review results folder is empty: this workflow is implemented but has no saved experimental run of its own.

---

## Slide 23 — Streamlit implementation

This slide describes the implementation from the source code, because that is what can be verified.

Be straightforward about the red box. The brief asked for screenshots of eight interface states. There are no saved screenshots anywhere in the project, and inventing them would be fabrication. If you want them in the deck, we run the Streamlit app, upload a few test X-rays, capture the four prediction combinations, and add them - that is maybe twenty minutes of work.

The SQLite detail is worth stating: human decisions go into their own table, separate from the AI runs, and are never used to retrain anything.

---

## Slide 24 — Part 11 — Bangladesh external evaluation

Start with the overall table on the left, then move straight to the class split on the right, because the overall table hides the real story.

Look at the Normal rows: only 16 of 100 healthy images were correctly identified by both models, and 64 of 100 were wrong for both. Now the Pneumonia rows: 90 of 100 correct for both. The models are excellent at pneumonia and close to useless at normal.

That gives MedSigLIP 93% sensitivity and 23% specificity, MedGemma 96% and 29%. This is the same failure direction we measured on CheXpert, where specificity was 60% - here it is far worse.

So the Normal recognition problem from Part 4 is not a CheXpert quirk. It is the consistent failure of this system across two independent hospitals.

---

## Slide 25 — Part 12 — What the generative analysis added

The four cards give the outcome: 8 helpful, 3 harmful, 18 no use, 0 failures. So on a 29-image sample the generative analysis was useful about a quarter of the time.

The red box on the left is a finding I did not expect and it is worth stating. Across all 29 analyses, the written text leaned Normal 11 times and was inconclusive 18 times. It never once leaned Pneumonia. On a dataset where the models' main failure is calling healthy people sick, that bias happens to point in the helpful direction - but it is a bias, not reasoning.

Read the example at the bottom aloud. It is fluent, specific, clinically-worded prose describing an opacity - on an image whose reference label is Normal. That is the point: the quality of the writing tells you nothing about the correctness of the conclusion. These generated findings are not clinically verified and must never be presented as if they were.

---

## Slide 26 — Part 13 — Every one of the 200 images accounted for

This is the most important slide in the deck. Take your time on it.

Start at the top: 200 images in. The pipeline splits them into 171 agreements and 29 disagreements. On the left, of the 171 agreements, 106 were both correct and 65 both wrong - but look at the red box: all 171 were rejected by the class-scope checker before reliability was ever considered.

On the right, the 29 disagreements each triggered a generative analysis. 8 pointed the right way, 3 the wrong way, 18 said nothing useful.

Now the black bar. Zero direct answers. Two hundred human review requests. Zero percent autonomous coverage. Direct-answer accuracy is undefined because there were no direct answers to score.

The honest framing: the agent did not make a wrong diagnosis on any image, because it did not make a diagnosis on any image. That is safe, and it is also unusable. Part 14 explains why.

---

## Slide 27 — Part 14 — Why no answers: the scope checker

The table at the top left shows the three gates. Gate two is the problem, and the detail that matters is in the second column: it is driven by the old four-class probe, not by our corrected binary model.

The rejection-rate table underneath is the evidence that this is systematic, not a Bangladesh quirk. On the original data the gate stops 15 percent. On every external dataset we have tried it stops between 92 and 100 percent. The gate was tuned on one distribution and does not transfer.

The grey box rules out the easy explanation: five different preprocessing variants all produced 171 of 171 flagged.

The orange box is a diagnostic, and you must label it as such every time you mention it. With the scope rule switched off, the agent would have answered 94 images - 66 right, 28 wrong - for 47 percent coverage at 70 percent accuracy.

Finish on the red bar. Switching the gate off is not a fix. It would convert silence into 28 confident wrong diagnoses. The real work is making the gate run on the corrected binary model instead of the old four-class one.

---

## Slide 28 — Part 15 — What we learned

Read the seven lines. Do not soften the fourth or the seventh.

The fourth is the one a professor is most likely to probe: we set out to show that two models collaborating beat one, and the data does not support that. Saying so clearly is better science than finding a framing that makes it look positive.

The sixth line needs care. Zero wrong diagnoses sounds like a success, and it is a safety success - but only because the system refused to answer anything. Both halves of that sentence belong together.

Close on the footer: this is a research prototype, not a clinically validated system.

---

## Slide 29 — Future work, in priority order

Present these as a ranked list, not a wish list.

Item one is the bottleneck and should be done first. It is also the cheapest: the corrected binary probe already exists and is already trained. The work is rewiring which checkpoint drives the gate, then re-running the Bangladesh 200 to see what coverage we actually get.

Item two is the research question that matters. Every remaining error is in the Normal class on external data. Sensitivity is already 90 to 96 percent. Adding more pneumonia data would help nothing.

Item five is honest housekeeping - the conditional review workflow is written but has no saved run, and there are no interface screenshots.

Then stop and take questions.

---
