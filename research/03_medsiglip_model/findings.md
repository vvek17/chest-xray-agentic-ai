# Corrected experiment: does training on more than one hospital help?

Run 30 November 2026. Normal vs Pneumonia only. MedSigLIP and MedGemma were
never trained. Only small linear layers were trained.

This replaces `research/02_finding_the_cause/first_rebuild_with_leak/`. That earlier run had a fault,
described below. Its files are kept so the two can be compared.

## What was wrong with the first run

The first run picked Guangzhou pictures from the Training, Validation **and
Testing** folders. So pictures from the original test set ended up in the new
training data:

| Probe | Pictures taken from the original test set |
|---|---:|
| multisource | 114 |
| Guangzhou-only control | 239 |

That made the "original internal test" score meaningless, because the probes
had already seen part of that test. Everything else in the first run stands:
Indiana was never used for training, so the Indiana result was never affected.

**The fix.** Every Guangzhou patient that appears anywhere in the original
Testing folder is now banned from the new experiment entirely - 152 Normal
patients and 460 Pneumonia patients. After the ban, 1,242 Normal and 2,363
Pneumonia pictures were still available, which was enough to keep the full
1,400-picture training target. Nothing had to be made smaller.

Three more faults were found and fixed while re-running:

- Three pictures in the original Kermany dataset are stored twice under
  different names, byte for byte identical. They are now skipped.
- The shortcut checks were being run on the control probe's extra pictures as
  well. They now use only the 1,400 main training pictures.
- Confidence ranges now come from resampling **patients**, not single pictures.
  One patient can contribute three pictures, so resampling pictures makes the
  ranges look narrower than they are.

## Short answer

1. **Retraining helped a lot on an unseen hospital.** On Indiana, pneumonia
   detection went from **12 of 40** to **33 of 40**, and healthy pictures were
   still handled well.
2. **Using two hospitals did not beat using one.** The best result on Indiana
   came from a probe trained on Guangzhou alone with only 700 pictures.
3. **What mattered was breaking the link between hospital and illness**, not
   how many hospitals were used.

## The four cross-hospital experiments

Two probes, each trained on 350 Normal + 350 Pneumonia from one hospital only,
with the same recipe and seed.

| Trained on | Tested on | Same hospital | Balanced accuracy | Pneumonia recall | Specificity |
|---|---|---|---:|---:|---:|
| Guangzhou | Guangzhou | yes | **0.9533** | 0.9733 | 0.9333 |
| Guangzhou | NIH | no | 0.8533 | 0.8667 | 0.8400 |
| NIH | NIH | yes | 0.8467 | 0.8133 | 0.8800 |
| NIH | Guangzhou | no | **0.8600** | 0.8000 | 0.9200 |
| Guangzhou | Indiana (80) | no | **0.9000** | 0.8250 | 0.9750 |
| NIH | Indiana (80) | no | 0.8250 | 0.6500 | 1.0000 |

Two things stand out.

**The drop is one-sided.** Going from Guangzhou to NIH costs 10 points
(0.953 to 0.853). Going from NIH to Guangzhou costs nothing - it actually rises
slightly (0.847 to 0.860). A probe trained on NIH does about as well on a
hospital it has never seen as on its own.

**Guangzhou looks easier than it should be.** Within Guangzhou the score is
0.953, the highest anywhere in this study. Within NIH it is 0.847. Either NIH
labels are noisier, which they are, or the Guangzhou pictures still carry
something helpful that is not the disease. Both are probably true.

## The main result: Indiana

Neither probe ever saw Indiana.

**All 80 pictures**

| Probe | Trained on | Pneumonia found | Healthy kept | Balanced accuracy | ROC-AUC |
|---|---|---:|---:|---:|---:|
| old 2-class probe | the old mixed data | 12 / 40 | 40 / 40 | 0.650 | 0.898 |
| control | 1,400 Guangzhou | 31 / 40 | 39 / 40 | 0.875 | 0.923 |
| multisource | 700 Guangzhou + 700 NIH | 33 / 40 | 38 / 40 | 0.888 | 0.930 |
| **guangzhou_350** | **700 Guangzhou** | **33 / 40** | **39 / 40** | **0.900** | 0.934 |
| nih_350 | 700 NIH | 26 / 40 | 40 / 40 | 0.825 | 0.906 |
| prompt only | nothing trained | 30 / 40 | 39 / 40 | 0.863 | 0.940 |

**The same 40 used in the earlier test**

| Probe | Pneumonia found | Balanced accuracy |
|---|---:|---:|
| old 2-class probe | 4 / 20 | 0.600 |
| control | 16 / 20 | 0.900 |
| multisource | 17 / 20 | 0.900 |
| guangzhou_350 | 17 / 20 | 0.925 |

Detection roughly tripled. Specificity barely moved, so this is not a probe
that simply says "pneumonia" more often.

## Did mixing hospitals help? No evidence that it did

The best Indiana score came from **guangzhou_350**, a single-hospital probe
trained on 700 pictures - fewer pictures and fewer hospitals than the
multisource probe.

| Probe | Hospitals | Training pictures | Indiana 80 |
|---|---|---:|---:|
| guangzhou_350 | 1 | 700 | **0.900** |
| multisource | 2 | 1,400 | 0.888 |
| control | 1 | 1,400 | 0.875 |

These differences are one or two pictures out of 80. **This study cannot tell
these three apart.** That is not the same as saying they perform equally - 80
pictures is simply too few to separate them, and a larger test might well show
a real difference. What the study does show is that there is no evidence that
adding a second hospital helped.

## So why did retraining work?

The old probe's two classes came from different places:

| Probe | Normal from | Pneumonia from |
|---|---|---|
| old probe | Qatar, Shenzhen, Kermany, Montgomery | Guangzhou only |
| every new probe | one or two hospitals | the same hospitals |

In the old setup the hospital revealed the answer. In every new probe it did
not. That is the change all the new probes share, and it is the only one that
tracks the improvement.

Preprocessing is ruled out. Running the **old** probe on tidied pictures scored
0.6375 on Indiana, slightly worse than its 0.650 on normal pictures. The
tidying on its own does nothing.

## What the picture numbers know

| Question | Balanced accuracy |
|---|---:|
| Which hospital is this picture from? | **0.9967** |
| Is it pneumonia, within Guangzhou only? | 0.9467 |
| Is it pneumonia, within NIH only? | 0.7600 |

MedSigLIP can almost perfectly identify the hospital. That is allowed. What
matters is that hospital no longer lines up with illness, which Gate C checks.

## The shortcut checks

| Check | Balanced accuracy | 95% range (patients resampled) |
|---|---:|---|
| original project dataset (measured earlier) | 0.980 | - |
| Gate A - our cohort, original files | 0.710 | 0.658 - 0.763 |
| Gate B - our cohort, after tidying | 0.570 | 0.512 - 0.627 |
| hospital alone tells you the illness | 0.500 | no help |

Gate C passed: every hospital gives the same number of Normal and Pneumonia in
every split, and no duplicate pictures remain.

The shortcut is down from 0.980 to 0.570, but 0.570 is still above the 0.500
coin flip and the range does not include it. File size still carries a clue.

## Scores on every test set

| Test set | old probe | control | multisource | guangzhou_350 | nih_350 | prompt only |
|---|---:|---:|---:|---:|---:|---:|
| original internal test (1,400) | **0.985** | 0.928 | 0.916 | 0.908 | 0.851 | 0.900 |
| new held-out test (300) | 0.850 | 0.907 | 0.897 | 0.903 | 0.853 | 0.820 |
| Indiana 80 | 0.650 | 0.875 | 0.888 | **0.900** | 0.825 | 0.863 |
| Indiana 40 | 0.600 | 0.900 | 0.900 | **0.925** | 0.850 | 0.850 |
| NIH held-out (600) | 0.625 | 0.672 | 0.677 | 0.670 | 0.678 | **0.692** |

Internal accuracy fell from 0.985 to about 0.92, which is the price of removing
the shortcut. On NIH everything sits near 0.67, and the untrained prompt method
is the best of them. NIH is a hard test with labels found by software rather
than confirmed by a doctor.

Note on the first row: the old probe was built using the original Training and
Validation pictures and tested on the original Testing pictures, so 0.985 is a
fair score for it. The new probes now have no contact with that test set.

## Probe plus prompt, mixed 50/50

| On Indiana 80 | Balanced accuracy | Errors the mix fixed | Right answers the mix broke |
|---|---:|---:|---:|
| old probe + prompt | 0.738 | 7 | 0 |
| control + prompt | 0.888 | 2 | 1 |
| multisource + prompt | 0.875 | 1 | 2 |
| guangzhou_350 + prompt | 0.888 | 0 | 1 |

With the old probe the prompt was rescuing 7 mistakes and breaking none,
because the probe was so weak. With the new probes the mix no longer helps:
fixes and breaks roughly cancel. The old problem, where the probe dragged the
prompt down from 0.863 to 0.738, is gone.

## The 0 out of 20 against 4 out of 20 puzzle

Both numbers are right. They measure different systems. Tested on the same 40
pictures:

| What was measured | Pneumonia found |
|---|---:|
| four-class probe, winner out of all four classes | 0 / 20 |
| four-class probe, comparing only Normal against Pneumonia | 7 / 20 |
| two-class probe, old preparation | 4 / 20 |
| two-class probe, tidied preparation | 3 / 20 |
| prompt alone | 8 / 20 |
| final answer after the safety rules | 0 / 20, with 37 of 40 refused |

The main cause is the **four-class winner rule**, not the checkpoint. On these
adult X-rays the four-class probe put its highest score on Tuberculosis or
Covid-19, so Pneumonia could never win. The same probe, asked only to compare
Normal against Pneumonia, finds 7 of 20. The safety rules then withheld 37 of
40 answers, which fixes the end-to-end figure at 0.

For a binary experiment the right baseline is the two-class probe: 4 of 20 on
Indiana 40, 12 of 40 on Indiana 80.

## Limitations

- Indiana has 80 pictures, and it was looked at in earlier experiments. It is
  not a completely untouched final test.
- A shortcut remains. File facts still guess the illness 57% of the time.
- NIH labels were found by software reading reports. Some are wrong, and
  "No Finding" does not mean a healthy person.
- Guangzhou patient identity is not confirmed. Filenames give a study grouping
  only.
- The three best probes cannot be separated by this study. Do not read that as
  proof they are the same.
- Better scores do not prove the model looks at the lungs. We have not shown it
  recognises any particular sign of pneumonia.
- Research prototype. Not checked for clinical use.

## What to do next

1. Test on a third hospital. Indiana is too small to settle which probe is best.
2. Find out why Guangzhou scores so much higher within itself (0.947) than NIH
   does within itself (0.760). That gap may be another shortcut.
3. Check where the probe looks, by hiding parts of the lung, before claiming it
   has learned any sign of disease.
