# Did mixing hospitals fix the pneumonia classifier?

Run on 30 November 2026. Normal vs Pneumonia only. MedSigLIP and MedGemma were
never trained. Only a small linear layer was trained.

## Short answer

**Two things are true, and they are different things.**

1. **The retrained probes are far better on a hospital they have never seen.**
   On the Indiana pictures, pneumonia detection went from **12 out of 40** to
   **33 out of 40**, while almost all healthy pictures were still called healthy.

2. **Mixing two hospitals was not what caused it.** The control probe, trained
   on Guangzhou pictures only, did just as well as the multisource probe. So we
   cannot claim that adding NIH pictures is what helped.

What actually helped was removing the link between *where a picture came from*
and *what the illness was*. There were two ways to do that, and both worked.

## What we built

2,700 pictures, 1,766 patients. No patient appears in two groups, and no
patient appears in two classes.

| Group | Guangzhou Normal | Guangzhou Pneumonia | NIH Normal | NIH Pneumonia |
|---|---:|---:|---:|---:|
| training | 700 | 700 | 350 | 350 |
| validation | 75 | 75 | 75 | 75 |
| testing | 75 | 75 | 75 | 75 |

Every picture was made the same: grey, centred in a black square, 512 x 512, PNG.

Three probes were compared:

| Name | Trained on |
|---|---|
| old probe | the project's existing 2-class checkpoint |
| control probe | 1,400 Guangzhou pictures only |
| multisource probe | 700 Guangzhou + 700 NIH pictures |

The control and multisource probes had the same amount of training data and the
same validation pictures. Only the mix of hospitals differed.

## The shortcut check

Before training we asked: can you guess the illness from file facts alone
(size, width, height), without looking at the picture?

| Data | Guess accuracy |
|---|---:|
| the original project dataset | 98.0% |
| our chosen 2,000 pictures, before tidying | 69.7% |
| our chosen 2,000 pictures, after tidying | 57.3% |
| knowing only the hospital | 50.0% (no help) |

50% is a coin flip. We cut the shortcut from 98% to 57%. It is smaller but not
gone: file size still carries a little information.

## The result that matters: Indiana

Indiana is a hospital neither probe ever saw.

**All 80 Indiana pictures**

| Probe | Pneumonia found | Healthy kept | Balanced accuracy |
|---|---:|---:|---:|
| old probe | 12 / 40 | 40 / 40 | 0.650 |
| **control (Guangzhou only)** | **33 / 40** | 37 / 40 | **0.875** |
| multisource (both hospitals) | 31 / 40 | 35 / 40 | 0.825 |
| prompt only, no training | 30 / 40 | 39 / 40 | 0.863 |

**The same 40 pictures used in the earlier test**

| Probe | Pneumonia found | Healthy kept | Balanced accuracy |
|---|---:|---:|---:|
| old probe | 4 / 20 | 20 / 20 | 0.600 |
| control | 17 / 20 | 19 / 20 | 0.900 |
| multisource | 16 / 20 | 17 / 20 | 0.825 |

Pneumonia detection nearly tripled. Healthy pictures were still handled well, so
this is not a probe that simply shouts "pneumonia" at everything.

The difference between control (33) and multisource (31) is two pictures out of
40. That is noise. We should say the two are equal, not that one is better.

## Why the improvement happened

We can rule one thing out. Running the **old** probe on tidied pictures gave
0.6375 on Indiana, slightly *worse* than its 0.650 on normal pictures. So the
tidying by itself did nothing. The change came from the training data.

Here is the likely reason:

| Probe | Where Normal came from | Where Pneumonia came from |
|---|---|---|
| old probe | Qatar, Shenzhen, Kermany, Montgomery | Guangzhou only |
| control probe | Guangzhou | Guangzhou |
| multisource probe | Guangzhou + NIH | Guangzhou + NIH |

In the old probe, the hospital told you the answer. In both new probes it did
not. The control did this by using one hospital for both classes; the
multisource probe did it by using two hospitals for both classes. Both break the
link, and both worked about equally.

So the lesson is **not** "collect more hospitals". It is **"never let one class
come from a different place than another class"**.

## The cost: our own test score went down

| Test set | old probe | control | multisource |
|---|---:|---:|---:|
| original internal test (1,400) | **0.985** | 0.918 | 0.909 |
| new multisource test (300) | 0.850 | 0.913 | 0.867 |
| Indiana 80 | 0.650 | **0.875** | 0.825 |
| NIH held-out (600) | 0.625 | 0.668 | **0.673** |

This is the expected trade. The old 98.5% was partly earned by shortcuts. A
probe scoring 91.8% at home and 87.5% at a new hospital is more useful than one
scoring 98.5% at home and 65.0% away.

On the NIH held-out pictures the gain is small, 0.625 to about 0.67, and it came
with a drop in specificity. NIH is a harder test with noisier labels.

## The probe and the prompt now work together

Before, the trained probe cancelled out the prompt method. That is fixed.

| Combination on Indiana 80 | Balanced accuracy |
|---|---:|
| prompt only | 0.863 |
| old probe only | 0.650 |
| old probe + prompt | 0.738 (prompt dragged down) |
| multisource probe + prompt | **0.875** (slightly better than either) |
| control probe + prompt | **0.875** |

The old probe pulled the prompt down from 0.863 to 0.738. The new probes do not.

## Answers to the review questions

1. **Images used?** 2,000 for the main experiment, plus 700 extra Guangzhou for
   the control. 2,700 in total.
2. **Patients?** 1,766 distinct patient groups.
3. **Source balance verified?** Yes. Gate C passed; hospital alone gives 50.0%.
4. **Patient independence verified?** For NIH yes, using real patient IDs. For
   Guangzhou only partly: filenames give a study grouping, not a confirmed
   patient identity.
5. **Shortcut before tidying?** 69.7%.
6. **Shortcut after tidying?** 57.3%.
7. **Did the mandatory gate pass?** Gate C passed. Gates A and B were reports,
   and both show a shortcut still exists.
8. **Old probe?** 0.985 at home, 0.650 on Indiana, 12 of 40 pneumonia found.
9. **Control probe?** 0.918 at home, 0.875 on Indiana, 33 of 40 found.
10. **Multisource probe?** 0.909 at home, 0.825 on Indiana, 31 of 40 found.
11. **Did Indiana detection improve?** Yes, strongly: 12 of 40 to 33 of 40.
12. **Did specificity fall?** Slightly: 40 of 40 to 37 of 40. Acceptable.
13. **Did balanced accuracy improve?** Yes: 0.650 to 0.875.
14. **Did multisource beat the control?** **No.** They are equal within noise.
15. **Does it work with the prompt?** Yes. It no longer cancels the prompt out.
16. **Limitations?** See below.

## Limitations

- NIH labels were found by software reading reports, not checked by a doctor.
  Some are wrong. "No Finding" does not mean the person is healthy, and NIH
  pneumonia pictures often carry other illnesses too.
- A shortcut still remains: file facts guess the illness 57.3% of the time.
- Indiana has 80 pictures. A difference of two or three pictures means nothing.
  Indiana has also been looked at in earlier experiments, so it is not a
  completely untouched final test.
- Guangzhou patient identity is not confirmed, only grouped by filename.
- Better scores do not prove the model is looking at the lungs. We did not show
  that it recognises any particular sign of pneumonia.
- This is a research prototype. It has not been checked for clinical use.

## What we would do next

1. Test the idea properly on a third hospital, since Indiana is small.
2. Find out why the control matched the multisource probe. The most likely
   explanation is that breaking the hospital-illness link is what matters, and
   one hospital used for both classes already does that.
3. Check where the probe looks, by hiding parts of the lung, to see whether it
   uses lung areas or the edges of the picture.
