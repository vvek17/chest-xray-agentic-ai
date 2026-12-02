# Multisource rebuild: does mixing hospitals fix the pneumonia classifier?

Run 30 November 2026. Read [findings.md](findings.md) first.

## What this experiment asked

Our classifier scored 98.35% on our own test set but detected almost no
pneumonia on X-rays from a hospital it had never seen. An audit showed each
class in the training data carried its own file signature, and all pneumonia
images came from a single hospital. This experiment tested whether training on
a dataset where every source contributes both classes fixes that.

## Headline result

On 80 held-out Indiana University X-rays:

| Probe | Pneumonia found | Healthy kept | Balanced accuracy |
|---|---:|---:|---:|
| existing 2-class probe | 12 / 40 | 40 / 40 | 0.650 |
| retrained, Guangzhou only | 33 / 40 | 37 / 40 | 0.875 |
| retrained, Guangzhou + NIH | 31 / 40 | 35 / 40 | 0.825 |

Detection nearly tripled. The two retrained probes are equal within noise, so
the gain came from breaking the link between source and class, not from adding
a second hospital. Internal accuracy fell from 0.985 to 0.918, which is the
expected cost of removing the shortcut.

## Files

| File | What it holds |
|---|---|
| `findings.md` | the full write-up in plain English |
| `results.csv` | every probe x test set x arm, with all metrics |
| `individual_predictions.csv` | one row per picture per probe |
| `gate_results.json` | the shortcut checks before and after preprocessing |
| `dataset_manifest.csv` | all 2,700 pictures, hashes before and after |
| `cohort_selection.csv` | which pictures were chosen and why |
| `training_history.csv` | all 10 rounds for both probes |
| `*_probe.pth` | the two trained linear probes (21 KB each) |
| `config.json`, `environment.json` | settings and library versions |
| `scripts/`, `reproduce.py` | every step, runnable end to end |

## Images are not included

The 2,700 processed X-rays are not in this repository. They are derived from:

- **Guangzhou / Kermany paediatric chest X-rays** — CC BY 4.0
- **NIH ChestX-ray14** — obtained from the Hugging Face mirror
  `alkzar90/NIH-Chest-X-ray-dataset`, revision
  `36778e3b0e4f4b4fad31d1728d6190f3eda5b543`
- **Indiana University Chest X-ray Collection** (evaluation only) — CC BY-NC-ND 4.0,
  distributed by the U.S. National Library of Medicine via Open-i

`reproduce.py` rebuilds the dataset from these sources. Around 42 GB passes
through during the NIH download; roughly 5 GB of disk is needed at any moment,
because each archive is deleted after the needed images are extracted.

## What was and was not trained

MedSigLIP (`google/medsiglip-448`) and MedGemma stayed frozen throughout. Only
a single `nn.Linear(1152, 2)` layer was trained, 21 KB per probe. No existing
checkpoint, prompt, threshold or application file was modified.

Research prototype. Not clinically validated.
