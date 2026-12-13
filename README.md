# Pneumonia Detection on Chest X-rays with Frozen Medical Vision-Language Models

The code, data records and results behind the final paper, [paper/main.pdf](paper/main.pdf).

Two frozen medical vision models, each with one small trained layer on top, and a controller
that decides whether to answer or ask a human. It answers one question, **Normal or
Pneumonia**, and refuses anything else.

Not for clinical use. This is a student research project.

---

## I just want to run it

Three steps. You need Python 3.12 and about 8 GB of free disk for the model weights.

**1. Install**

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

**2. Get the model weights**

The two backbones come from Hugging Face. Accept the terms for
[medsiglip-448](https://huggingface.co/google/medsiglip-448) and
[medgemma-1.5-4b-it](https://huggingface.co/google/medgemma-1.5-4b-it) on their pages, then:

```sh
hf auth login
```

**3. Run**

```sh
streamlit run frontend/app.py --server.port 8502
```

Open the page. The first tab is the hybrid model. Upload a chest X-ray and it answers, or tells
you it needs a human.

That is everything. You do not need anything else on this page.

### What the hybrid does with your image

This is Figure 4 of the paper.

```
Your X-ray
   |
   +-- Greyscale, pad to a square, resize to 512 x 512
   +-- Very low contrast or invalid values?  -> human review
   |
   +-- MedSigLIP head gives a score    MedGemma head gives a score
   +-- Both scores are calibrated and weighted (0.402 and 0.598)
   |
   +-- Do the heads agree?
          Yes -> you get the answer straight away
          No  -> MedGemma writes a short analysis of the image.
                 Combined score above 0.70, and the text does not name the other class?
                    Yes -> you get the answer
                    No  -> it asks for a human instead of guessing
```

One command line prediction, without the web page:

```sh
python -m backend.predict photo.png
```

---

## I want to check everything

The repository follows the paper. Each section of the paper has one folder in [research/](research/), and each folder has its own scripts, saved outputs and README.

| Paper section | Folder | What it shows |
|---|---|---|
| IV. Initial Evaluation | [research/01_old_experiment](research/01_old_experiment/) | The first probes reached 95.63% inside and 6.5% on outside NIH images |
| V. Finding the Cause | [research/02_finding_the_cause](research/02_finding_the_cause/) | File size and format alone reached 98.0%: a source shortcut |
| VI-A, VI-B, VII-A | [research/03_medsiglip_model](research/03_medsiglip_model/) | Source-balanced data: Indiana rose from 0.650 to 0.888 |
| VI-B, VI-C | [research/04_medgemma_model](research/04_medgemma_model/) | The MedGemma head: 107 of 120 correct |
| VI-E, VII-B | [research/05_hybrid_model](research/05_hybrid_model/) | Fusion and deferral on 64 + 64 images |
| VII-C | [research/06_chexpert_check](research/06_chexpert_check/) | CheXpert: sensitivity 90%, specificity 60% |
| VII-D | [research/07_threshold_test](research/07_threshold_test/) | A 0.7 threshold overfit CheXpert, so the threshold stays at 0.5 |
| VIII-A, VIII-B | [research/08_final_test_bangladesh](research/08_final_test_bangladesh/) | The final test: 92 of 100 pneumonia found, 25 deferred, 66 of 100 healthy images called pneumonia |
| VIII-D | [research/09_written_analysis](research/09_written_analysis/) | MedGemma's written analysis said Normal for all 29 images |
| VI-D, VIII-C | [research/10_post_hoc_review](research/10_post_hoc_review/) | Intervals, paired tests and the calibration check |

Start with [research/README.md](research/README.md). [RESULTS.md](RESULTS.md) lists every main number with its source file, and [docs/USAGE.md](docs/USAGE.md) lists every command.

### Where everything else is

| Folder | What it holds |
|---|---|
| [paper/](paper/) | The paper source, PDF, figures, figure script and backups of earlier versions |
| [backend/](backend/), [frontend/](frontend/) | The deployed system and the Streamlit app |
| [training/](training/), [prompt_engineering/](prompt_engineering/) | Code shared by several experiments |
| [models/](models/) | The initial probe checkpoints from Section IV. The app's legacy upload check still uses them. |
| [tests/](tests/) | Automatic tests. Run them with `python -m pytest`. |
| `app_data/` | The app's local review database. The app creates it on first use, and it is not on GitHub. |
| [reports/](reports/), [docs/](docs/) | The results register, summary tables and guides |
| Presentation folders | The capstone and workflow slide decks |

### The models, by name

**Nothing was fine-tuned.** Both backbones stay frozen. The only thing ever trained is a single linear layer, which is why each checkpoint is 21 to 30 KB.

| Name | File | Classes | Trained on |
|---|---|---|---|
| MedSigLIP backbone | `google/medsiglip-448` | None | **Never trained. Frozen.** |
| MedGemma backbone | `google/medgemma-1.5-4b-it` | None | **Never trained. Frozen.** |
| MedSigLIP head (live) | `research/03_medsiglip_model/multisource_probe.pth` | Normal, Pneumonia | 1,400 images, Guangzhou + NIH |
| MedGemma head (live) | `research/04_medgemma_model/linear_probe.pt` | Normal, Pneumonia | 30 images |
| Hybrid controller (live) | `research/05_hybrid_model/controller_validation_policy.json` | None | Tuned on 64 held-out images |
| Initial four-class probe | `models/probe_medsiglip-448.pth` | COVID-19, Normal, Pneumonia, TB | 10,777 train, 1,994 val, 2,791 test |
| Initial two-class probe | `models/probe_medsiglip-448_2class.pth` | Normal, Pneumonia | 5,385 train, 994 val, 1,393 test |
| Upload-check averages | `models/xray_averages_medsiglip-448.pt` | None | Reference vectors, not a classifier |

### The headline finding

The first classifier reached 95.63% on its own test data and 6.5% on 200 outside NIH images. The internal classes came from different sources, so the model learned the source alongside the disease. A source-balanced rebuild lowered internal accuracy and raised unseen-hospital accuracy. On the final test, the system rarely missed pneumonia but called most healthy images pneumonia. The paper reports these failures in full.

---

## Scope

A research prototype for studying image classification. Not a medical device. Not a basis for
any decision about a real patient. The [project overview](PROJECT_SHOWCASE.md) states the
limitations in full.
