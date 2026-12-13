# Chest X-ray Agentic AI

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

```
Your X-ray
   |
   +-- Is this even a chest X-ray?  No  -> refused
   +-- MedSigLIP head says a label
   +-- MedGemma head says a label
   |
   +-- Do they agree?
          Yes -> you get the answer straight away
          No  -> MedGemma writes a description of the image, scores are combined.
                 Confident enough? you get the answer.
                 Not confident? it asks for a human instead of guessing.
```

One command line prediction, without the web page:

```sh
python -m backend.predict photo.png
```

---

## I want to check everything

Everything below is in this repository. Nothing is hidden on a laptop.

### Start here

| Page | What it gives you |
|---|---|
| [RESULTS.md](RESULTS.md) | Every main number, with the file each one came from |
| [experiments/README.md](experiments/README.md) | Index of every experiment folder, current and old |
| [experiments/old/README.md](experiments/old/README.md) | The old and superseded experiments, and why each was replaced |
| [docs/USAGE.md](docs/USAGE.md) | Every command: training, external evaluation, dataset auditing |

### The models, by name

**Nothing was fine-tuned.** Both backbones stay frozen. The only thing ever trained is a single
`nn.Linear(1152, n)` layer, which is why each checkpoint is 21 to 30 KB.

| Name | File | Classes | Trained on |
|---|---|---|---|
| MedSigLIP backbone | `google/medsiglip-448` | — | **Never trained. Frozen.** |
| MedGemma backbone | `google/medgemma-1.5-4b-it` | — | **Never trained. Frozen.** |
| Hybrid MedSigLIP head | `results/multisource_corrected/multisource_probe.pth` | Normal, Pneumonia | 1,400 images, Guangzhou + NIH |
| Hybrid MedGemma head | `results/medgemma_multisource_15_35_60/linear_probe.pt` | Normal, Pneumonia | 30 images |
| Hybrid controller | `results/hybrid_evaluation/controller_validation_policy.json` | — | Tuned on 64 held-out images |
| Four-class probe | `models/probe_medsiglip-448.pth` | Covid-19, Normal, Pneumonia, Tuberculosis | 10,777 train, 1,994 val, 2,791 test |
| Two-class probe | `models/probe_medsiglip-448_2class.pth` | Normal, Pneumonia | 5,385 train, 994 val, 1,393 test |
| Upload-check averages | `models/xray_averages_medsiglip-448.pt` | — | Reference vectors, not a classifier |
| Softmax and sigmoid variants | `models/probe_medsiglip-448_{softmax,sigmoid}.pth` and the `2class` pair | both | Same data, for the softmax against sigmoid comparison |

### Training and testing results

| Where | What is in it |
|---|---|
| [experiments/current/hybrid_pipeline/](experiments/current/hybrid_pipeline/) | The hybrid split three ways: full pipeline, the cases where MedGemma ran extra analysis, and the cases answered directly. Has its own README. |
| [experiments/current/threshold_validation/](experiments/current/threshold_validation/) | The 0.5 against 0.7 deciding line, measured on all 8 test sets. 0.7 won only on the set it was chosen from, so it was rejected. |
| `results/multisource_corrected/` | The live head. Per-image predictions, 7 test sets, patient overlap audit, cross-source transfer |
| `results/medgemma_multisource_15_35_60/` | The live MedGemma head, its splits and its metrics |
| `results/hybrid_tested/` and `results/hybrid_rule_update/` | 200 Bangladesh X-rays through the whole pipeline, then re-decided with the fixed rule |
| `results/unseen_external_evaluation/` | 100 CheXpert images the models had never seen |
| `results/capstone_answers/` | The five capstone questions, answered as CSVs |
| `metrics_results/evaluations/frozen_nih_threshold/` | The frozen NIH cut-off protocol, step 1 to step 6 |
| `outputs/new_distribution_audit/` | The duplicate screening and full image inventory: the proof that train and test do not overlap |
| [reports/](reports/) | Summary CSVs written for other people to read |

### Old experiments, kept on purpose

In [experiments/old/](experiments/old/). Ten folders, each with its own CSVs and its own notes
file, so you can open one and understand that one result:
the superseded multisource rebuild that had data leakage, the first MedSigLIP runs, the archived
four-class Covid-19 MedGemma work, the two IU Indiana zero-shot studies, three failure
investigations, a two-image walkthrough of how the models decide, and the whole prompt
engineering and model fusion line of work.

### The headline finding

The four-class classifier reaches 95.63% on its own test data and **6.50%** on 200 external NIH
images, where it answers Covid-19 for 179 of them with an average confidence of 0.91 when wrong.

The internal classes came from different sources, so the model learned the hospital and the
equipment alongside the disease. File size and image dimensions alone, with no model at all,
reached 98.0% on Normal against Pneumonia. Details and the honest limits are in
[RESULTS.md](RESULTS.md).

---

## Scope

A research prototype for studying image classification. Not a medical device. Not a basis for
any decision about a real patient. The [project overview](PROJECT_SHOWCASE.md) states the
limitations in full.
