# Pneumonia Detection on Chest X-rays with Frozen Medical Vision-Language Models

This project classifies a chest X-ray as **Normal** or **Pneumonia** and, when it is not sure, refers the image to a human instead of guessing. It uses two frozen medical models from Google, MedSigLIP and MedGemma, each with one small trained layer on top, and a controller that combines their answers. The full study, including the problems we found along the way, is written up in [paper/main.pdf](paper/main.pdf).

This is a student research project. It is not a medical device and must not be used to make decisions about real patients.

## Features

- Upload a chest X-ray in a web app and get Normal, Pneumonia, or "needs human review"
- Two independent models: if they agree, the answer is returned straight away
- When they disagree, the case is checked against calibrated scores and a short written analysis from MedGemma before anything is returned
- Rejects images that are not chest X-rays, broken files and very low-contrast images
- Command-line prediction for a single image
- Saved evaluation results, viewable in the app without loading any model
- Every experiment from the paper, with its scripts, outputs and a README, in [research/](research/)

## Project structure

```
chest-xray-pneumonia/
├── frontend/             Streamlit web app (app.py is the entry point)
├── backend/              Image cleaning, model loading, upload checks and the hybrid decision
├── app_prompts/          Prompt code the app uses to question a model about one X-ray
├── prompt_experiments/   Scripts that test many prompts on many X-rays and compare them
├── training/             Training, data preparation and evaluation scripts
├── research/             One folder per paper section: scripts, saved results and a README
├── models/               Initial probe checkpoints used by the upload check
├── data/                 Prepared images (most are not in the repository, see below)
├── paper/                Paper source, PDF, figures and the figure script
├── tests/                Automatic tests (pytest)
├── docs/                 Command reference and experiment notes
├── notebooks/            Data exploration notebook
├── old_experiments/      Early DenseNet fine-tuning code, kept for reference
├── requirements.txt
└── RESULTS.md            Every headline number with the file it comes from
```

## How it works

1. **Clean the image.** The X-ray is converted to greyscale, padded to a square and resized to 512 x 512.
2. **Check the input.** Files that are not chest X-rays, or that have invalid values or almost no contrast, go straight to human review.
3. **Score with two models.** MedSigLIP and MedGemma each turn the image into features, and a small linear layer on each gives a Normal or Pneumonia score.
4. **Calibrate and combine.** Both scores are calibrated and then combined with fixed weights (0.402 for MedSigLIP, 0.598 for MedGemma) that were learned on held-out validation images.
5. **Decide.**
   - If both models give the same class, that class is the answer.
   - If they disagree, MedGemma writes a short description of the image. The answer is returned only if the combined score is above 0.70 and the description does not point to the other class. Otherwise the case is sent to a human.

## Installation

You need Python 3.12, about 8 GB of free disk space for the model weights, and a free Hugging Face account. A machine with an Apple Silicon GPU (MPS) is used if one is available; otherwise everything runs on the CPU.

```sh
git clone https://github.com/vvek17/chest-xray-agentic-ai.git
cd chest-xray-agentic-ai
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Both backbones are gated on Hugging Face. Accept the terms on the [medsiglip-448](https://huggingface.co/google/medsiglip-448) and [medgemma-1.5-4b-it](https://huggingface.co/google/medgemma-1.5-4b-it) pages, then log in once:

```sh
hf auth login
```

The weights are downloaded automatically the first time they are needed.

## How to run it

**Web app**

```sh
streamlit run frontend/app.py --server.port 8502
```

Open http://localhost:8502 and upload an X-ray on the **Analyze X-ray** tab. The other tabs let you try each model on its own, browse the saved evaluation results and read about the method.

**One image from the command line**

```sh
python -m backend.predict path/to/xray.png
```

For a pneumonia X-ray from the original test set, the output looks like this:

```
Status : accepted
Message: Model output: Pneumonia (100.0% confidence). Research prototype: this is not a medical diagnosis.
```

For an image the model is not confident about, such as `data/external/NIH/Normal/00000041_003.png` from a hospital it never saw:

```
Status : needs_review
Message: This X-ray could not be classified reliably as Normal or Pneumonia. It needs review by a qualified professional.
```

Add `--2class` or `--4class` to see the raw scores of a single probe without the safety checks.

**Tests**

```sh
python -m pytest -p no:cacheprovider
```

The expected result is 133 passed and 1 xfailed. The expected failure, `test_supported_xrays[Pneumonia]`, records a real model error: one viral pneumonia image is labelled Normal with high confidence. The image is kept in the test set on purpose.

[docs/USAGE.md](docs/USAGE.md) lists the commands for training, data preparation and the external evaluations.

## Configuration

- **Settings** are in [backend/config.py](backend/config.py): supported labels, the upload-check limits (`XRAY_SIMILARITY_LIMIT`, `OUT_OF_SCOPE_LIMIT`, `CONFIDENCE_LIMIT`), folder paths and training settings. The hybrid cutoff of 0.70 is `DISAGREEMENT_CUTOFF` in [backend/conditional_review.py](backend/conditional_review.py).
- **Model checkpoints** used by the app are already in the repository:
  - `research/03_medsiglip_model/multisource_probe.pth` (MedSigLIP head)
  - `research/04_medgemma_model/linear_probe.pt` (MedGemma head)
  - `research/05_hybrid_model/controller_validation_policy.json` (calibration and weights)
  - `models/` (initial probes and reference vectors for the upload check)
- **Training data** is only needed to retrain or re-evaluate. Place the original dataset in `../Chest_X-ray/` with `Training`, `Validation` and `Testing` folders, then run `python -m training.data_check` to build `data/processed/`.
- **Environment variables.** None are required. Hugging Face stores its login token itself after `hf auth login`. To run without network access once the weights are cached, set `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`.
- **App theme** is in [.streamlit/config.toml](.streamlit/config.toml). Reviews saved from the app go to `app_data/`, which is created on first use and is not committed.

## Results

The repository follows the paper. Each section has one folder in [research/](research/), and [research/README.md](research/README.md) is the best place to start.

| Paper section | Folder | What it shows |
|---|---|---|
| IV. Initial Evaluation | [01_old_experiment](research/01_old_experiment/) | The first probes reached 95.63% internally but 6.5% on outside NIH images |
| V. Finding the Cause | [02_finding_the_cause](research/02_finding_the_cause/) | File size and format alone reached 98.0%: a source shortcut |
| VI-A, VI-B, VII-A | [03_medsiglip_model](research/03_medsiglip_model/) | Source-balanced data raised Indiana accuracy from 0.650 to 0.888 |
| VI-B, VI-C | [04_medgemma_model](research/04_medgemma_model/) | The MedGemma head: 107 of 120 correct |
| VI-E, VII-B | [05_hybrid_model](research/05_hybrid_model/) | Fusion and deferral on 64 + 64 images |
| VII-C | [06_chexpert_check](research/06_chexpert_check/) | CheXpert: sensitivity 90%, specificity 60% |
| VII-D | [07_threshold_test](research/07_threshold_test/) | A 0.7 threshold overfit CheXpert, so the threshold stays at 0.5 |
| VIII-A, VIII-B | [08_final_test_bangladesh](research/08_final_test_bangladesh/) | Final test: 92 of 100 pneumonia cases found, but 66 of 100 healthy images called pneumonia |
| VIII-D | [09_written_analysis](research/09_written_analysis/) | MedGemma's written analysis said Normal for all 29 images |
| VI-D, VIII-C | [10_post_hoc_review](research/10_post_hoc_review/) | Confidence intervals, paired tests and a calibration check |

In short: the first model looked excellent but had learned which hospital each image came from. Rebuilding the data to remove that shortcut lowered internal accuracy and improved results on unseen hospitals. On the final outside test, the system rarely missed pneumonia but flagged most healthy images as pneumonia. [RESULTS.md](RESULTS.md) lists every main number with its source file.

## Technologies

- Python 3.12, PyTorch, Hugging Face Transformers
- [MedSigLIP-448](https://huggingface.co/google/medsiglip-448) and [MedGemma 1.5 4B](https://huggingface.co/google/medgemma-1.5-4b-it), both frozen
- scikit-learn, NumPy, SciPy and pandas for training and evaluation
- Streamlit for the web app
- Matplotlib for figures, LaTeX for the paper
- pytest for testing
