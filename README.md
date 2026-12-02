# Chest X-Ray Classification with MedSigLIP

Classifies chest X-rays as Covid-19, Normal, Pneumonia or Tuberculosis from frozen MedSigLIP
features, and declines to answer on images that fall outside what it was trained for.

## Features

- Four-class and binary linear probes over frozen MedSigLIP embeddings, 1,152 dimensions per image.
- Upload checks that reject non-X-ray images, catch out-of-scope cases, and route low-confidence
  predictions to review instead of returning a label.
- Patient-disjoint external evaluation on NIH data, with the decision threshold fixed on a
  development split before validation and test are scored.
- Streamlit interface for single-image prediction and for reading saved evaluation artifacts
  without loading model weights.

## Install

Build from source. Python 3.12 and roughly 8 GB of disk for model weights and feature caches.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

MedSigLIP weights load from the local Hugging Face cache. To download them, accept the model's
terms on Hugging Face, then authenticate:

```sh
hf auth login
```

## Usage

```sh
python -m backend.predict photo.png              # upload checks, then result or review status
streamlit run frontend/app.py --server.port 8502 # interface and saved evaluation tables
```

See the [command reference](docs/USAGE.md) for training, external evaluation, dataset auditing and
the Python API.

## Results

The four-class probe reaches 95.63% on held-out internal test images. On 200 external NIH images it
reaches 6.50%, answering Covid-19 for 179 of them. The binary probe falls from 98.35% to 67.00% on
the same images.

That gap is the main finding, not a footnote: the internal classes came from different sources, so
the probe learned acquisition and population differences alongside disease. Full numbers, the
external protocol and the honest limits are in [RESULTS.md](RESULTS.md).

## Scope

A research prototype for studying image classification. Not for clinical use, and not a basis for
any decision about a patient. The [project overview](PROJECT_SHOWCASE.md) states the limitations in
full.
