# Command reference

All commands run from the project root with the virtual environment active.

## Data setup

Place the original dataset in `../Chest_X-ray/`, with `Training`, `Validation` and `Testing`
folders containing one subfolder per class. Then run:

```sh
python -m training.data_check
```

This checks for unreadable and duplicate files and prepares `data/processed/`. The original images
and the dataset ZIP are left untouched. On the original pool it found no broken images and removed
38 duplicates, leaving 10,777 training, 1,994 validation and 2,791 test images
([report](../research/01_old_experiment/medsiglip_probes/evaluations/logs/data_report.txt)).

## Inference

| Command | Purpose |
|---|---|
| `python -m backend.predict photo.png` | Run all upload checks and return the result or a review status |
| `python -m backend.predict photo.png --4class` | Raw four-class probe scores |
| `python -m backend.predict photo.png --2class` | Raw Normal and Pneumonia probe scores |
| `streamlit run frontend/app.py --server.port 8502` | Upload interface and saved evaluation tables |

From Python:

```python
from backend.predict import load_classifier, predict

classifier = load_classifier("models/probe_medsiglip-448.pth")
result = predict(classifier, image)
```

Default checkpoints are `models/probe_medsiglip-448.pth` and
`models/probe_medsiglip-448_2class.pth`. Upload checks also read
`models/xray_averages_medsiglip-448.pt`.

To verify offline against cached weights:

```sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m pytest -p no:cacheprovider
```

## Training

```sh
python -m training.train_probe          # four-class
python -m training.train_2class_probe   # Normal and Pneumonia
```

`train_probe` evaluates k-NN, logistic regression, a linear probe and zero-shot text matching over
frozen MedSigLIP features. The linear probe selects its checkpoint on Validation and reports final
performance on Testing. Both trainers accept `--activation softmax` to reproduce the softmax path
and save to a suffixed checkpoint; the default is sigmoid. Feature caches live in
`outputs/features/`.

## External evaluation

Run these in order. The development split sets the threshold; validation and test reuse that frozen
cutoff, and both reuse completed results when they are already present.

```sh
python -m training.score_frozen_nih
python -m training.dev_frozen_auc
python -m training.validate_frozen_thresholds
python -m training.evaluate_frozen_final
```

## Dataset auditing

```sh
python -m training.audit_original_pool
python -m training.create_new_distribution
python -m training.assert_new_distribution
python -m training.assert_nih_splits
```

`assert_nih_splits` verifies the NIH manifests, class labels, image files and split independence.
See the [distribution notes](../data/new_distribution/README.md).

## Probe-hint prompt experiment

`prompt_experiments/evaluate_hybrid.py` compares MedSigLIP, MedGemma zero-shot, MedGemma few-shot and
three prompts that show MedGemma the four-class probe's hint, on 20, 40 and 70 images per class from
the original Testing folder. It runs in stages, and `test` refuses to start until `freeze` has locked
the choice made on validation:

```sh
python -m prompt_experiments.evaluate_hybrid --stage prepare
python -m prompt_experiments.evaluate_hybrid --stage dev
python -m prompt_experiments.evaluate_hybrid --stage val
python -m prompt_experiments.evaluate_hybrid --stage freeze
python -m prompt_experiments.evaluate_hybrid --stage test
python -m prompt_experiments.evaluate_hybrid --stage report
```

Results go to `outputs/hybrid_original_testing_20_40_70/`. The saved run in
`research/01_old_experiment/medgemma_prompts/` stopped before any results were recorded.

## Research scripts

Run every script under `research/` from the project root. Saved manifests store image paths
relative to the project root, so a script started from another folder will not find its images.
External datasets are expected next to the project folder, for example `../Chest_X-ray_Multisource_v2/`.

## Tests

```sh
python -m pytest -p no:cacheprovider
```
