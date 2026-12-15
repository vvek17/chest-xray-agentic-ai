# 01. Old experiment (paper Section IV, superseded)

**Question.** How well do frozen MedSigLIP features with a linear probe, and few-shot MedGemma prompts, classify chest X-rays?

**Status.** Superseded. These results are kept for comparison. Section V of the paper shows that they were driven largely by a source shortcut.

## Method

- **Data.** The original four-class pool of 15,600 images: COVID-19, Normal, Pneumonia and TB, with the dataset's own split. Each class came largely from its own source collection.
- **MedSigLIP probes.** `google/medsiglip-448` produced 1,152-dimensional embeddings. Linear probes with softmax or sigmoid outputs were trained for ten epochs, and the best validation epoch was kept.
- **MedGemma prompts.** `google/medgemma-1.5-4b-it` classified Normal against Pneumonia from a few-shot prompt, with no training.
- **External check.** The four-class probe was tested on 200 NIH images, 100 Normal and 100 Pneumonia.

## Results

| Test | Result |
|---|---|
| Four-class softmax probe, internal test (2,791 images) | 95.63% |
| Binary softmax probe, internal test (1,393 images) | 98.35% |
| Few-shot MedGemma prompt, 140 images | 127/140 in a fresh run, 123/140 in an earlier run |
| Four-class probe, 200 external NIH images | 13/200 (6.5%), with 179 labelled COVID-19 |

## What is in this folder

| Folder | Contents |
|---|---|
| [medsiglip_probes/](medsiglip_probes/) | Probe metrics, confusion matrices, learning curves and the NIH external predictions. The app's evaluation page reads `medsiglip_probes/evaluations/`. |
| [medsiglip_first_runs/](medsiglip_first_runs/) | An earlier copy of the same metrics, plus the nine original probe checkpoints. |
| [medgemma_first_head/](medgemma_first_head/) | The first MedGemma linear head on the original pool. The app's prompt page still loads its `linear_probe.pt`. |
| [medgemma_prompts/](medgemma_prompts/) | Prompt engineering, zero-shot and criteria ensembles, score fusion attempts and raw prompt logs |
| [medgemma_covid19_archived/](medgemma_covid19_archived/) | Early four-class MedGemma runs that included COVID-19 |
| [indiana_medsiglip/](indiana_medsiglip/), [indiana_medgemma/](indiana_medgemma/), [indiana_pipeline_test/](indiana_pipeline_test/), [indiana_independent_test/](indiana_independent_test/) | The first tests on Indiana images. Only 1 of 40 pneumonia images was found by MedSigLIP text matching, and 3 of 40 by MedGemma. |
| [prompt_split/](prompt_split/) | The reserved image list used by the prompt experiments |

## Code used

The training code is shared, so it lives outside this folder:

- [training/train_probe.py](../../training/train_probe.py) trains the four-class probes, k-NN, logistic regression and zero-shot matching.
- [training/train_2class_probe.py](../../training/train_2class_probe.py) and [training/train_combined_probe.py](../../training/train_combined_probe.py) train the binary and combined probes.
- [training/train_medgemma.py](../../training/train_medgemma.py) trains the first MedGemma head.
- [prompt_experiments/](../../prompt_experiments/) holds the prompt, few-shot and ensemble scripts.
- [training/score_frozen_nih.py](../../training/score_frozen_nih.py) and the related frozen-threshold scripts produced `medsiglip_probes/evaluations/frozen_nih_threshold/`.
- The checkpoints in [models/](../../models/) are these initial probes. The app's legacy upload check still uses them.

## How to rerun

Run from the project folder. The original dataset must be in `../Chest_X-ray/`.

```sh
python -m training.data_check
python -m training.train_probe
python -m training.train_2class_probe
```

Rerunning overwrites saved checkpoints, so the saved files are the record.
