# Improving recognition of Normal Bangladesh X-rays

This experiment tested the two approved frozen binary classifiers on their own scores. The current app and its safety gates continue to use their existing rules.

## Result on the separate holdout

| Rule | Normal correct | Pneumonia caught | Normal called Pneumonia | Pneumonia missed | Balanced accuracy |
|---|---:|---:|---:|---:|---:|
| MedSigLIP original | 17 / 50 | 47 / 50 | 33 | 3 | 64.0% |
| MedGemma original | 21 / 50 | 48 / 50 | 29 | 2 | 69.0% |
| Validation-selected rule | 28 / 50 | 45 / 50 | 22 | 5 | 73.0% |

Compared with the original MedGemma rule, the validation-selected rule gained 7 correct Normal calls and lost 0. It gained 0 Pneumonia calls and lost 3. It **missed** the relative goal of losing at most two Pneumonia calls compared with that baseline and **missed** the absolute target of catching at least 46 out of 50.

## What we changed in the experiment

The validation set was 50 Normal and 50 Pneumonia images. The independent holdout had a different 50 of each. All 200 were from different publisher groups, with the previously evaluated Bangladesh 200 groups excluded. Validation came from the publisher's Validation split. The holdout was reserved from the publisher's Training split. Neither model was trained on this Bangladesh archive. We checked against 19,996 prior local image hashes and their decoded image fingerprints. [Dataset source](https://data.mendeley.com/datasets/9mkbjw63rs/1)

For each option, we set the cutoff on validation to catch at least 46 Pneumonia cases. This floor was within two cases of the more sensitive original model, with a minimum of 43 out of 50. We then chose the option that got the most Normal images right and locked it before scoring the holdout.

| Frozen score used | Image preparation | Normal correct | Pneumonia caught | ROC-AUC |
|---|---|---:|---:|---:|
| MedSigLIP | existing | 20 / 50 | 46 / 50 | 0.778 |
| MedGemma | existing | 30 / 50 | 46 / 50 | 0.871 |
| Equal-weight pair | existing | 28 / 50 | 46 / 50 | 0.856 |
| MedSigLIP | publisher crop | 22 / 50 | 46 / 50 | 0.761 |
| MedGemma | publisher crop | 28 / 50 | 46 / 50 | 0.847 |
| Equal-weight pair | publisher crop | 28 / 50 | 46 / 50 | 0.824 |

The selected rule uses **MedGemma** with **existing** preparation. The cutoff is 0.0077469 on the difference between the Pneumonia and Normal outputs, which is 50.194% on this head's raw score scale. These are research decision scores. The border comparison removed only the black side strips before the usual square preparation.

## What we saw in the earlier Normal mistakes

Among the 100 Normal images tested earlier, MedSigLIP called 77 Pneumonia and MedGemma called 71 Pneumonia. We measured image brightness, contrast, and edge strength in that set.

| Model | Average brightness, correct Normal | Average brightness, wrong Normal | Average edge strength, correct Normal | Average edge strength, wrong Normal |
|---|---:|---:|---:|---:|
| MedSigLIP | 0.286 | 0.288 | 0.0098 | 0.0073 |
| MedGemma | 0.297 | 0.284 | 0.0100 | 0.0070 |

Incorrect calls had weaker image edges on average in this sample. This comparison measures an association, and the experiment did not vary sharpness. The controlled side-margin test and the cutoff experiment provided the evidence for choosing the rule.

## Scope of the result

Both evaluation groups came from the same Bangladesh archive. This test measures binary recognition on new image groups from that source. The old class-scope gate is a separate decision. It can still send a case to human review even when a binary model's label improves.

- [Validation rule and full metrics](results.json)
- [Holdout predictions](holdout_predictions.csv)
- [Selected image manifest](selected_images.csv)
- [Data overlap checks](data_audit.json)
