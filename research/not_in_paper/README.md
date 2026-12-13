# Not in the paper

These studies are kept as a record, but the final paper does not report them.

| Folder | What it is |
|---|---|
| [normal_recognition/](normal_recognition/) | Tested whether the two heads could recognise Normal Bangladesh images better using only their own scores. A higher MedGemma cutoff raised balanced accuracy on a separate holdout from 69% to 73%, but Pneumonia detection fell from 48/50 to 45/50, so the idea was not adopted. |
| [capstone_answers/](capstone_answers/) | The CSV tables made for the capstone presentation, built by `scripts/build_answers.py` from the saved results |

The DenseNet121 baseline code that came before MedSigLIP is in [old_experiments/](../../old_experiments/). It stays there because its files import each other by that folder name.
