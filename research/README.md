# Research, in the order of the paper

Every experiment in this project lives here. The folders follow the sections of the final paper, [paper/main.pdf](../paper/main.pdf), so the paper can be read alongside the evidence for each claim.

Each folder holds its own scripts, its saved outputs and a README that explains the question, the method, the result and how to rerun it.

| Folder | Paper section | Question | Status |
|---|---|---|---|
| [01_old_experiment](01_old_experiment/) | IV. Initial Evaluation | How well did the first MedSigLIP probes and MedGemma prompts work? | Superseded |
| [02_finding_the_cause](02_finding_the_cause/) | V. Finding the Cause | Why did 95.63% inside become 6.5% outside? | Complete |
| [03_medsiglip_model](03_medsiglip_model/) | VI-A, VI-B, VII-A | The corrected data and the MedSigLIP head | **Live in the app** |
| [04_medgemma_model](04_medgemma_model/) | VI-B, VI-C | The MedGemma head | **Live in the app** |
| [05_hybrid_model](05_hybrid_model/) | VI-E, VII-B | Fusion of the two heads, and deferral to a human | **Live in the app** |
| [06_chexpert_check](06_chexpert_check/) | VII-C | Development check on 100 CheXpert images | Complete |
| [07_threshold_test](07_threshold_test/) | VII-D | Should the decision threshold move from 0.5 to 0.7? | Rejected idea |
| [08_final_test_bangladesh](08_final_test_bangladesh/) | VIII-A, VIII-B | The final test on 200 images from an unseen hospital | Complete |
| [09_written_analysis](09_written_analysis/) | VIII-D | Does MedGemma's written analysis read the image? | Negative result |
| [10_post_hoc_review](10_post_hoc_review/) | VI-D, VIII-C | Statistics and calibration, computed from saved outputs | Complete |
| [not_in_paper](not_in_paper/) | None | Side studies that the paper does not report | Kept as a record |

## Rules that hold for every folder

- **Both backbones stay frozen.** MedSigLIP and MedGemma were never fine-tuned. Only small linear heads were trained.
- **Saved results are the record.** Nothing in this folder was retrained to build it. The scripts are kept so that each result can be traced and rerun.
- **The training data is frozen.** No result here uses new training data after 1 December 2026.

## Where the shared code lives

Some code is used by several experiments and by the app, so it stays in its own folder outside `research/`. Each README links to the files it used.

| Folder | What it holds |
|---|---|
| [backend/](../backend/) | The deployed system: image cleaning, both heads, the decision rules |
| [frontend/](../frontend/) | The Streamlit app |
| [training/](../training/) | Training, data audit and NIH split scripts shared by several experiments |
| [prompt_experiments/](../prompt_experiments/) | The MedGemma prompt experiments of the initial evaluation |
| [tests/](../tests/) | Automatic tests |

Folders whose names start with a number cannot be imported by Python. The app therefore loads `05_hybrid_model/controller.py` by its path, through [backend/research_code.py](../backend/research_code.py).

## Data that is not in this repository

The X-ray images are not committed, because they are large and some are not ours to redistribute. The scripts expect them next to the project folder, for example `../Chest_X-ray_Multisource_v2/` and `Hybrid_Tested_Dataset_Bangladesh/`. Each README names the data it needs.

## Saved paths

Saved manifests and result files store image paths relative to the project root, and datasets outside the project as `../<folder>/`. Run the scripts from the project root. The files originally held absolute paths from the machine they were made on; these were replaced without changing any other value. Because that changed the files' SHA-256 fingerprints, [fingerprint_changes.json](fingerprint_changes.json) lists the old and new fingerprint of every affected file.
