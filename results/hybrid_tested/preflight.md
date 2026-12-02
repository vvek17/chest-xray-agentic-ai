# VinDr-CXR hybrid evaluation status

**Waiting for authorized VinDr-CXR files.** The project, common local data folders, and available model cache did not contain the official VinDr-CXR images or test label file. Authorized access could not be verified. The requested 200-image evaluation has not started, and no images or human reviews were counted as evaluation results.

The official VinDr-CXR test set has enough images labeled `No finding` and `Pneumonia` to meet the requested quotas before local overlap checks. The test labels are provided in `annotations/image_labels_test.csv`. PhysioNet requires a credentialed account, the listed training, and a signed data use agreement. [Dataset and access requirements](https://physionet.org/content/vindr-cxr/1.0.0/) · [Dataset paper, Table 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC9300612/#Tab2)

The two installed classifier checkpoints match the hashes recorded in the prior hybrid evaluation. The saved controller policy loads with its existing thresholds. An overlap check against the original, corrected multisource, NIH, IU Indiana, and CheXpert cohorts requires the authorized VinDr images. Patient-level overlap can only be checked where compatible group identifiers exist.

For the evaluation, the selected official images will be copied locally to `Hybrid_Tested_Dataset_VinDr/`. The report will count the two initial predictions, the extra MedGemma output on disagreements, and the agent's direct answers and reasons for review. Generated text without a clear direction will count as uncertain. Only actual reviewer submissions linked to this run will count as completed human reviews.
