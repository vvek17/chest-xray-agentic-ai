# Chest X-Ray Classification Research

The pipeline uses MedSigLIP as a frozen encoder. Each image becomes a 1,152-dimensional embedding. The trained two-class and four-class probes each map that embedding to class scores. Zero-shot evaluation instead compares the embedding with fixed class descriptions.

## Upload workflow

1. Convert the image to grayscale and trim plain borders.
2. Check the embedding's similarity to training-set chest X-rays.
3. Use the four-class scores to check whether the image falls inside the supported Normal or Pneumonia scope.
4. Return a binary probe result if it passes the confidence threshold. Otherwise, return a review status.

The Streamlit interface shows the original image, preprocessed image, scores for accepted results, and the upload check details. Its evaluation tab reads the published artifacts without loading model weights.

## Evaluation

The internal evaluation reports validation and held-out test results for two-class and four-class softmax and sigmoid probes. The NIH frozen zero-shot evaluation uses separate patient-disjoint development, validation, and test manifests. The development set determines the threshold. Validation and test use the frozen cutoff.

The source dataset has class-correlated differences in acquisition and patient population. Internal split independence is limited by incomplete patient identifiers, and public image overlap with pretraining is unverified. Historical NIH results show that internal performance does not transfer reliably to the external set. The [saved metrics guide](research/01_old_experiment/medsiglip_probes/README.md) gives the results and their scope.

This project is a research prototype for the study of image classification and should not guide patient care.
