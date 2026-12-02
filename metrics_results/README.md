# Saved MedSigLIP results

## Internal data

The standalone probe comparison keeps the original validation and test metrics, per-class results, confusion matrices, and learning curves.

- [Probe metrics CSV](evaluations/softmax_vs_sigmoid_metrics.csv) and [full report](evaluations/softmax_vs_sigmoid_full.json)
- [Four-class learning curves](evaluations/curves_4class_softmax_vs_sigmoid.png) and [confusion matrices](evaluations/confusion_4class_softmax_vs_sigmoid.png)
- [Two-class learning curves](evaluations/curves_2class_softmax_vs_sigmoid.png) and [confusion matrices](evaluations/confusion_2class_softmax_vs_sigmoid.png)
- [Dataset and metrics](medsiglip_dataset_and_metrics.csv), [full probe metrics](medsiglip_probe_full_metrics.csv), and [results summary](medsiglip_results.csv)

Historical four-class test results on 2,791 images were 95.63% overall for the softmax probe, 84.9% for k-NN, and 48.6% for zero-shot text matching. The softmax probe had reported class accuracies of 93.6% for Covid-19, 92.1% for Normal, 98.1% for Pneumonia, and 98.7% for Tuberculosis. The two-class softmax probe achieved 98.35% on 1,393 test images.

## External NIH data

- [Standalone probe metrics](evaluations/nih_external_metrics.csv) and [per-image probe predictions](evaluations/nih_external_predictions.csv)
- Frozen zero-shot scoring with a development cutoff. [Development AUC](evaluations/frozen_nih_threshold/step2_dev_auc.json), [validation report](evaluations/frozen_nih_threshold/step4_validation.json), and [final report](evaluations/frozen_nih_threshold/step6_final_test.json)
- [Additional standalone score extracts](evaluations/medsiglip_saved_scores/), including a 40-image NIH text-matching subset, internal reference scores, binary probe scores, and upload check traces

The frozen NIH final result was 57% accuracy, 92% sensitivity, 22% specificity, and 0.7554 AUC on 200 images. In one separately documented outside-image spot check, the probe scored a pneumonia X-ray as Normal at 47%. In a second spot check, it scored an older child's standing pneumonia X-ray as Tuberculosis at 81%. These individual observations illustrate the external-data limitation.

The cleanup retained the recorded MedSigLIP values and refreshed the checksums for the filtered files. [Artifact index](artifact_index.csv)
