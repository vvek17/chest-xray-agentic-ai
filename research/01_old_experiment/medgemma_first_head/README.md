# MedGemma Normal vs Pneumonia

The frozen MedGemma vision encoder supplied image features. Only the linear classifier was trained. Validation loss selected the saved checkpoint.

| Split | Normal | Pneumonia |
|---|---:|---:|
| Training | 20 | 20 |
| Validation | 40 | 40 |
| Testing | 70 | 70 |

- [Full metrics and timing](evaluation_metrics.json)
- [Class metrics and averages in CSV](metrics_summary.csv)
- [Predictions, actual labels, and class scores](predictions.csv)
- [Dataset splits](dataset_splits.csv) and [epoch history](epoch_history.csv)
- [Accuracy](accuracy.png), [loss](loss.png), [confusion matrix](confusion_matrix.png), and [ROC curves](roc_curve.png)
- [Classification report](classification_report.txt) and [trained linear layer](linear_probe.pt)
