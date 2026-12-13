"""Display saved MedGemma and MedSigLIP evaluation results."""

import json

import pandas as pd
import streamlit as st

from backend import config

RESULTS_DIR = config.PROJECT_ROOT / "research/01_old_experiment/medsiglip_probes" / "evaluations"
NIH_DIR = RESULTS_DIR / "frozen_nih_threshold"
MEDGEMMA_DIR = config.PROJECT_ROOT / "research" / "01_old_experiment" / "medgemma_first_head"


def show_medgemma_evaluation():
    report = MEDGEMMA_DIR / "evaluation_metrics.json"
    if not report.is_file():
        return

    saved = json.loads(report.read_text())
    labels = " vs ".join(saved["class_order"])
    st.subheader(f"MedGemma · {labels}")
    metrics = saved["metrics"]
    overview = [
        {"Split": split, "Images": values["image_count"], "Accuracy": f'{values["accuracy"]:.1%}',
         "Loss": round(values["loss"], 4), "ROC-AUC": round(values["macro_average"]["roc_auc"], 3)}
        for split, values in metrics.items()
    ]
    st.dataframe(overview, hide_index=True)
    st.caption(f'Saved checkpoint from epoch {saved["best_epoch"]}, selected using validation loss.')

    with st.expander("Test results by class"):
        counts = [
            {"Class": label, "Precision": f'{values["precision"]:.1%}',
             "Recall": f'{values["recall_sensitivity"]:.1%}', "Specificity": f'{values["specificity"]:.1%}',
             "F1": round(values["f1_score"], 3), "ROC-AUC": round(values["roc_auc"], 3),
             "TP": values["tp"], "TN": values["tn"], "FP": values["fp"], "FN": values["fn"]}
            for label, values in metrics["Testing"]["per_class"].items()
        ]
        st.dataframe(counts, hide_index=True)

    with st.expander("MedGemma graphs and downloads"):
        left, right = st.columns(2)
        for column, filename, description in (
            (left, "accuracy.png", "Training and validation accuracy"),
            (right, "loss.png", "Training and validation loss"),
            (left, "confusion_matrix.png", "Test confusion matrix"),
            (right, "roc_curve.png", "Test ROC curve"),
        ):
            path = MEDGEMMA_DIR / filename
            if path.is_file():
                column.image(str(path), caption=description)
        for filename, label, mime in (
            ("metrics_summary.csv", "Download MedGemma metrics", "text/csv"),
            ("predictions.csv", "Download MedGemma predictions", "text/csv"),
            ("evaluation_metrics.json", "Download full MedGemma report", "application/json"),
        ):
            path = MEDGEMMA_DIR / filename
            if path.is_file():
                st.download_button(label, path.read_bytes(), filename, mime)


def show_evaluation():
    show_medgemma_evaluation()
    probe_table = RESULTS_DIR / "softmax_vs_sigmoid_metrics.csv"
    if not probe_table.exists():
        st.info("Saved MedSigLIP probe results are unavailable.")
    else:
        st.subheader("MedSigLIP · Internal probe evaluation")
        st.dataframe(pd.read_csv(probe_table), hide_index=True)
        st.download_button("Download probe metrics", probe_table.read_bytes(), probe_table.name, "text/csv")
        task = st.selectbox("Task", ["4class", "2class"], format_func=lambda name: name.replace("class", "-class"))
        for prefix, caption in (("curves", "Training and validation curves"), ("confusion", "Confusion matrices")):
            figure = RESULTS_DIR / f"{prefix}_{task}_softmax_vs_sigmoid.png"
            if figure.exists():
                st.image(str(figure), caption=caption)

    external = RESULTS_DIR / "nih_external_metrics.csv"
    if external.exists():
        st.subheader("NIH external probe evaluation")
        st.dataframe(pd.read_csv(external), hide_index=True)

    reports = []
    for filename, split in (("step2_dev_auc.json", "Development"), ("step4_validation.json", "Validation"),
                            ("step6_final_test.json", "Final test")):
        path = NIH_DIR / filename
        if path.exists():
            metrics = json.loads(path.read_text())["methods"]["MedSigLIP"]
            reports.append({"Split": split, **{
                key: metrics[key] for key in ("auc", "accuracy", "sensitivity", "specificity") if key in metrics
            }})
    if reports:
        st.subheader("NIH frozen zero-shot evaluation")
        st.dataframe(reports, hide_index=True)
        roc = NIH_DIR / "figures" / "dev_roc_medsiglip.png"
        if roc.exists():
            st.image(str(roc), caption="Development ROC curve")
