"""Check the upload dashboard, model buttons, safety decision, and saved evaluations."""

import io
from pathlib import Path

from PIL import Image
from streamlit.testing.v1 import AppTest
import torch

from backend import xray_check
from frontend import disagreement, evaluation, prompt_classifiers


APP = str(Path(__file__).resolve().parents[1] / "frontend" / "app.py")


def open_app():
    return AppTest.from_file(APP, default_timeout=30).run()


def button(app, name):
    return next(item for item in app.button if item.label == name)


def upload(app):
    buffer = io.BytesIO()
    Image.new("RGB", (12, 12)).save(buffer, format="PNG")
    uploader = next(item for item in app.file_uploader if item.key.startswith("research_xray_"))
    return uploader.set_value(("xray.png", buffer.getvalue(), "image/png")).run()


def test_analysis_and_saved_metrics_render():
    app = open_app()
    assert not app.exception
    assert [tab.label for tab in app.tabs] == ["Analyze X-ray", "Standalone models", "Evaluation results", "About"]
    assert app.tabs[0].file_uploader[0].key == "agent_review_upload"
    assert [item.label for item in app.button] == ["MedGemma", "MedSigLIP"]
    next(widget for widget in app.selectbox if widget.label == "Task").set_value("2class").run()
    assert not app.exception
    if (evaluation.MEDGEMMA_DIR / "evaluation_metrics.json").is_file():
        assert len(app.dataframe) == 5
        assert any("MedGemma · Normal vs Pneumonia" in heading.value for heading in app.subheader)
        assert app.dataframe[0].value["Images"].tolist() == [40, 80, 140]
    else:
        assert len(app.dataframe) == 3


def test_dashboard_runs_models_and_checks_and_reuses_results(monkeypatch):
    calls = []

    def classify(name, label):
        def predict(_classifier, image, prompt=None, *, details, **kwargs):
            assert image.size == (12, 12) and details
            chosen = kwargs.get("descriptions") or prompt
            calls.append((name, chosen))
            return {
                "label": label, "scores": {label: 0.7}, "findings": "", "uncertainty": "",
            }
        return predict

    def features(_checker, _image):
        calls.append("image features")
        return torch.tensor([[1.0]])

    monkeypatch.setattr(xray_check, "load_checker", lambda: {
        "four": {"Covid-19": 0.01, "Normal": 0.97, "Pneumonia": 0.01, "Tuberculosis": 0.01},
        "two": {"Normal": 0.95, "Pneumonia": 0.05}, "averages": torch.tensor([[0.9]]),
    })
    monkeypatch.setattr(xray_check, "photo_to_numbers", features)
    monkeypatch.setattr(xray_check, "use_probe", lambda probe, _features: probe)
    monkeypatch.setattr(prompt_classifiers, "load_medgemma_classifier", lambda: None)
    monkeypatch.setattr(prompt_classifiers, "predict_medgemma", classify("MedGemma", "Pneumonia"))
    monkeypatch.setattr(prompt_classifiers, "predict_medsiglip", classify("MedSigLIP", "Normal"))

    app = open_app()
    assert button(app, "MedGemma").disabled and button(app, "MedSigLIP").disabled
    upload(app)
    app.text_area[0].set_value("Look for visible changes.").run()
    button(app, "MedGemma").click().run()
    assert [metric.value for metric in app.metric] == ["Pneumonia"]
    assert calls == [("MedGemma", None)]
    button(app, "MedSigLIP").click().run()
    assert not app.exception
    assert [metric.value for metric in app.metric] == ["Normal", "Pneumonia"]
    assert any("returned different labels" in item.value for item in app.warning)
    assert any(item.value == "Model Disagreement Analysis" for item in app.subheader)
    assert any(item.label == "MedGemma raw output and classification" for item in app.expander)
    assert calls == [
        ("MedGemma", None), "image features", ("MedSigLIP", "Look for visible changes."),
    ]
    assert "checks" not in app.session_state.case
    button(app, "Run safety checks").click().run()
    assert app.session_state.case["checks"]["status"] == xray_check.ACCEPTED

    app.text_area[0].set_value("Look at both lungs.").run()
    assert [metric.value for metric in app.metric] == ["Pneumonia"]
    button(app, "MedSigLIP").click().run()
    assert calls[-1] == ("MedSigLIP", "Look at both lungs.")
    assert calls.count("image features") == 1

    picker = app.selectbox(key="research_prompt_preset")
    picker.set_value("class_descriptions").run()
    button(app, "MedSigLIP").click().run()
    assert calls[-1] == ("MedSigLIP", prompt_classifiers.MEDSIGLIP_PROMPTS)
    assert calls.count("image features") == 1
    assert calls.count(("MedGemma", None)) == 1

    button(app, "Remove image").click().run()
    assert not app.metric and not app.exception and button(app, "MedSigLIP").disabled



def test_disagreement_safety_table_uses_the_actual_failed_gate():
    four = {"Covid-19": 0.6, "Normal": 0.3, "Pneumonia": 0.05, "Tuberculosis": 0.02}
    two = {"Normal": 0.95, "Pneumonia": 0.05}
    for score, statuses in (
        (0.3, ["Failed", "Not reached", "Not reached"]),
        (0.5, ["Passed", "Failed", "Not reached"]),
    ):
        inputs = score, four, two
        rows = disagreement.safety_rows(inputs, xray_check.decide(*inputs))
        assert [row["Status"] for row in rows] == statuses
        assert [row["Score"] for row in rows] == [score, 0.62, 0.95]
        assert [row["Threshold"] for row in rows] == ["≥ 0.43", "< 0.20", "≥ 0.80"]
