"""Protocol and failure checks; all synthetic data stays in temporary folders."""

import json
from pathlib import Path
from unittest.mock import Mock

from PIL import Image
import pytest

from prompt_engineering import run_prompt_logs as logs


@pytest.fixture
def cohort(tmp_path, monkeypatch):
    for part, offset in (("Training", 0), ("Validation", 80)):
        for label, class_offset in (("Normal", 0), ("Pneumonia", 30)):
            folder = tmp_path / part / label
            folder.mkdir(parents=True)
            for index in range(7):
                name = f"person{offset + index}_virus_1.png" if label == "Pneumonia" else f"CHNCXR_{offset+index:04d}_0.png"
                Image.new("RGB", (12, 12), (offset + class_offset + index,) * 3).save(folder / name)
    monkeypatch.setattr(logs.config, "TRAIN_DIR", tmp_path / "Training")
    monkeypatch.setattr(logs.config, "VAL_DIR", tmp_path / "Validation")
    return tmp_path


def test_fixed_balanced_protocol_and_no_patient_leakage(cohort):
    train = logs.protocol("exploration", 5, 42)
    val = logs.protocol("validation", 3, 42)
    assert train == logs.protocol("exploration", 5, 42)
    assert [case["true_label"] for case in train["cases"]].count("Normal") == 5
    assert len(train["cases"]) == 10
    assert {case["patient_id"] for case in train["cases"]}.isdisjoint(case["patient_id"] for case in val["cases"])
    assert {case["patient_id"] for case in val["cases"]}.isdisjoint(item["patient_id"] for item in val["examples"])
    assert val["selected_training_patient_overlap"] == 0
    assert all("Testing" not in case["path"] for case in val["cases"])


def test_known_patient_siblings_are_not_resampled(tmp_path):
    items = [(tmp_path / "person1_virus_1.png", "Pneumonia"),
             (tmp_path / "person1_bacteria_2.png", "Pneumonia"),
             (tmp_path / "CHNCXR_1_0.png", "Normal")]
    selected = logs.sample_cases(items, 1, 42)
    assert len(selected) == 2
    assert logs.identity(items[0][0]) == logs.identity(items[1][0])
    with pytest.raises(ValueError):
        logs.sample_cases(items, 2, 42)


def test_prompt_text_and_no_hint_handling():
    scores = {"Normal": .8, "Pneumonia": .2, "Covid-19": .01, "Tuberculosis": .01}
    original = json.dumps(logs.PROMPTS, sort_keys=True)
    for name in logs.PROMPT_NAMES:
        prompt = logs.build_prompt(logs.PROMPTS[name], scores)
        if name in ("2c_v1", "2c_fs1"):
            assert prompt["user"] == logs.PROMPTS[name]["user"]
        else:
            assert prompt["user"] == logs.PROMPTS[name]["user"].format(label="Normal", conf=.8)
    assert json.dumps(logs.PROMPTS, sort_keys=True) == original
    assert logs.recognized_answer("Normal or Pneumonia") == "Other"


@pytest.fixture
def tools(monkeypatch):
    scores = {"Normal": .8, "Pneumonia": .2, "Covid-19": .01, "Tuberculosis": .01}
    models = Mock(checker="checker")
    monkeypatch.setattr(logs, "predict", Mock(return_value=scores))
    monkeypatch.setattr(logs, "check_xray", Mock(return_value={"status": "accepted"}))
    monkeypatch.setattr(logs, "ask_medgemma", Mock(return_value="Normal"))
    return models


def test_offline_and_gated_modes_do_not_get_confused(cohort, tools):
    case = logs.protocol("exploration", 1, 42)["cases"][0]
    logs.check_xray.return_value = {"status": "needs_review", "reason": "outside_supported_labels"}
    gated = logs.infer_case(case, logs.PROMPTS["2c_v1"], tools, [], mode="scope_gated")
    assert gated["final_output"] == "Needs review"
    assert gated["output"]["scores"] is None
    logs.predict.assert_not_called()
    logs.ask_medgemma.assert_not_called()
    offline = logs.infer_case(case, logs.PROMPTS["2c_v1"], tools, [])
    assert offline["output"]["medgemma_raw"] == "Normal"
    assert offline["final_output"] == "Needs review"
    logs.ask_medgemma.assert_called_once()


def test_error_checkpoint_and_fair_summary(cohort, tools, tmp_path):
    logs.ask_medgemma.side_effect = [RuntimeError("generation failed")] + ["Normal"] * 9
    folder = tmp_path / "results"
    logs.run(None, folder, phase="exploration", per_class=1, models=tools)
    saved = [json.loads((folder / f"{name}.json").read_text()) for name in logs.PROMPT_NAMES]
    paths = [[row["image_path"] for row in result["results"]] for result in saved]
    assert all(value == paths[0] for value in paths)
    assert saved[0]["results"][0]["error"]["stage"] == "medgemma"
    assert len(saved[0]["results"]) == 2
    assert saved[1]["results"][0]["output"]["medgemma_raw"] == "Normal"
    assert (folder / "comparison.json").exists()
    assert json.loads((folder / "comparison.json").read_text())["same_cohort"]


def test_invalid_answer_counts_as_incorrect_and_review():
    rows = [{"actual_label": "Normal", "output": {"medgemma_raw": "Normal or Pneumonia"}, "final_output": "Needs review"},
            {"actual_label": "Pneumonia", "output": {"medgemma_raw": "Pneumonia"}, "final_output": "Pneumonia"}]
    result = logs.summarize(rows)
    assert result["raw_correct"] == 1
    assert result["invalid_or_missing_answers"] == 1
    assert result["coverage"] == .5
    assert result["accuracy_among_answered"] == 1
    low, high = logs.wilson(5, 10)
    assert low == pytest.approx(.236593, abs=1e-6)
    assert high == pytest.approx(.763407, abs=1e-6)


def test_protocol_changes_cannot_overwrite_results(cohort, tmp_path):
    folder = tmp_path / "locked"
    logs.run(None, folder, per_class=1, prepare_only=True)
    with pytest.raises(ValueError, match="manifest differs"):
        logs.run(None, folder, per_class=2, prepare_only=True)


def test_agent_upload_change_removes_old_answer(tmp_path, monkeypatch):
    from frontend import agent_review
    from streamlit.testing.v1 import AppTest
    from backend import conditional_review as review
    import io

    calls = []
    def classify(original, *args):
        calls.append(original.getpixel((0, 0)))
        return {"decision": "Normal", "status": "accepted", "predictions": {},
                "reasons": [], "additional_analysis_status": "skipped", "additional_analysis": ""}
    monkeypatch.setattr(agent_review, "analyze_case", classify)
    monkeypatch.setattr(agent_review, "save_case", lambda case: True)
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "frontend/app.py"), default_timeout=30).run()
    def upload(value):
        data = __import__("io").BytesIO()
        Image.new("RGB", (16, 16), value).save(data, format="PNG")
        app.file_uploader(key="agent_review_upload").set_value(("image.png", data.getvalue(), "image/png")).run()
    upload("gray")
    app.button(key="run_agent_review").click().run()
    assert not app.exception
    assert "result" in app.session_state["agent_review_case"]
    upload("white")
    assert not app.exception
    assert "result" not in app.session_state["agent_review_case"]
    assert len(calls) == 1


def test_standalone_prompt_change_invalidates_only_affected_model():
    import streamlit as st
    from frontend.app import update_prompt_inputs
    case = {"models": {"MedSigLIP": {"label": "Normal"}, "MedGemma": {"label": "Normal"}}}
    update_prompt_inputs(case, "first", "shared")
    case["models"] = {"MedSigLIP": {"label": "Normal"}, "MedGemma": {"label": "Normal"}}
    update_prompt_inputs(case, "second", "shared")
    assert "MedSigLIP" not in case["models"]
    assert case["models"]["MedGemma"]["label"] == "Normal"
