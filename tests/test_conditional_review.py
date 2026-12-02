"""Regression checks for the hybrid decision rules and separate review storage.

The rules under test:
  1. Same class from both models -> that class is the final answer, whatever the scores.
  2. Different classes -> all three additional analysis steps run, whatever the scores.
  3. After the extra analysis: the highest combined score above 70% is the final answer,
     unless the extra analysis points at the other class. Otherwise human review.
"""

import io
import json
from pathlib import Path
import sqlite3
from unittest.mock import Mock

from PIL import Image
import pytest
from streamlit.testing.v1 import AppTest

from backend import conditional_review as review
from backend import review_storage
from frontend import agent_review

APP = Path(__file__).resolve().parents[1] / "frontend/app.py"
POLICY = {
    "calibration": [dict(center=0, scale=1, slope=1, intercept=0)] * 2,
    "weights": [0.4, 0.6], "minimum_contrast": 0.28,
    "agreement_threshold": 0.60, "disagreement_threshold": 0.60,
}
VALIDATION = {
    "MedSigLIP": {"tn": 27, "fp": 5, "fn": 4, "tp": 28},
    "MedGemma": {"tn": 32, "fp": 0, "fn": 6, "tp": 26},
}
# strengths=(0.01, 2) is a weak MedSigLIP call against a strong MedGemma call. With
# the weights above the combined score reaches 0.7872 for MedGemma's class, which is
# the only pair here that clears the 70% cutoff.
INCONCLUSIVE = "Test observations"


def image():
    return Image.linear_gradient("L").convert("RGB")


def score(label, strength):
    return [strength, -strength] if label == "Normal" else [-strength, strength]


def classify_pair(original, siglip, gemma, generate, *, strengths=(1, 1), safety=None):
    return review.run_review(original, {
        "MedSigLIP": lambda _: score(siglip, strengths[0]),
        "MedGemma": lambda _: score(gemma, strengths[1]),
    }, POLICY, VALIDATION, safety, generate)


# ============================================================
# Rule 1 and rule 2: agreement is accepted, disagreement is analysed
# ============================================================
@pytest.mark.parametrize("siglip,gemma", [
    ("Normal", "Normal"), ("Pneumonia", "Pneumonia"),
    ("Normal", "Pneumonia"), ("Pneumonia", "Normal"),
])
@pytest.mark.parametrize("strengths", [(1, 1), (0.01, 0.01), (1, 0.01), (0.01, 1)])
def test_route_depends_on_disagreement_at_all_score_levels(siglip, gemma, strengths, monkeypatch):
    """High, low and close initial scores never change which route is taken."""
    original = image()
    safety = Mock(side_effect=AssertionError("Legacy checks must be skipped."))
    check_reliability = Mock(wraps=review.decisions)
    monkeypatch.setattr(review, "decisions", check_reliability)
    generate = Mock(return_value=INCONCLUSIVE)
    result = classify_pair(original, siglip, gemma, generate, strengths=strengths, safety=safety)
    assert [r["label"] for r in result["predictions"].values()] == [siglip, gemma]
    safety.assert_not_called()
    if siglip == gemma:
        # Rule 1: accepted at once, with no extra analysis and no review.
        assert result["decision"] == siglip and result["status"] == "accepted"
        assert result["additional_analysis_status"] == "skipped"
        assert "reliability_check" not in result and "disagreement_resolution" not in result
        assert result["reasons"] == []
        check_reliability.assert_not_called()
        generate.assert_not_called()
    else:
        # Rule 2: all three extra steps run every time the labels differ.
        assert result["additional_analysis_status"] == "finished"
        assert result["reliability_check"]["models_agree"] is False
        check_reliability.assert_called_once()
        generate.assert_called_once_with(original)
        for name, label in zip(review.MODELS, (siglip, gemma), strict=True):
            assert result["predictions"][name]["validation_reliability"]["class"] == label
        assert result["disagreement_resolution"]["cutoff"] == 0.70


# ============================================================
# Rule 3: the combined score after the extra analysis decides
# ============================================================
@pytest.mark.parametrize("siglip,gemma,expected", [
    ("Normal", "Pneumonia", "Pneumonia"),
    ("Pneumonia", "Normal", "Normal"),
])
def test_resolved_disagreement_is_answered(siglip, gemma, expected):
    """Above 70% the case is answered, even though the extra analysis is inconclusive."""
    result = classify_pair(image(), siglip, gemma, Mock(return_value=INCONCLUSIVE), strengths=(0.01, 2))
    resolution = result["disagreement_resolution"]
    assert resolution["weighted_scores"][expected] > 0.70
    assert resolution["analysis_label"] is None and resolution["analysis_conflicts"] is False
    assert result["decision"] == expected and result["status"] == "accepted"
    assert result["reasons"] == []


@pytest.mark.parametrize("strengths,note", [
    ((1, 1), "both models confident"),
    ((0.01, 0.01), "both models close to each other"),
    ((2, 0.01), "just below the cutoff at 0.6898"),
])
def test_combined_score_at_or_below_cutoff_needs_review(strengths, note):
    result = classify_pair(image(), "Pneumonia", "Normal", Mock(return_value=INCONCLUSIVE), strengths=strengths)
    scores = result["disagreement_resolution"]["weighted_scores"]
    assert max(scores.values()) <= 0.70, note
    assert result["decision"] == "Uncertain" and result["status"] == "needs_review"
    assert any("70%" in reason for reason in result["reasons"])


def test_inconclusive_analysis_alone_does_not_force_review():
    """An inconclusive report supports neither class, so it cannot block an answer."""
    for report in ("Findings are nonspecific.", "Pneumonia cannot be excluded.", INCONCLUSIVE):
        assert review.explicit_analysis_label(report) is None
        result = classify_pair(image(), "Normal", "Pneumonia", Mock(return_value=report), strengths=(0.01, 2))
        assert result["decision"] == "Pneumonia" and result["status"] == "accepted", report


def test_analysis_supporting_the_other_class_sends_the_case_to_review():
    generate = Mock(return_value="Impression: Normal.")
    result = classify_pair(image(), "Normal", "Pneumonia", generate, strengths=(0.01, 2))
    resolution = result["disagreement_resolution"]
    assert resolution["candidate"] == "Pneumonia" and resolution["weighted_scores"]["Pneumonia"] > 0.70
    assert resolution["analysis_label"] == "Normal" and resolution["analysis_conflicts"] is True
    assert result["decision"] == "Uncertain" and result["status"] == "needs_review"
    assert any("supports the other class" in reason for reason in result["reasons"])


def test_analysis_agreeing_with_the_combined_score_is_answered():
    result = classify_pair(image(), "Normal", "Pneumonia", Mock(return_value="Impression: Pneumonia."),
                           strengths=(0.01, 2))
    assert result["disagreement_resolution"]["analysis_label"] == "Pneumonia"
    assert result["decision"] == "Pneumonia" and result["status"] == "accepted"


def test_agreement_is_accepted_even_when_the_combined_score_would_be_low():
    """Rule 1 ignores the scores. A 0.50 combined score still gives the shared label."""
    generate = Mock()
    result = classify_pair(image(), "Normal", "Normal", generate, strengths=(0.001, 0.001))
    assert result["decision"] == "Normal" and result["status"] == "accepted"
    generate.assert_not_called()


# ============================================================
# Input validity, unchanged
# ============================================================
def test_generator_error_still_requests_human_review():
    original = image()
    generate = Mock(side_effect=RuntimeError("model unavailable"))
    disagreed = classify_pair(original, "Pneumonia", "Normal", generate)
    assert disagreed["decision"] == "Uncertain" and disagreed["additional_analysis_status"] == "failed"
    assert "Human review is still needed" in disagreed["reasons"][-1]
    generate.assert_called_once_with(original)


def test_bad_score_does_not_trigger_generation():
    generate, safety = Mock(), Mock()
    result = review.run_review(image(), {
        "MedSigLIP": lambda _: [1, float("nan")], "MedGemma": lambda _: [1, -1],
    }, POLICY, VALIDATION, safety, generate)
    assert result["decision"] == "Uncertain"
    assert list(result["predictions"]) == ["MedGemma"]
    generate.assert_not_called()
    safety.assert_not_called()


def test_low_contrast_image_still_needs_review():
    flat = Image.new("RGB", (64, 64), (120, 120, 120))
    result = classify_pair(flat, "Normal", "Pneumonia", Mock(return_value=INCONCLUSIVE), strengths=(0.01, 2))
    assert result["reliability_check"]["image_check"] == "low_image_contrast"
    assert result["decision"] == "Uncertain" and result["status"] == "needs_review"


def test_generation_prompt_contains_only_original_and_fixed_instruction():
    original = image()
    assert review.analysis_messages(original) == [{"role": "user", "content": [
        {"type": "image", "image": original}, {"type": "text", "text":
         "Examine this chest X-ray independently. Describe visible lung abnormalities and findings that may "
         "support or oppose pneumonia. Explain any limitations or uncertainty. Do not invent findings or force a diagnosis."},
    ]}]


# ============================================================
# The Streamlit page
# ============================================================
def open_app(monkeypatch, database, siglip, gemma, generate, strengths=(1, 1)):
    monkeypatch.setattr(agent_review, "DATABASE", database)
    monkeypatch.setattr(agent_review, "analyze_case", lambda original, *_: classify_pair(
        original, siglip, gemma, generate, strengths=strengths,
    ))
    buffer = io.BytesIO()
    image().save(buffer, format="PNG")
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    app.file_uploader(key="agent_review_upload").set_value(("xray.png", buffer.getvalue(), "image/png")).run()
    return app.button(key="run_agent_review").click().run()


def test_streamlit_submission_keeps_ai_result_separate(tmp_path, monkeypatch):
    database = tmp_path / "review_sessions.sqlite3"
    monkeypatch.setattr(agent_review, "DATABASE", database)
    generate = Mock(return_value=INCONCLUSIVE)
    analyze = Mock(side_effect=lambda original, *_: classify_pair(
        original, "Normal", "Pneumonia", generate,
    ))
    monkeypatch.setattr(agent_review, "analyze_case", analyze)
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    upload = app.file_uploader(key="agent_review_upload")
    upload.set_value(("broken.png", b"invalid", "image/png")).run()
    assert not app.exception and any("No model was run" in item.value for item in app.error)
    analyze.assert_not_called()
    data = io.BytesIO()
    image().save(data, format="PNG")
    app.file_uploader(key="agent_review_upload").set_value(("xray.png", data.getvalue(), "image/png")).run()
    app.button(key="run_agent_review").click().run()
    assert not app.exception
    assert {m.label: m.value for m in app.metric} == {
        "Final classification": "Uncertain", "Outcome": "Human review",
    }
    assert any(item.value == "Model Disagreement Analysis" for item in app.subheader)
    assert any(item.value == INCONCLUSIVE for item in app.text)
    next(w for w in app.selectbox if w.label == "Reviewer decision").set_value("Pneumonia")
    next(w for w in app.text_area if w.label.startswith("Reviewer reasoning")).set_value("Independent review")
    next(w for w in app.button if w.label == "Submit review").click().run()
    assert not app.exception and any("remains unverified" in item.value for item in app.success)
    assert analyze.call_count == generate.call_count == 1
    with sqlite3.connect(database) as db:
        run_id, ai_result = db.execute("SELECT run_id, result_json FROM ai_runs").fetchone()
        saved = db.execute("SELECT run_id, decision, reasoning, verified_ground_truth FROM human_reviews").fetchone()
    assert json.loads(ai_result)["decision"] == "Uncertain"
    assert saved == (run_id, "Pneumonia", "Independent review", 0)
    with pytest.raises(sqlite3.IntegrityError):
        review_storage.save_human_review(database, run_id, "Normal")


def test_streamlit_accepts_low_score_agreement_without_review(tmp_path, monkeypatch):
    generate = Mock()
    app = open_app(monkeypatch, tmp_path / "review.sqlite3", "Normal", "Normal", generate, strengths=(0.01, 0.01))
    assert not app.exception
    assert {m.label: m.value for m in app.metric} == {
        "Final classification": "Normal", "Outcome": "Answered",
    }
    assert all(item.value != "Model Disagreement Analysis" for item in app.subheader)
    assert all(item.label != "Reliability and safety checks" for item in app.expander)
    assert all(item.label != "Submit review" for item in app.button)
    generate.assert_not_called()


def test_streamlit_shows_a_resolved_disagreement_without_the_review_form(tmp_path, monkeypatch):
    """A disagreement the extra analysis resolves is answered, with no review form."""
    generate = Mock(return_value=INCONCLUSIVE)
    app = open_app(monkeypatch, tmp_path / "review.sqlite3", "Normal", "Pneumonia", generate, strengths=(0.01, 2))
    assert not app.exception
    assert {m.label: m.value for m in app.metric} == {
        "Final classification": "Pneumonia", "Outcome": "Answered",
    }
    assert any(item.value == "Model Disagreement Analysis" for item in app.subheader)
    assert any(item.value == INCONCLUSIVE for item in app.text)
    assert all(item.label != "Submit review" for item in app.button)
    assert all(w.label != "Reviewer decision" for w in app.selectbox)
    generate.assert_called_once()
