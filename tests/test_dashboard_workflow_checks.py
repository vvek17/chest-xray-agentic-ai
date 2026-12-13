"""Verify that the new audit measures the actual dashboard, not old prompts."""

from pathlib import Path
from unittest.mock import Mock

from PIL import Image
import pytest

from prompt_engineering import check_dashboard_workflow as checks


def result(decision, status='accepted'):
    return {'decision': decision, 'status': status,
            'predictions': {'MedSigLIP': {'label': 'Normal'}, 'MedGemma': {'label': 'Pneumonia'}},
            'additional_analysis_status': 'finished'}


def test_metrics_do_not_treat_review_as_a_correct_prediction():
    rows = [dict(actual_label='Normal', source='NIH', result=result('Normal')),
            dict(actual_label='Pneumonia', source='NIH', result=result('Uncertain', 'needs_review')),
            dict(actual_label='Pneumonia', source='Guangzhou', result=result('Normal'))]
    m = checks.summarize(rows)
    assert m['current_dashboard_workflow']['correct'] == 1
    assert m['current_dashboard_workflow']['incorrect'] == 1
    assert m['current_dashboard_workflow']['needs_review_or_failed'] == 1
    assert m['current_dashboard_workflow']['accuracy_among_answered'] == .5
    assert m['current_dashboard_workflow']['correct_fraction_all'] == pytest.approx(1/3)
    assert m['individual_models']['MedGemma']['correct'] == 2


def test_runner_calls_the_exact_frontend_entry_point(tmp_path, monkeypatch):
    path = tmp_path / 'target.png'
    Image.new('RGB', (12, 12), 'gray').save(path)
    case = {'path': str(path), 'label': 'Normal', 'source': 'NIH',
            'patient_id': 'NIH|1', 'sha256': checks.digest(path)}
    analyze = Mock(return_value=result('Normal'))
    monkeypatch.setattr(checks.agent_review, 'analyze_case', analyze)
    row = checks.run_case(case)
    assert row['result']['decision'] == 'Normal'
    args = analyze.call_args.args
    assert args[1:] == (checks.get_siglip, checks.get_gemma)
    assert args[0].size == (12, 12)
    assert row['time_s'] >= 0
    case['sha256'] = 'wrong'
    row = checks.run_case(case)
    assert row['result']['status'] == 'needs_review'
    assert 'error' in row
    assert analyze.call_count == 1


def test_cohort_is_balanced_and_excludes_training_groups(tmp_path, monkeypatch):
    records = []
    color = 0
    for partition, count in (('train', 6), ('val', 12)):
        for source in ('Guangzhou', 'NIH'):
            for label in checks.LABELS:
                for index in range(count):
                    path = tmp_path / f'{partition}_{source}_{label}_{index}.png'
                    Image.new('RGB', (8, 8), (color, color, color)).save(path)
                    color += 1
                    records.append(dict(new_path=str(path), split=partition, source=source, label=label,
                                        role='main', patient_group=f'{partition}-{label}-{index}',
                                        new_sha256=checks.digest(path), old_sha256=f'old-{path.name}'))
    monkeypatch.setattr(checks, 'read_csv', lambda path: records if 'dataset_manifest' in path.name else [])
    first = checks.cohorts()
    assert first == checks.cohorts()
    assert len(first['cohorts']['exploration']) == 10
    assert len(first['cohorts']['validation']) == 40
    assert set(first['cohort_sources']['validation'].values()) == {10}
    train = {r['patient_id'] for r in first['cohorts']['exploration']}
    val = {r['patient_id'] for r in first['cohorts']['validation']}
    assert train.isdisjoint(val)
    assert first['test_images_read'] is False
