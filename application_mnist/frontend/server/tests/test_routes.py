"""API integration smoke tests using a tiny synthetic 7x7 Boolean dataset.
No MNIST download, internet, PySDD, or reason search is required.
"""

import csv
import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sklearn.tree import DecisionTreeClassifier

from application_mnist.frontend.server import app as backend


def write_csv(path, rows):
    with Path(path).open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


@pytest.fixture
def fake_run(monkeypatch, tmp_path):
    run, model_id = 'pilot_002', '3_vs_8_g7_t0.2_demo_0_s42'
    folder = tmp_path / run
    folder.mkdir()
    (folder / 'settings.json').write_text(json.dumps({
        'tasks': [{'kind':'pair', 'positive_digit': 3, 'negative_digit': 8}],
        'trees': [{'name': 'demo', 'max_depth': 1}], 'seed': 42,
    }))
    write_csv(folder / 'models.csv', [{'model_id': model_id, 'task': '3_vs_8', 'grid': 7,
        'tree': 'demo', 'threshold': 0.2, 'val_accuracy': 0.5, 'status': 'ok'}])
    write_csv(folder / 'mistakes.csv', [{'model_id': model_id, 'mistake_index': 0,
        'status': 'ok', 'feedback_split': 'val', 'source_index': 0, 'predicted_label': 0,
        'desired_label': 1, 'distinct_revisions': 1, 'nearest_distance': 1,
        'enumeration_complete': 'True'}])
    write_csv(folder / 'revisions.csv', [{'model_id': model_id, 'mistake_index': 0,
        'candidate_index': 0, 'source_reason': '[[0, true]]', 'weakened_reason': '[]',
        'removed_literals': '[[0, true]]', 'source_count': 1, 'evaluation_split': 'val'}])

    train = np.zeros((8, 49), dtype=np.uint8)
    train[4:, 0] = 1
    target = np.zeros((2, 49), dtype=np.uint8)
    target[1, 0] = 1
    tree = DecisionTreeClassifier(max_depth=1, random_state=42).fit(train, train[:, 0])
    data = {
        'metadata': {'task': {'kind': 'pair', 'positive_digit':3, 'negative_digit':8},
                     'feature_spec': {'grid_size': 7}},
        'feature_names': np.array([f'ink_r{r}_c{c}' for r in range(7) for c in range(7)]),
        'train_features': train, 'train_images': np.zeros((8, 28, 28), dtype=np.uint8),
        'val_features': target, 'val_labels': np.array([1, 1], dtype=np.uint8),
        'val_images': np.zeros((2, 28, 28), dtype=np.uint8),
        'val_source_indices': np.array([0, 1]),
    }
    monkeypatch.setattr(backend, 'OUTPUTS', tmp_path)
    backend.table.cache_clear()
    backend.settings.cache_clear()
    monkeypatch.setattr(backend, 'prepared_data', lambda _run, _id: data)
    monkeypatch.setattr(backend, 'fitted_tree', lambda _run, _id: tree)
    yield run, model_id
    backend.table.cache_clear()
    backend.settings.cache_clear()


def test_end_to_end_endpoints(fake_run):
    run, model_id = fake_run
    client = TestClient(backend.app)
    assert client.get('/api/runs').json()['runs'] == [run]
    result = client.get('/api/models', params={'run': run}).json()['models']
    assert len(result) == 1 and result[0]['feedbackCount'] == 1
    assert client.get('/api/mistakes', params={'run': run, 'model_id': model_id}).json()['mistakes'][0]['index'] == 0
    params = {'run':run, 'model_id':model_id, 'mistake_index':0}
    example = client.get('/api/example', params=params)
    assert example.status_code == 200, example.text
    ex = example.json()
    assert ex['grid'] == 7 and len(ex['pixels']) == 784 and len(ex['features']) == 49
    assert ex['desired'] == '3' and ex['predicted'] == '8'
    assert ex['candidates'][0]['removed'] == [{'index':0,'row':0,'col':0,'requiresInk':True}]

    extra = {**params, 'candidate_index':0}
    family = client.get('/api/family', params=extra)
    assert family.status_code == 200, family.text
    result = family.json()
    assert result['realOriginalCount'] == 4
    assert result['realNewlyAllowedCount'] == 4
    assert result['syntheticOriginal'][0][0] == 1
    assert result['syntheticRelaxed'][0][0] == 0
    assert result['counterfactual'][0] == 1

    export = client.get('/api/revision-export', params=extra)
    assert export.status_code == 200, export.text
    payload = export.json()
    assert payload['original_positive_dnf_terms'] == [[[0, True]]]
    assert payload['weakened_reason'] == []
    assert payload['desired_label'] == 1
    assert payload['active_feature_indices'] == [0]

    assert client.get('/api/family', params={**params,'candidate_index':42}).status_code == 404
