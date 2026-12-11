import numpy as np
import pytest
from fastapi.testclient import TestClient

from application_mnist.data.features import FeatureSpec
from application_mnist.data.pipeline import BinaryTask, prepare_dataset, load_prepared, save_prepared
from application_mnist.data.representations import transform_pixels
from application_mnist.frontend.server import concepts
from application_mnist.frontend.server.app import app


@pytest.fixture
def setup(monkeypatch, tmp_path):
    monkeypatch.setattr(concepts, 'ROOT', tmp_path)
    monkeypatch.setattr(concepts, 'OUTPUT', tmp_path / 'outputs' / 'concept_patterns')
    images = np.zeros((40, 28, 28), dtype=np.uint8)
    images[:20, 14:, 14:] = 255
    images[20:, :14, :14] = 255
    labels = np.repeat([0, 1, 2, 3], 10)
    raw = dict(train_images=images, train_labels=labels, test_images=images, test_labels=labels)
    monkeypatch.setattr(concepts, 'raw', lambda: raw)
    concepts.dataset.cache_clear()
    config = {'task': {'kind': 'pair', 'positive_digit': 3, 'negative_digit': 0},
              'grid': 7, 'threshold': .2, 'seed': 10, 'train_limit': 20, 'test_limit': 20, 'val_fraction': .2}
    yield TestClient(app), config, tmp_path
    concepts.dataset.cache_clear()


def test_manual_draw_and_export(setup):
    client, config, root = setup
    data = client.post('/api/concepts/dataset', json=config).json()
    assert data['grid'] == 7
    assert [g['count'] for g in data['classes']] == [8, 8]
    patterns = [{'literals': [[0, 1], [1, 1]], 'group': 1}, {'literals': [[48, 1]], 'group': 0}]
    body = dict(config=config, patterns=patterns, selected=[0, 1], draft=patterns[0], tolerance=0)
    response = client.post('/api/concepts/stats', json=body)
    assert response.status_code == 200, response.text
    stats = response.json()
    assert [r['count'] for r in stats['draft']] == [0, 8]
    assert [r['count'] for r in stats['all']] == [0, 0]
    assert [r['count'] for r in stats['any']] == [8, 8]
    body['selected'] = [0]
    assert [r['count'] for r in client.post('/api/concepts/stats', json=body).json()['all']] == [0, 8]
    response = client.post('/api/concepts/save', json=dict(body, name='test'))
    assert response.status_code == 200, response.text
    paths = response.json()
    converted = load_prepared(root / paths['dataset'])
    assert converted['train_features'].shape == (16, 2)
    assert np.array_equal(converted['train_features'], transform_pixels(converted['train_pixel_features'], converted))
    loaded = client.post('/api/concepts/load', json={'path': paths['dictionary']}).json()
    assert [p['group'] for p in loaded['patterns']] == [1, 0]
    assert len(loaded['classes']) == 2
    assert loaded['provenance']['discovery_method'] == 'handcrafted'
    assert paths['dictionary'] in client.get('/api/concepts/catalog').json()['dictionaries']
    assert client.post('/api/concepts/save', json=dict(body, tolerance=1)).status_code == 400


def test_auto_discovery_and_subset(setup):
    client, config, root = setup
    config['task'] = {'kind': 'parity', 'positive_parity': 'odd', 'digits': [0, 3]}
    response = client.post('/api/concepts/generate', json={'config': config, 'target': 1, 'name': 'auto',
        'settings': {'min_literals': 2, 'max_literals': 3, 'max_candidates': 500, 'beam_width': 30, 'max_patterns': 3, 'min_contrast': .1}})
    assert response.status_code == 200, response.text
    saved = response.json()
    doc = client.post('/api/concepts/load', json={'path': saved['dictionary']}).json()
    assert doc['patterns'] and all(p['group'] == 1 for p in doc['patterns'])
    assert doc['provenance']['task']['digits'] == [0, 3]
    assert all(len(g['average']) == 49 for g in doc['classes'])
    assert (root / saved['dataset']).exists()


def test_saved_dictionary_fallback_and_path_validation(setup):
    client, config, root = setup
    body = {'config': config, 'patterns': [{'literals': [[0, 1]], 'group': 1}], 'tolerance': 0}
    paths = client.post('/api/concepts/save', json=body).json()
    (root / paths['dataset']).unlink()
    doc = client.post('/api/concepts/load', json={'path': paths['dictionary']}).json()
    assert doc['classes'] == [] and doc['patterns'][0]['stats'] is None
    assert client.post('/api/concepts/load', json={'path': '../../concepts.json'}).status_code == 400
