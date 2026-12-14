"""ARS assets are usable in the direct revision UI without any retraining."""
import numpy as np
import pytest
from fastapi.testclient import TestClient
from application_mnist.frontend.server import app as backend
from application_mnist.frontend.server import ars_revision_models as bridge
from application_mnist.frontend.server import ars
from application_mnist.active_reason_selection.candidates import CandidateGenerator
from application_mnist.experiments.ars_suite import load_asset
from application_mnist.frontend.server.tests.test_ars_routes import make_suite, fake_mnist


@pytest.fixture
def revision_client(tmp_path, monkeypatch):
    monkeypatch.setattr(backend, 'OUTPUTS', tmp_path)
    monkeypatch.setattr(backend, 'raw_mnist', fake_mnist)
    # Exercise exact small-support reference generation when PySDD is unavailable.
    calls = []
    def generator(*args, **kwargs):
        calls.append(True)
        return CandidateGenerator(*args, backend='reference', **kwargs)
    monkeypatch.setattr(bridge, 'CandidateGenerator', generator)
    def clear():
        bridge.clear()
        ars.load_model.cache_clear()
        for f in (backend.table, backend.settings, backend.prepared_data, backend.fitted_tree):
            f.cache_clear()
    clear()
    yield TestClient(backend.app), calls
    clear()


def check_model(client, calls, root, run, mid, representation):
    before = len(calls)
    run_list = client.get('/api/runs').json()
    assert run in run_list['runs'] and run in run_list['preparedRuns']
    models = client.get('/api/models', params={'run': run})
    assert models.status_code == 200, models.text
    model = next(m for m in models.json()['models'] if m['id'] == mid)
    assert model['prepared'] and model['representation'] == representation
    assert len(calls) == before  # browsing is cheap, no candidate enumeration
    data, tree, _ = load_asset(root / run, mid)
    predictions = tree.predict(data['val_features'])
    assert model['valAccuracy'] == round(float(np.mean(predictions == data['val_labels'])), 4)
    assert model['feedbackCount'] > 0
    params = dict(run=run, model_id=mid)
    response = client.get('/api/mistakes', params=params)
    assert response.status_code == 200, response.text
    mistakes = response.json()['mistakes']
    assert mistakes, response.text
    assert len(calls) == before + 1
    assert set(m['index'] for m in mistakes) <= set(data['ars_feedback_indices'])
    assert not set(m['index'] for m in mistakes) & set(data['ars_query_indices'])
    for m in mistakes:
        assert predictions[m['index']] != data['val_labels'][m['index']]
    params['mistake_index'] = mistakes[0]['index']
    ex = client.get('/api/example', params=params)
    assert ex.status_code == 200, ex.text
    example = ex.json()
    assert example['representation'] == representation
    assert example['features'] == data['val_features'][params['mistake_index']].tolist()
    assert example['pixels'] == data['val_images'][params['mistake_index']].reshape(-1).tolist()
    assert example['scenario'] == model['scenario']
    atlas = client.get('/api/atlas', params=params)
    assert atlas.status_code == 200, atlas.text
    params['candidate_index'] = example['candidates'][0]['index']
    family = client.get('/api/family', params=params)
    assert family.status_code == 200, family.text
    export = client.get('/api/revision-export', params=params)
    assert export.status_code == 200, export.text
    assert export.json()['provenance']['model_id'] == mid
    assert export.json()['provenance']['run'] == run
    assert len(calls) == before + 1  # cached reason search reused
    # No revision CSVs or duplicate model bundles are written.
    assert not (root / run / 'revisions.csv').exists()
    assert not (root / run / 'mistakes.csv').exists()


@pytest.mark.parametrize('representation', ['pixels', 'concepts', 'hybrid'])
def test_prepared_suite_revision(revision_client, tmp_path, representation):
    client, calls = revision_client
    run, mid = make_suite(tmp_path, representation)
    check_model(client, calls, tmp_path, run, mid, representation)


def test_frontend_trained_model_revision(revision_client, tmp_path):
    client, calls = revision_client
    result = client.post('/api/ars/train', json=dict(task='parity', grid=7,
        representation='pixels', condition='normal', train_limit=200,
        test_limit=80, val_fraction=.4, feedback_fraction=.4,
        max_depth=2, min_samples_leaf=3))
    assert result.status_code == 200, result.text
    run, mid = result.json()['run'], result.json()['model_id']
    assert run.startswith('ars_frontend_')
    check_model(client, calls, tmp_path, run, mid, 'pixels')


def test_multiple_models_and_constant_classifier(revision_client, tmp_path):
    from application_mnist.experiments.ars_suite import prepare_suite
    from application_mnist.data.pipeline import BinaryTask
    client, calls = revision_client
    run = 'mixed_suite'
    result = prepare_suite(fake_mnist(), tmp_path / run,
        tasks=[BinaryTask(kind='parity')], grids=[7],
        scenarios=[dict(name='normal', kind='normal')], representations=['pixels'],
        trees=[dict(name='constant', max_depth=1, min_samples_leaf=200),
               dict(name='shallow', max_depth=2, min_samples_leaf=3)],
        seeds=[10], train_limit=200, test_limit=80, val_fraction=.4, feedback_fraction=.4)
    assert (result.status == 'ok').all(), result.to_string()
    r = client.get('/api/models', params={'run': run})
    assert r.status_code == 200, r.text
    models = r.json()['models']
    assert len(models) == 2 and not calls
    constant = next(m for m in models if m['tree'] == 'constant')
    r = client.get('/api/mistakes', params={'run': run, 'model_id': constant['id']})
    assert r.status_code == 200, r.text
    assert not r.json()['mistakes'] and 'fallback' in r.json()['message']
    assert not calls
    mid = next(m['id'] for m in models if m['tree'] == 'shallow')
    check_model(client, calls, tmp_path, run, mid, 'pixels')
