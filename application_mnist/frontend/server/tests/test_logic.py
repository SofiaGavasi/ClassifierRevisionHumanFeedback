import numpy as np
from fastapi.testclient import TestClient
from application_mnist.frontend.server.app import app
from application_mnist.frontend.server.logic import (
    parse_term, matches, weaken, overlap_rank, completions, revised_predict, choose_diverse, verify_candidate
)


def test_weakening_and_spatial_rank():
    x = np.array([1, 0, 1, 0], dtype=np.uint8)
    source = parse_term('[[0, true], [1, true], [2, true]]')
    kept, removed = weaken(source, x)
    assert kept == ((0, True), (2, True))
    assert removed == ((1, True),)
    candidate = {'index': 3, 'source': source, 'kept': kept, 'removed': removed}
    verify_candidate(candidate, x)
    assert matches(x[None, :], kept).tolist() == [True]
    ranked = overlap_rank([candidate, {'index': 1, 'removed': ((0, False),)}], [1])
    assert [c['index'] for c in ranked] == [3, 1]
    assert ranked[0]['matched'] == 1
    assert ranked[1]['matched'] == 0


def test_synthetic_rule_families():
    x = np.array([[0, 0, 1], [1, 0, 0], [1, 1, 0]], dtype=np.uint8)
    source = ((0, True), (1, True))
    kept = ((0, True),)
    removed = ((1, True),)
    before, after = completions(x, source, kept, removed, count=3)
    assert len(before) == len(after) == 3
    assert all(v[0] == 1 and v[1] == 1 for v in before)
    assert all(v[0] == 1 and v[1] == 0 for v in after)
    assert choose_diverse(x, np.array([True, True, True]), count=2) == [0, 1] or len(choose_diverse(x, np.ones(3,bool),count=2)) == 2
    old = np.array([0, 0, 1])
    assert revised_predict(old, x, 1, kept).tolist() == [0, 1, 1]


def test_routes_work_without_mnist():
    client = TestClient(app)
    assert client.get('/api/health').json()['ok'] is True
    assert client.get('/api/models', params={'run': '../bad'}).status_code == 400
