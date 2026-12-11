"""Saved concept experiment round trips, without MNIST or SDD dependencies."""
import json
from dataclasses import asdict
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from application_mnist.data.pipeline import save_prepared
from application_mnist.data.representations import transform_pixels
from application_mnist.concept_patterns.miner import PatternSettings
from application_mnist.decision_tree.training import TreeSettings, fit_tree
from application_mnist.frontend.server import app as backend


@pytest.mark.parametrize('mode', ['concepts', 'hybrid'])
def test_concept_run(monkeypatch, tmp_path, mode):
    run = 'concept_test'
    model_id = '3_vs_8_g7_t0.2_demo_0_s42'
    folder = tmp_path / run
    folder.mkdir()
    grid = np.zeros((8, 49), dtype=np.uint8)
    grid[4:, [0, 1]] = 1
    grid[4:, 2] = 0
    offset = 49 if mode == 'hybrid' else 0
    dictionary = {'settings': asdict(PatternSettings(grid_size=7, max_mismatches=1)),
                  'patterns': [{'literals': [[0, 1], [1, 1], [2, 0]]}]}
    data = {'metadata': {'task': {'kind':'pair','positive_digit':3,'negative_digit':8},
                         'feature_spec': {'grid_size':7,'threshold':0.2},
                         'representation': {'mode':mode,'dictionary':dictionary}},
            'feature_names': np.array(([f'ink_{i}' for i in range(49)] if offset else []) + ['concept_001'])}
    for split in ('train','val','test'):
        data[f'{split}_pixel_features'] = grid.copy()
        data[f'{split}_features'] = transform_pixels(grid, data)
        data[f'{split}_labels'] = grid[:,0].copy()
        data[f'{split}_images'] = np.zeros((8,28,28), dtype=np.uint8)
        data[f'{split}_source_indices'] = np.arange(8)
    data['val_labels'][0] = 1
    # In a hybrid tree, the learner may choose a pixel instead of a concept.
    tree = fit_tree(data, TreeSettings(max_depth=1, min_samples_leaf=1, seed=42))
    feature = int(tree.tree_.feature[0])
    save_prepared(data, folder/'prepared'/f'3_vs_8_g7_t0.2_{mode}.npz')
    (folder/'settings.json').write_text(json.dumps({'representation':mode,'seed':42,'trees':[{'max_depth':1}]}))
    pd.DataFrame([{'model_id':model_id,'task':'3_vs_8','grid':7,'threshold':0.2,'tree':'demo','status':'ok','val_accuracy':0.875}]).to_csv(folder/'models.csv',index=False)
    pd.DataFrame([{'model_id':model_id,'mistake_index':0,'status':'ok','feedback_split':'val','source_index':0,'predicted_label':0,'desired_label':1,'distinct_revisions':1,'nearest_distance':1,'enumeration_complete':True}]).to_csv(folder/'mistakes.csv',index=False)
    pd.DataFrame([{'model_id':model_id,'mistake_index':0,'candidate_index':0,'desired_label':1,'source_reason':json.dumps([[feature,True]]),'weakened_reason':'[]','removed_literals':json.dumps([[feature,True]]),'source_count':1}]).to_csv(folder/'revisions.csv',index=False)
    monkeypatch.setattr(backend,'OUTPUTS',tmp_path)
    caches = [backend.table,backend.settings,backend.prepared_data,backend.fitted_tree]
    for c in caches: c.cache_clear()
    try:
        client = TestClient(backend.app)
        params = {'run':run,'model_id':model_id,'mistake_index':0}
        result = client.get('/api/example',params=params)
        assert result.status_code == 200, result.text
        ex = result.json()
        assert ex['representation'] == mode
        assert ex['booleanPixels'] == grid[0].tolist()
        assert ex['definitions'][offset]['cells'] == [[0,True],[1,True],[2,False]]
        assert ex['definitions'][offset]['maxMismatches'] == 1
        assert ex['candidates'][0]['removed'][0]['index'] == feature
        assert backend.describe_term([(offset,False)],data)[0]['requiresInk'] is False
        result = client.get('/api/family',params={**params,'candidate_index':0})
        assert result.status_code == 200,result.text
        family = result.json()
        assert family['realOriginalCount'] == 4 and family['realNewlyAllowedCount'] == 4
        assert family['syntheticOriginal'] == [] and family['counterfactual'] == []
        assert len(family['realOriginal'][0]['booleanPixels']) == 49
        result = client.get('/api/atlas',params=params)
        assert result.status_code == 200,result.text
        assert result.json()['featureRows'][offset]['targetSupport'] == 1
        groups = result.json()['classes']
        assert groups[0]['reasons'] == []
        assert groups[1]['reasons'] == [[{'index': feature, 'requiresInk': True}]]
        assert max(groups[1]['maps']['all']) == 1
        assert len(groups[1]['empiricalInk']) == 49
        # Save a negative-class PI on the same feature. Its spatial footprint
        # is identical, but its literal and class must remain distinct.
        rows = pd.read_csv(folder/'revisions.csv')
        opposite = rows.iloc[0].copy()
        opposite['mistake_index'] = 1
        opposite['desired_label'] = 0
        opposite['source_reason'] = json.dumps([[feature, False]])
        opposite['removed_literals'] = json.dumps([[feature, False]])
        pd.concat([rows, opposite.to_frame().T], ignore_index=True).to_csv(folder/'revisions.csv',index=False)
        backend.table.cache_clear()
        result = client.get('/api/atlas',params=params)
        assert result.status_code == 200, result.text
        negative, positive = result.json()['classes']
        assert negative['label'] == 0 and negative['name'] == '8'
        assert positive['label'] == 1 and positive['name'] == '3'
        assert negative['reasons'] == [[{'index': feature, 'requiresInk': False}]]
        assert positive['reasons'] == [[{'index': feature, 'requiresInk': True}]]
        assert negative['maps']['all'] == positive['maps']['all']
        assert max(negative['maps']['inactive']) == 1
        assert max(negative['maps']['active']) == 0
        assert max(positive['maps']['active']) == 1
        assert max(positive['maps']['inactive']) == 0

        result = client.get('/api/revision-export',params={**params,'candidate_index':0})
        assert result.status_code == 200,result.text
        assert result.json()['representation']['mode'] == mode
    finally:
        for c in caches: c.cache_clear()
