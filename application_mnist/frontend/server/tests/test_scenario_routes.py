"""One actual saved scenario round-trip: CSV, NPZ, joblib, routes, atlas."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from sklearn.tree import DecisionTreeClassifier

from application_mnist.data.pipeline import save_prepared
from application_mnist.frontend.server import app as backend


def test_saved_scenario_assets_round_trip(monkeypatch, tmp_path):
    run='rule_failure_fake'
    model_id='shortcut_marker_fake_g7_tree_0_s10'
    folder=tmp_path/run
    assets=folder/'assets'/model_id
    assets.mkdir(parents=True)
    X=np.zeros((10,49),dtype=np.uint8)
    X[5:,0]=1
    y=X[:,0].copy()
    model=DecisionTreeClassifier(max_depth=1,random_state=10).fit(X,y)
    val=np.zeros((2,49),dtype=np.uint8)
    val[1,0]=1
    data={
        'metadata':{'task':{'kind':'pair','positive_digit':3,'negative_digit':8},
                    'feature_spec':{'grid_size':7,'threshold':0.2},
                    'scenario':'shortcut_marker',
                    'scenario_details':{'description':'fake corner-marker case'}},
        'feature_names':np.array([f'ink_r{r}_c{c}' for r in range(7) for c in range(7)]),
        'train_features':X,'train_labels':y,'train_images':np.zeros((10,28,28),dtype=np.uint8),
        'train_clean_features':X.copy(),
        'val_features':val,'val_labels':np.array([1,1],dtype=np.uint8),
        'val_images':np.zeros((2,28,28),dtype=np.uint8),
        'val_source_indices':np.array([2,4],dtype=np.int32),
        'test_features':val,'test_labels':np.array([1,1],dtype=np.uint8),
        'test_images':np.zeros((2,28,28),dtype=np.uint8),
    }
    save_prepared(data,assets/'data.npz')
    joblib.dump(model,assets/'tree.joblib')
    (folder/'settings.json').write_text(json.dumps({'scenario_storage':'v1',
        'scenario':'shortcut_marker','scenario_details':{'description':'fake corner-marker case'}}))
    pd.DataFrame([{'model_id':model_id,'task':'3_vs_8','grid':7,'threshold':0.2,
                   'tree':'tree','status':'ok','val_accuracy':0.5}]).to_csv(folder/'models.csv',index=False)
    pd.DataFrame([{'model_id':model_id,'mistake_index':0,'status':'ok',
                   'feedback_split':'val','source_index':2,'predicted_label':0,'desired_label':1,
                   'distinct_revisions':1,'nearest_distance':1,'enumeration_complete':True}]).to_csv(folder/'mistakes.csv',index=False)
    pd.DataFrame([{'model_id':model_id,'mistake_index':0,'candidate_index':0,
                   'desired_label':1,'source_reason':'[[0,true]]','weakened_reason':'[]',
                   'removed_literals':'[[0,true]]','source_count':1,'evaluation_split':'val'}]).to_csv(folder/'revisions.csv',index=False)
    monkeypatch.setattr(backend,'OUTPUTS',tmp_path)
    backend.table.cache_clear();backend.settings.cache_clear()
    backend.prepared_data.cache_clear();backend.fitted_tree.cache_clear()
    try:
        client=TestClient(backend.app)
        assert run in client.get('/api/runs').json()['runs']
        params={'run':run,'model_id':model_id,'mistake_index':0}
        ex=client.get('/api/example',params=params)
        assert ex.status_code==200,ex.text
        assert ex.json()['scenario']=='shortcut_marker'
        atlas=client.get('/api/atlas',params=params)
        assert atlas.status_code==200,atlas.text
        assert atlas.json()['cleanTargetInk'] is not None
        assert atlas.json()['discoveredUniqueSourceReasons']==1
        family=client.get('/api/family',params={**params,'candidate_index':0})
        assert family.status_code==200,family.text
    finally:
        backend.table.cache_clear();backend.settings.cache_clear()
        backend.prepared_data.cache_clear();backend.fitted_tree.cache_clear()
