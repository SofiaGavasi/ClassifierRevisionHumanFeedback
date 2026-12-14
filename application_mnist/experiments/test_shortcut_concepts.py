"""Regression tests for controlled visual shortcuts in all feature representations."""
import json
import numpy as np
import pytest
from application_mnist.data.pipeline import BinaryTask, save_prepared, load_prepared
from application_mnist.data.representations import (prepare_representation, apply_representation,
    encode_for_dataset, flip_pixel_features, shortcut_feature_indices)
from application_mnist.decision_tree.training import fit_tree, TreeSettings
from application_mnist.experiments.rule_failure import shortcut_data
from application_mnist.experiments.shortcut_sweep import shortcut_variant, make_condition_data, pilot_conditions
from application_mnist.experiments.ars_suite import prepare_condition, prepare_suite, load_asset
from application_mnist.concept_patterns.miner import load_patterns, pattern_mismatch_budget

SETTINGS = dict(min_literals=3, max_literals=4, max_mismatches=1, min_support=.1,
                max_patterns=3, max_candidates=300, beam_width=30)


def raw_images():
    # No digit-related signal: only the planted marker can explain classification.
    # Fixed background gives ordinary patterns for the miner to discover as well.
    raw={}
    for split, n in [('train', 80), ('test', 40)]:
        y=np.tile(np.arange(10,dtype=np.uint8),n)
        imgs=np.zeros((len(y),28,28),dtype=np.uint8)
        imgs[:,8:20,8:20]=255
        raw[f'{split}_images']=imgs; raw[f'{split}_labels']=y
    return raw


@pytest.mark.parametrize('grid,shape', [(7,'single'),(7,'horizontal_pair'),(14,'diagonal_pair')])
def test_exact_marker_with_fuzzy_mined_concepts(tmp_path, grid, shape):
    data=shortcut_variant(raw_images(),grid=grid,marker_shape=shape,train_correlation=1.,evaluation_correlation=0.,
                          train_limit=120,test_limit=60)
    converted=prepare_representation(data,'concepts',tmp_path,SETTINGS)
    path=tmp_path/'concepts.json'
    hybrid=apply_representation(data,path,'hybrid')
    settings,patterns,_=load_patterns(path)
    exact=[p for p in patterns if p.origin=='synthetic_shortcut']
    assert len(exact)==1 and pattern_mismatch_budget(exact[0],settings)==0
    assert settings.max_mismatches==1
    assert len(exact[0].literals)==len(data['metadata']['scenario_details']['marker_feature_indices'])
    for d in (converted, hybrid):
        idx=shortcut_feature_indices(d)
        assert len(idx)>=1
        for split in ('train','val','test'):
            assert np.all(d[f'{split}_features'][:,idx]==d[f'{split}_marker'][:,None])
            assert np.array_equal(encode_for_dataset(d[f'{split}_images'],d),d[f'{split}_features'])
            assert np.array_equal(encode_for_dataset(d[f'{split}_clean_images'],d),d[f'{split}_clean_features'])
            flip=flip_pixel_features(d,split,data['metadata']['scenario_details']['marker_feature_indices'])
            assert np.all(flip[:,idx]==1-d[f'{split}_marker'][:,None])
        model=fit_tree(d,TreeSettings(max_depth=1,min_samples_leaf=2))
        assert np.mean(model.predict(d['train_features'])==d['train_labels'])==1.
        assert np.mean(model.predict(d['test_features'])==d['test_labels'])==0.
        assert np.mean(model.predict(d['val_features'])!=model.predict(flip_pixel_features(d,'val',data['metadata']['scenario_details']['marker_feature_indices'])))==1.
        save_prepared(d,tmp_path/'data.npz'); saved=load_prepared(tmp_path/'data.npz')
        assert np.array_equal(encode_for_dataset(saved['val_images'],saved),d['val_features'])


def test_07_08_09_share_cue_and_opt_out(tmp_path):
    raw=raw_images(); task=BinaryTask(kind='pair',positive_digit=3,negative_digit=8)
    datasets=[shortcut_data(raw,train_limit=100,test_limit=40),
              make_condition_data(raw,pilot_conditions()[2],train_limit=100,test_limit=40),
              prepare_condition(raw,task,7,.2,dict(name='shortcut',kind='shortcut'),10,100,40,.2)]
    for i,d in enumerate(datasets):
        converted=prepare_representation(d,'concepts',tmp_path/str(i),SETTINGS)
        assert len(shortcut_feature_indices(converted))==1
        assert np.all(converted['train_features'][:,shortcut_feature_indices(converted)[0]]==d['train_marker'])
    disabled=shortcut_variant(raw,train_limit=100,test_limit=40,include_shortcut_concept=False)
    d=prepare_representation(disabled,'concepts',tmp_path/'off',SETTINGS)
    assert not shortcut_feature_indices(d)
    assert all(p.get('origin')!='synthetic_shortcut' for p in d['metadata']['representation']['dictionary']['patterns'])
    with pytest.raises(ValueError,match='lacks the required exact shortcut concept'):
        apply_representation(shortcut_variant(raw,train_limit=100,test_limit=40),tmp_path/'off'/'concepts.json','concepts')


def test_suite_cue_metadata_and_diagnostics(tmp_path):
    rows=prepare_suite(raw_images(),tmp_path,tasks=[BinaryTask(kind='pair',positive_digit=3,negative_digit=8)],
        grids=[7],scenarios=[dict(name='reverse',kind='shortcut',train_correlation=1.,evaluation_correlation=0.)],
        representations=['pixels','concepts','hybrid'],trees=[dict(name='stump',max_depth=1,min_samples_leaf=2)],
        seeds=[10],train_limit=120,test_limit=60,concept_settings=SETTINGS)
    assert list(rows.status)==['ok']*3, rows.to_string()
    assert (rows.direct_cue_features>=1).all()
    assert (rows.train_cue_flip_rate==1.).all()
    for mid in rows.model_id: load_asset(tmp_path,mid)


def test_exact_marker_available_when_miner_finds_nothing(tmp_path):
    raw=raw_images()
    raw['train_images'][:]=0; raw['test_images'][:]=0
    data=shortcut_data(raw,train_limit=100,test_limit=40,train_correlation=1.,evaluation_correlation=0.)
    d=prepare_representation(data,'concepts',tmp_path,dict(SETTINGS,max_mismatches=0))
    assert d['train_features'].shape[1]==1
    assert np.array_equal(d['train_features'][:,0],d['train_marker'])
