"""Logical shortcuts across all experiment entry points and representations."""
import numpy as np
import pytest
from application_mnist.data.shortcut_rules import RULE_ARITY, evaluate_rule, truth_table, sample_cues
from application_mnist.data.representations import (prepare_representation, apply_representation,
    encode_for_dataset, flip_shortcut_rule, shortcut_feature_indices)
from application_mnist.data.pipeline import BinaryTask
from application_mnist.decision_tree.training import fit_tree, TreeSettings
from application_mnist.experiments.shortcut_sweep import (shortcut_variant, logical_conditions,
    make_condition_data, as_suite_condition)
from application_mnist.experiments.rule_failure import shortcut_data
from application_mnist.experiments.ars_suite import prepare_condition, prepare_suite
from application_mnist.experiments.test_shortcut_concepts import raw_images, SETTINGS

@pytest.mark.parametrize('rule', list(RULE_ARITY))
def test_truth_table_sampling_and_physical_matching(rule):
    raw=raw_images()
    kw=dict(shortcut_rule=rule,train_correlation=1.,evaluation_correlation=0.,
            train_limit=140,test_limit=70,train_noise=.01,evaluation_noise=.02)
    a=shortcut_variant(raw,grid=7,**kw); b=shortcut_variant(raw,grid=14,**kw)
    for split in ('train','val','test'):
        assert np.array_equal(a[f'{split}_images'],b[f'{split}_images'])
        assert np.array_equal(a[f'{split}_source_indices'],b[f'{split}_source_indices'])
        for d in (a,b):
            X=d[f'{split}_features']; groups=d['metadata']['scenario_details']['cue_feature_groups']
            bits=np.column_stack([X[:,g].all(axis=1) for g in groups]).astype(np.uint8)
            assert np.array_equal(bits,d[f'{split}_cue_bits'])
            y=d[f'{split}_labels']; target=y if split=='train' else 1-y
            assert np.array_equal(evaluate_rule(bits,rule),target)
            flipped=flip_shortcut_rule(d,split)
            flipped_bits=np.column_stack([flipped[:,g].all(axis=1) for g in groups]).astype(np.uint8)
            assert np.array_equal(evaluate_rule(flipped_bits,rule),1-target)
            untouched=sorted(set(range(X.shape[1]))-set(sum(groups,[])))
            assert np.array_equal(X[:,untouched],flipped[:,untouched])
    if rule!='single': assert len(np.unique(a['train_cue_bits'],axis=0))>2

@pytest.mark.parametrize('rule',['and','xor','majority','multiplexer'])
def test_exact_components_and_learnability(tmp_path,rule):
    raw=raw_images(); raw['train_images'][:]=0; raw['test_images'][:]=0
    data=shortcut_variant(raw,shortcut_rule=rule,train_correlation=1.,evaluation_correlation=0.,train_limit=160,test_limit=80)
    concepts=prepare_representation(data,'concepts',tmp_path,SETTINGS)
    hybrid=apply_representation(data,tmp_path/'concepts.json','hybrid')
    for d in (concepts,hybrid):
        rep=d['metadata']['representation']; patterns=rep['dictionary']['patterns']; offset=49 if rep['mode']=='hybrid' else 0
        exact=[offset+i for i,p in enumerate(patterns) if p.get('origin')=='synthetic_shortcut']
        assert len(exact)==RULE_ARITY[rule]
        for split in ('train','val','test'):
            assert np.array_equal(d[f'{split}_features'][:,exact],data[f'{split}_cue_bits'])
            assert np.array_equal(encode_for_dataset(d[f'{split}_images'],d),d[f'{split}_features'])
            assert np.array_equal(evaluate_rule(flip_shortcut_rule(d,split)[:,exact],rule),1-data[f'{split}_marker'])
        model=fit_tree(d,TreeSettings(max_depth=5,min_samples_leaf=1,seed=10))
        assert np.mean(model.predict(d['train_features'])==d['train_labels'])==1.
        assert np.mean(model.predict(d['test_features'])==d['test_labels'])==0.


def test_asymmetric_and_entry_points(tmp_path):
    y=np.tile([0,1],100)
    bits,target=sample_cues(y,'or',.5,10,(1.,0.))
    assert np.all(target==0) and np.all(bits==0)
    raw=raw_images(); task=BinaryTask(kind='pair',positive_digit=3,negative_digit=8)
    condition=next(c for c in logical_conditions() if c['name']=='reversed_xor')
    a=shortcut_data(raw,shortcut_rule='xor',evaluation_correlation=.05,train_limit=100,test_limit=40)
    b=make_condition_data(raw,condition,train_limit=100,test_limit=40)
    c=prepare_condition(raw,task,7,.2,as_suite_condition(condition),10,100,40,.2)
    for split in ('train','val','test'):
        assert np.array_equal(a[f'{split}_images'],b[f'{split}_images'])
        assert np.array_equal(b[f'{split}_images'],c[f'{split}_images'])
    rows=prepare_suite(raw,tmp_path,tasks=[task],grids=[7],scenarios=[as_suite_condition(condition)],
        representations=['pixels','concepts','hybrid'],trees=[dict(name='t',max_depth=4,min_samples_leaf=2)],
        seeds=[10],train_limit=100,test_limit=40,concept_settings=SETTINGS)
    assert list(rows.status)==['ok']*3,rows.to_string()
    assert (rows.shortcut_rule=='xor').all()
    assert (rows.direct_cue_features>=2).all()


def test_invalid_cue_footprints():
    with pytest.raises(ValueError,match='overlap'):
        shortcut_variant(raw_images(),shortcut_rule='xor',cue_cells=[(0,0),(0,0)])
    with pytest.raises(ValueError,match='requires'):
        shortcut_variant(raw_images(),shortcut_rule='xor',cue_cells=[(0,0)])
