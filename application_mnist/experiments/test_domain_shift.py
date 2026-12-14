import json
import numpy as np
import pytest
from application_mnist.data.pipeline import BinaryTask, save_prepared
from application_mnist.experiments.domain_shift import domain_shift_data, domain_shift_conditions, domain_sweep_plan, run_domain_sweep
from application_mnist.experiments.ars_suite import prepare_condition, prepare_suite, load_asset
from application_mnist.experiments.run_groups import ensure_group, members, complete_member, group_rows
from application_mnist.experiments.test_rule_failure import fake_mnist
from application_mnist.experiments.test_shortcut_concepts import SETTINGS

@pytest.mark.parametrize('kind,options',[
    ('parity',dict(train_digits=(0,1,2,3),evaluation_digits=(2,3,4,5,6,7,8,9))),
    ('digit',dict(exclude_train_digits=(8,9))),('pair',dict())])
def test_domain_split_and_prevalence(kind,options):
    raw=fake_mnist(); task=BinaryTask(kind=kind,positive_digit=3 if kind!='parity' else None,negative_digit=8 if kind=='pair' else None)
    opts=dict(task=task,train_limit=60,val_limit=24,test_limit=20,train_positive_fraction=.5,evaluation_positive_fraction=.2,**options)
    data=domain_shift_data(raw,**opts); again=domain_shift_data(raw,**opts)
    assert not np.intersect1d(data['train_source_indices'],data['val_source_indices']).size
    for s in ('train','val','test'):
        idx=data[f'{s}_source_indices']; original='test' if s=='test' else 'train'
        assert len(np.unique(idx))==len(idx)
        assert np.array_equal(data[f'{s}_images'],raw[f'{original}_images'][idx])
        digits=raw[f'{original}_labels'][idx]
        expected=digits%2 if kind=='parity' else digits==3
        assert np.array_equal(expected,data[f'{s}_labels'])
        assert np.array_equal(idx,again[f'{s}_source_indices'])
        y=data[f'{s}_labels']; target=.5 if s=='train' else .2
        assert abs(y.sum()-target*len(y))<=1
    if kind=='digit': assert not np.isin(data['train_digit_labels'],[8,9]).any()
    if kind=='parity': assert 0 < data['metadata']['scenario_details']['realized']['test']['unseen_fraction'] < 1

def test_natural_prevalence_and_separate_eval_support():
    raw=fake_mnist(); task=BinaryTask(kind='digit',positive_digit=3)
    data=domain_shift_data(raw,task=task,exclude_train_digits=(3,8,9),val_digits=(3,8),
        test_digits=tuple(range(10)),train_limit=100,val_limit=20,test_limit=100,
        train_positive_fraction=.5,val_positive_fraction=.5,test_positive_fraction=None)
    assert set(data['val_digit_labels'])=={3,8}
    assert set(data['test_digit_labels'])==set(range(10))
    assert data['test_labels'].mean()==.1
    assert 3 in data['train_digit_labels']
    assert not np.isin(data['train_digit_labels'],[8,9]).any()
    with pytest.raises(ValueError,match='both binary classes'):
        domain_shift_data(raw,task=task,train_digits=(1,2,4))

def test_ars_preparation_domain_all_representations(tmp_path):
    raw=fake_mnist(); task=BinaryTask(kind='digit',positive_digit=3)
    c=next(c for c in domain_shift_conditions() if c['name']=='digit_missing_negatives_balanced_to_natural')
    assert prepare_condition(raw,BinaryTask(kind='parity'),7,.2,c,10,100,40,.25) is None
    rows=prepare_suite(raw,tmp_path/'ars',tasks=[task],grids=[7],scenarios=[c],representations=['pixels','concepts','hybrid'],trees=[dict(name='t',max_depth=3,min_samples_leaf=2)],seeds=[10],train_limit=100,test_limit=40,val_fraction=.25,concept_settings=SETTINGS)
    assert rows.status.tolist()==['ok']*3,rows.to_string()
    for r in rows.itertuples():
        data,model,meta=load_asset(tmp_path/'ars',r.model_id)
        assert not np.intersect1d(data['ars_feedback_indices'],data['ars_query_indices']).size
        assert r.train_positive_fraction==.5 and r.test_positive_fraction==.1
        assert not np.intersect1d(data['train_source_indices'],data['val_source_indices']).size

def test_domain_sweep_publish_resume(tmp_path):
    import joblib
    from application_mnist.experiments.revision_generalization.runner import save_tables
    raw=fake_mnist(); group=ensure_group(tmp_path,'suite')
    task=BinaryTask(kind='digit',positive_digit=3)
    conditions=[c for c in domain_shift_conditions() if c['name'] in ('digit_missing_negatives_balanced','digit_missing_negatives_natural')]
    plan=domain_sweep_plan(tasks=[task],conditions=conditions,grids=[7],representations=['pixels','concepts'],trees=[dict(name='tree',max_depth=3,min_leaf=2)],seeds=[10],train_limit=80,val_limit=20,test_limit=40,concept_settings=SETTINGS)
    calls=[]
    def runner(data,out,**kw):
        calls.append(out); model=kw['saved_model']; mid='same_model_id'
        assets=out/'assets'/mid;assets.mkdir(parents=True,exist_ok=True)
        save_prepared(data,assets/'data.npz');joblib.dump(model,assets/'tree.joblib')
        (out/'settings.json').write_text(json.dumps(dict(scenario_storage='v1',representation=kw['representation'],scenario_details=data['metadata']['scenario_details'])))
        row=dict(model_id=mid,status='ok',n_mistakes=0,task=task.name,grid=7,tree='tree')
        for s in ('train','val','test'):
            y=data[f'{s}_labels']; pred=model.predict(data[f'{s}_features']);row[f'{s}_accuracy']=float(np.mean(pred==y));row[f'{s}_balanced_accuracy']=float(np.mean([np.mean(pred[y==c]==c) for c in (0,1)]))
        save_tables(out,[row],[],[])
    first=run_domain_sweep(raw,group,plan,runner=runner)
    assert first.status.tolist()==['ok']*4,first.to_string()
    assert len(calls)==4 and len(members(group))==4
    assert len({r['model_id'] for r in group_rows(group,'models.csv')})==4
    second=run_domain_sweep(raw,group,plan,runner=runner)
    assert second.status.tolist()==['ok']*4 and len(calls)==4
    def fail(*args,**kwargs): raise RuntimeError('simulated failed search')
    error=run_domain_sweep(raw,group,plan[:1],runner=fail,force=True)
    assert error.iloc[0].status=='error' and complete_member(group/'runs'/plan[0]['member'])

@pytest.mark.parametrize('kind,opts,targets',[('parity',dict(train_digits=(0,1,2,3)),(.25,.25)),
    ('digit',dict(exclude_train_digits=(8,9)),(.5,0.))])
def test_controlled_seen_unseen_mixture(kind,opts,targets):
    task=BinaryTask(kind=kind,positive_digit=3 if kind=='digit' else None)
    data=domain_shift_data(fake_mnist(),task=task,train_limit=60,val_limit=32,test_limit=32,
        train_positive_fraction=.5,evaluation_positive_fraction=.5,evaluation_unseen_fraction=targets,**opts)
    details=data['metadata']['scenario_details']
    for s in ('val','test'):
        for c,q in enumerate(targets):
            digits=data[f'{s}_digit_labels'][data[f'{s}_labels']==c]
            n_new=(~np.isin(digits,details['train_digits'])).sum()
            assert abs(n_new-q*len(digits))<=.5
        assert data[f'{s}_labels'].mean()==.5
