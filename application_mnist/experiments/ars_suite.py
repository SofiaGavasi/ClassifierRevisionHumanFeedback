"""Phase 1: prepare fitted Boolean trees and exact datasets. No reason search or ARS.

Runs are stored below revision_generalization/outputs/<suite>/assets, using the
existing data.npz/tree.joblib layout. Each configuration has a content-derived ID.
"""
from dataclasses import asdict
from itertools import product
import hashlib, json, os, platform
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import sklearn
from application_mnist.data.pipeline import BinaryTask, prepare_dataset, save_prepared, load_prepared
from application_mnist.data.features import FeatureSpec, encode_boolean
from application_mnist.data.representations import prepare_representation, apply_representation, features_touching_pixels, shortcut_feature_indices, flip_shortcut_rule
from application_mnist.decision_tree.training import TreeSettings, fit_tree
from application_mnist.experiments.shortcut_sweep import shortcut_variant, logical_conditions, as_suite_condition
from application_mnist.experiments.rule_failure import unseen_digits_data
from application_mnist.experiments.domain_shift import domain_shift_data, domain_shift_conditions


def output_root(repo):
    return Path(repo)/'application_mnist/experiments/revision_generalization/outputs'


def stable_id(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,default=str).encode()).hexdigest()[:20]


def file_hash(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()


def write_json(path, obj):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp'); tmp.write_text(json.dumps(obj,indent=2,default=str)+'\n'); os.replace(tmp,path)


def _shift(images, dy, dx):
    out=np.zeros_like(images); h,w=images.shape[1:]
    sy=slice(max(0,-dy),min(h,h-dy)); sx=slice(max(0,-dx),min(w,w-dx))
    out[:,slice(max(0,dy),min(h,h+dy)),slice(max(0,dx),min(w,w+dx))]=images[:,sy,sx]
    return out


def prepare_condition(raw, task, grid, threshold, scenario, seed, train_limit, test_limit, val_fraction):
    name=scenario['name']; kind=scenario['kind']; spec=FeatureSpec(grid_size=grid,threshold=threshold)
    if scenario.get('task_kinds') and task.kind not in scenario['task_kinds']: return None
    if kind=='domain_shift':
        opts={k:v for k,v in scenario.items() if k not in ('kind','task_kinds','name')}
        data=domain_shift_data(raw, task=task, grid=grid, threshold=threshold, seed=seed,
            train_limit=int(train_limit*(1-val_fraction)), val_limit=int(train_limit*val_fraction),
            test_limit=test_limit, name=name, **opts)
    elif kind=='unseen_digits':
        if task.kind!='parity' or task.digits or task.positive_parity!='odd': return None
        data=unseen_digits_data(raw,train_digits=scenario.get('train_digits',(0,1,2,3)),grid=grid,threshold=threshold,
                               train_limit=int(train_limit*(1-val_fraction)),val_limit=int(train_limit*val_fraction),test_limit=test_limit,seed=seed)
    elif kind=='shortcut':
        opts={k:v for k,v in scenario.items() if k not in ('name','kind')}
        opts.setdefault('include_shortcut_concept', True)
        data=shortcut_variant(raw,task=task,grid=grid,threshold=threshold,train_limit=train_limit,test_limit=test_limit,val_fraction=val_fraction,seed=seed,**opts)
    elif kind in ('normal','translation'):
        data=prepare_dataset(raw,task=task,features=spec,train_limit=train_limit,test_limit=test_limit,val_fraction=val_fraction,seed=seed)
        if kind=='translation':
            dy,dx=scenario.get('dy',2),scenario.get('dx',2)
            if abs(dy)>=28 or abs(dx)>=28: raise ValueError('Translation exceeds image')
            for split in ('val','test'):
                data[f'{split}_clean_images']=data[f'{split}_images'].copy()
                data[f'{split}_clean_features']=data[f'{split}_features'].copy()
                data[f'{split}_images']=_shift(data[f'{split}_images'],dy,dx)
                data[f'{split}_features']=encode_boolean(data[f'{split}_images'],spec).astype(np.uint8)
    else: raise ValueError(f'Unknown condition {kind}')
    data['metadata']['ars_condition']=scenario
    data['metadata']['scenario']=name
    return data


def default_conditions():
    return [dict(name='normal',kind='normal'),dict(name='shift_2px',kind='translation',dy=2,dx=2),
            dict(name='shift_4px',kind='translation',dy=-4,dx=3),dict(name='unseen_digits',kind='unseen_digits'),
            dict(name='shortcut_reversed',kind='shortcut',train_correlation=.97,evaluation_correlation=.05),
            dict(name='shortcut_weak',kind='shortcut',train_correlation=.8,evaluation_correlation=.2),
            dict(name='shortcut_stable',kind='shortcut',train_correlation=.97,evaluation_correlation=.97),
            dict(name='shortcut_bar',kind='shortcut',marker_shape='horizontal_pair',train_correlation=.97,evaluation_correlation=.05)] + [as_suite_condition(c) for c in logical_conditions()] + domain_shift_conditions()


def save_tree_asset(data, asset, row, options):
    """Fit and persist one model in the common prepared-suite format.

    Callers prepare the feature representation and validation partition first.
    Existing assets are verified and reused, never silently overwritten.
    """
    asset=Path(asset); asset.mkdir(parents=True,exist_ok=True)
    row=dict(row)
    meta=asset/'manifest.json'
    if meta.exists():
        saved=json.loads(meta.read_text()); verify_asset(asset,saved); row=saved['row']
    else:
        model=fit_tree(data,TreeSettings(**options))
        save_prepared(data,asset/'data.npz'); joblib.dump(model,asset/'tree.joblib')
        for split in ('train','val','test'):
            np.save(asset/f'{split}_predictions.npy',model.predict(data[f'{split}_features']).astype(np.uint8),allow_pickle=False)
        marker=data['metadata'].get('scenario_details',{}).get('marker_feature_indices',[])
        touched=features_touching_pixels(data,marker)
        direct=shortcut_feature_indices(data)
        row.update(status='ok',message='',actual_depth=model.get_depth(),leaves=model.get_n_leaves(),n_features=len(data['feature_names']),
                   train_accuracy=float(np.mean(model.predict(data['train_features'])==data['train_labels'])),
                   cue_feature_importance=float(model.feature_importances_[touched].sum()) if touched else None,
                   direct_cue_importance=float(model.feature_importances_[direct].sum()) if direct else None,
                   direct_cue_features=len(direct),
                   shortcut_rule=data['metadata'].get('scenario_details',{}).get('shortcut_rule'),
                   root_uses_direct_cue=bool(int(model.tree_.feature[0]) in direct),
                   train_cue_flip_rate=float(np.mean(model.predict(data['train_features']) != model.predict(flip_shortcut_rule(data,'train')))) if marker else None,
                   realized_train_correlation=float(np.mean(data['train_marker']==data['train_labels'])) if marker else None,
                   feedback_size=len(data['ars_feedback_indices']),pool_size=len(data['ars_query_indices']),
                   **{f'{s}_size':len(data[f'{s}_labels']) for s in ('train','val','test')},
                   **{f'{s}_positive_fraction':float(data[f'{s}_labels'].mean()) for s in ('train','val','test')},
                   **{f'{s}_unseen_fraction':float(np.mean(~np.isin(data[f'{s}_digit_labels'],data['metadata'].get('scenario_details',{}).get('train_digits',data['train_digit_labels'])))) for s in ('val','test')},
                   **{f'{s}_observed_unseen_fraction':float(np.mean(~np.isin(data[f'{s}_digit_labels'],data['train_digit_labels']))) for s in ('val','test')})
        files=['data.npz','tree.joblib']+[f'{s}_predictions.npy' for s in ('train','val','test')]
        write_json(meta,dict(row=row,tree_settings=options,hashes={f:file_hash(asset/f) for f in files}))
    return row


def prepare_suite(raw, out, *, tasks, grids, scenarios, representations, trees, seeds,
                  threshold=.2,train_limit=4000,test_limit=1000,val_fraction=.3,
                  concept_settings=None, feedback_fraction=.25):
    """Fixed validation partition: feedback-search rows and query rows are disjoint.
    No test accuracy, candidate search or selection is performed in this phase.
    """
    if not 0<feedback_fraction<1: raise ValueError('feedback_fraction must be in (0,1)')
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    raw_digest=hashlib.sha256()
    for key in sorted(raw): raw_digest.update(np.ascontiguousarray(raw[key]).tobytes())
    config=dict(schema='ars_suite_v1', shortcut_concept_policy='logical_components_v2',tasks=[asdict(t) for t in tasks],grids=list(grids),scenarios=scenarios,
                representations=list(representations),trees=trees,seeds=list(seeds),threshold=threshold,train_limit=train_limit,
                test_limit=test_limit,val_fraction=val_fraction,concept_settings=concept_settings or {},feedback_fraction=feedback_fraction,
                raw_sha256=raw_digest.hexdigest(), sklearn=sklearn.__version__,numpy=np.__version__,python=platform.python_version())
    manifest=out/'settings.json'; config=json.loads(json.dumps(config))
    if manifest.exists() and json.loads(manifest.read_text())!=config: raise ValueError('Suite settings differ; choose a new output directory')
    write_json(manifest,config)
    rows=[]
    for task,grid,scenario,seed in product(tasks,grids,scenarios,seeds):
        base=dict(task=task.name,task_spec=asdict(task),grid=grid,condition=scenario['name'],scenario_kind=scenario['kind'],data_seed=seed)
        did=stable_id(base)
        try: pixels=prepare_condition(raw,task,grid,threshold,scenario,seed,train_limit,test_limit,val_fraction)
        except Exception as e:
            rows.append(dict(**base,status='data_error',message=repr(e))); continue
        if pixels is None:
            rows.append(dict(**base,status='not_applicable',message='Condition not applicable to this task')); continue
        val_order=np.random.default_rng(seed+901).permutation(len(pixels['val_labels']))
        if len(val_order)<2: raise ValueError('Need at least two validation rows')
        n=max(1,min(len(val_order)-1,round(feedback_fraction*len(val_order))))
        pixels['ars_feedback_indices']=np.sort(val_order[:n]); pixels['ars_query_indices']=np.sort(val_order[n:])
        dictionary=None
        for rep in representations:
            try:
                if rep=='pixels': data=pixels
                else:
                    directory=out/'concept_patterns'/did
                    if dictionary is None:
                        data=prepare_representation(pixels,rep,directory,concept_settings)
                        dictionary=directory/'concepts.json'
                    else: data=apply_representation(pixels,dictionary,rep)
            except Exception as e:
                rows.append(dict(**base,representation=rep,status='representation_error',message=repr(e))); continue
            for settings in trees:
                options=dict(settings); name=options.pop('name','tree'); options.setdefault('seed',seed)
                mid=stable_id(dict(base=base,representation=rep,tree=options,name=name))
                asset=out/'assets'/mid; asset.mkdir(parents=True,exist_ok=True)
                row=dict(**base,model_id=mid,representation=rep,tree=name,tree_seed=options['seed'],requested_depth=options.get('max_depth'),min_leaf=options.get('min_samples_leaf',5))
                try:
                    row=save_tree_asset(data,asset,row,options)
                except Exception as e: row.update(status='model_error',message=repr(e))
                rows.append(row)
        pd.DataFrame(rows).to_csv(out/'models.csv',index=False)
    table=pd.DataFrame(rows); table.to_csv(out/'models.csv',index=False); return table


def verify_asset(asset, manifest):
    for name,digest in manifest['hashes'].items():
        if file_hash(asset/name)!=digest: raise ValueError(f'Asset checksum mismatch: {asset/name}')


def load_asset(out, model_id):
    asset=Path(out)/'assets'/str(model_id)
    manifest=json.loads((asset/'manifest.json').read_text()); verify_asset(asset,manifest)
    data=load_prepared(asset/'data.npz'); model=joblib.load(asset/'tree.joblib') # trusted local artifacts only
    for split in ('train','val','test'):
        if not np.array_equal(model.predict(data[f'{split}_features']),np.load(asset/f'{split}_predictions.npy',allow_pickle=False)):
            raise ValueError('Fitted model differs from saved predictions')
    if np.intersect1d(data['ars_feedback_indices'],data['ars_query_indices']).size: raise ValueError('Feedback/query overlap')
    return data,model,manifest['row']
