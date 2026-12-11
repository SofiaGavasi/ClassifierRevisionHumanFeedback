"""Controlled incorrect-rule MNIST studies, compatible with the visual revision UI.

No outside labels enter reason search. Train/validation derive from original MNIST
train split and held-out test derives only from original MNIST test split.
Run from an experiments notebook; do not import SDD until revision search starts.
"""

import json
import time
from pathlib import Path

import joblib
import numpy as np

from application_mnist.data.features import FeatureSpec, encode_boolean
from application_mnist.data.pipeline import BinaryTask, prepare_dataset, save_prepared
from application_mnist.decision_tree.training import TreeSettings, fit_tree
from application_mnist.decision_tree.boolean_formula import tree_to_dnf
from application_mnist.experiments.revision_generalization.runner import (
    distinct_revisions, evaluate_revision, sample_mistakes, save_tables,
)


def balanced_sample(labels, limit, seed):
    """Return deterministic, class-balanced indices without duplicate rows."""
    labels = np.asarray(labels)
    if int(limit) < 2:
        raise ValueError('Need at least two observations')
    rng = np.random.default_rng(seed)
    options = [rng.permutation(np.flatnonzero(labels == c)) for c in (0, 1)]
    if any(len(part) == 0 for part in options):
        raise ValueError('Missing one parity class')
    per_class = min(int(limit)//2, *(len(part) for part in options))
    return np.sort(np.concatenate([part[:per_class] for part in options]))


def _limit_pool(pool, max_rows, seed):
    chosen = balanced_sample(pool['labels'], max_rows, seed)
    return {key: values[chosen] for key, values in pool.items()}


def _assemble(splits, spec, task, seed, scenario, details):
    data = {'feature_names': np.asarray(spec.feature_names(), dtype=str),
            'metadata': {'task': {'kind':task.kind,'positive_digit':task.positive_digit,
                                   'negative_digit':task.negative_digit,
                                   'positive_parity':task.positive_parity, 'digits':task.digits},
                         'feature_spec': {'grid_size':spec.grid_size, 'threshold':spec.threshold},
                         'scenario': scenario, 'scenario_details': details, 'seed': int(seed),
                         'splits': {k: {'total':len(v['labels'])} for k,v in splits.items()}}}
    for name, split in splits.items():
        for key, values in split.items():
            data[f'{name}_{key}'] = values
        data[f'{name}_features'] = encode_boolean(split['images'], spec).astype(np.uint8)
    return data


def unseen_digits_data(raw, train_digits=(0,1,2,3), grid=7, threshold=0.2,
                       train_limit=1600, val_limit=300, test_limit=400, seed=10):
    """Training digits vs genuinely unseen digit identities, parity labels unchanged.

    All train and validation images originate in the MNIST *training* partition,
    but their digit identities are disjoint. The test set comes from MNIST test.
    """
    train_digits = tuple(sorted(set(int(i) for i in train_digits)))
    unseen = tuple(i for i in range(10) if i not in train_digits)
    if len(train_digits) < 2 or not (any(i%2 for i in train_digits) and any(i%2==0 for i in train_digits)):
        raise ValueError('Training digits must include odd and even digits')
    if not (any(i%2 for i in unseen) and any(i%2==0 for i in unseen)):
        raise ValueError('Unseen digits must include odd and even digits')
    task = BinaryTask(kind='parity', positive_parity='odd')
    train_task = BinaryTask(kind='parity', positive_parity='odd', digits=train_digits)
    heldout_task = BinaryTask(kind='parity', positive_parity='odd', digits=unseen)
    splits = {
        'train': _limit_pool(train_task.select(raw['train_images'],raw['train_labels']), train_limit, seed),
        'val': _limit_pool(heldout_task.select(raw['train_images'],raw['train_labels']), val_limit, seed+1),
        'test': _limit_pool(heldout_task.select(raw['test_images'],raw['test_labels']), test_limit, seed+2),
    }
    details = {'description':'Odd/even classifier trained on restricted digit identities; evaluated on unseen digits',
               'train_digits':list(train_digits), 'unseen_digits':list(unseen),
               'warning':'This is digit-identity distribution shift, not proof of a single faulty learned rule.'}
    return _assemble(splits, FeatureSpec(grid_size=grid, threshold=threshold), task, seed, 'unseen_digits', details)


def apply_marker(images, labels, grid, correlation, seed):
    """Insert a visible top-left marker whose value agrees with label at probability `correlation`.

    Each marker fully occupies Boolean cell (0,0), making its value exact after
    thresholding. Raw images are copied. Source MNIST is never modified.
    """
    if not 0 <= correlation <= 1:
        raise ValueError('correlation must be between 0 and 1')
    if 28 % grid:
        raise ValueError('grid must divide 28')
    rng = np.random.default_rng(seed)
    marker = np.where(rng.random(len(labels)) < correlation,
                      np.asarray(labels, dtype=np.uint8), 1-np.asarray(labels,dtype=np.uint8))
    result = np.asarray(images, dtype=np.uint8).copy()
    patch_width = 28 // grid
    result[:, :patch_width, :patch_width] = marker[:,None,None]*255
    return result, marker.astype(np.uint8)


def shortcut_data(raw, task=None, grid=7, threshold=0.2, train_limit=1600,
                  test_limit=400, val_fraction=0.2, train_correlation=0.97,
                  evaluation_correlation=0.10, seed=10):
    """Confounded train cue: label-correlated marker; validation/test break it.

    Train and validation come from disjoint originals before the patch is added.
    Ideal for testing corrections of a known non-semantic shortcut. A tree may
    still ignore the cue; the notebook reports its feature importance.
    """
    task = task or BinaryTask(kind='pair', positive_digit=3, negative_digit=8)
    spec = FeatureSpec(grid_size=grid, threshold=threshold)
    data = prepare_dataset(raw,task=task,features=spec,train_limit=train_limit,
                           test_limit=test_limit,val_fraction=val_fraction,seed=seed)
    data['metadata']['scenario'] = 'shortcut_marker'
    data['metadata']['scenario_details'] = {
        'description':'Label-correlated visible upper-left marker in training; inverted/decoupled at evaluation',
        'train_correlation':train_correlation, 'evaluation_correlation':evaluation_correlation,
        'marker_cell':[0,0],
        'warning':'Edited images contain a synthetic square marker, not untouched MNIST originals.'}
    for split in ('train','val','test'):
        original = data[f'{split}_images'].copy()
        data[f'{split}_clean_images'] = original
        data[f'{split}_clean_features'] = data[f'{split}_features'].copy()
        correlation = train_correlation if split=='train' else evaluation_correlation
        images, marker = apply_marker(original, data[f'{split}_labels'],grid,correlation,seed+{'train':3,'val':4,'test':5}[split])
        data[f'{split}_images'] = images
        data[f'{split}_features'] = encode_boolean(images,spec).astype(np.uint8)
        data[f'{split}_marker'] = marker
        assert np.array_equal(data[f'{split}_features'][:,0], marker)
    return data


def run_failure_experiment(data, output_dir, model_name='tree', max_depth=5, min_leaf=8,
                           mistakes_limit=12, max_models=6, max_reasons=30,
                           max_queries_per_model=300, max_sdd_elements=150000,
                           seed=10, representation="pixels", concept_settings=None,
                           concept_dictionary=None, saved_model=None):
    """Train a tree, save exact artifacts and enumerate revision candidates.

    Reuses the same CSV schema as revision_generalization, plus scenario assets.
    A model is written before reason search, so failures remain inspectable.
    Can resume interrupted experiments by rerunning; outputs are replaced.
    """
    from application_mnist.revision._rgr import require_rgr
    from application_mnist.revision.robdd import ROBDD
    from application_mnist.revision.reasons import min_disagreement_reasons

    require_rgr()
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    from application_mnist.data.representations import prepare_representation
    data = prepare_representation(data, representation, out / 'concept_patterns',
                                  concept_settings, concept_dictionary)
    representation = data['metadata'].get('representation', {}).get('mode', 'pixels')
    grid = int(data['metadata']['feature_spec']['grid_size'])
    threshold = float(data['metadata']['feature_spec']['threshold'])
    task = data['metadata']['task']
    task_name = BinaryTask(**task).name
    scenario = data['metadata']['scenario']
    model_id = f'{scenario}_{task_name}_g{grid}_{model_name}_0_s{seed}'
    asset = out / 'assets' / model_id
    asset.mkdir(parents=True,exist_ok=True)
    save_prepared(data,asset/'data.npz')
    model = saved_model if saved_model is not None else fit_tree(
        data, TreeSettings(max_depth=max_depth,min_samples_leaf=min_leaf,seed=seed))
    joblib.dump(model,asset/'tree.joblib')
    config = {'scenario_storage':'v1', 'scenario':scenario,'scenario_details':data['metadata']['scenario_details'],
              'representation':representation, 'model_id':model_id, 'seed':seed,'grid':grid,'threshold':threshold,
              'max_depth':max_depth,'min_leaf':min_leaf,
              'feedback_split':'val','evaluation_splits':['val','test'],
              'mistakes_per_tree':mistakes_limit, 'max_models':max_models,
              'max_reasons':max_reasons,'max_queries_per_model':max_queries_per_model,
              'warning':'Test metrics are hindsight evaluations. Do not select revisions using test outcomes.'}
    (out/'settings.json').write_text(json.dumps(config,indent=2)+'\n',encoding='utf-8')
    base = dict(model_id=model_id,task=task_name,grid=grid,threshold=threshold,
                tree=model_name,seed=seed)
    row = {**base,'requested_depth':max_depth,'min_leaf':min_leaf,'actual_depth':int(model.get_depth()),
           'leaves':int(model.get_n_leaves()),'status':'ok','message':'','seconds':0.0}
    preds={}
    for split in ('train','val','test'):
        labels = data[f'{split}_labels']
        preds[split]=model.predict(data[f'{split}_features']).astype(np.uint8)
        row[f'{split}_accuracy'] = float(np.mean(preds[split]==labels))
        row[f'{split}_balanced_accuracy'] = float(np.mean([
            np.mean(preds[split][labels==c]==c) for c in (0,1) if np.any(labels==c)]))
    dnf=tree_to_dnf(model,data['feature_names'])
    row['used_variables']=len(dnf.used_indices)
    started=time.perf_counter()
    bdd=ROBDD(len(data['feature_names']),max_nodes=max_sdd_elements,active_indices=dnf.used_indices)
    root=bdd.dnf(dnf.terms)
    row['sdd_elements']=bdd.reachable_nodes(root)
    for split in ('train','val','test'):
        if not np.array_equal(bdd.evaluate_batch(root,data[f'{split}_features']),preds[split]):
            raise AssertionError('SDD disagrees with tree')
    indices=sample_mistakes(data['val_labels'],preds['val'],mistakes_limit,seed=seed)
    row['n_mistakes']=len(indices)
    mistake_rows=[]
    revision_rows=[]
    save_tables(out,[row],mistake_rows,revision_rows)
    for pos, index in enumerate(indices):
        x=data['val_features'][index]; desired=int(data['val_labels'][index]); old=int(preds['val'][index])
        info={**base,'feedback_split':'val','mistake_index':int(index),
              'source_index':int(data['val_source_indices'][index]),
              'true_label':desired,'predicted_label':old,'desired_label':desired,
              'status':'ok','message':''}
        begin=time.perf_counter()
        try:
            found = min_disagreement_reasons(bdd,root,x,desired_label=desired,
                 max_models=max_models,max_reasons=max_reasons,
                 max_queries_per_model=max_queries_per_model)
            groups=distinct_revisions(found.reasons,x)
            info.update(nearest_distance=found.nearest_distance,reason_count=len(found.reasons),
                        distinct_revisions=len(groups),enumeration_complete=bool(found.complete),
                        models_seen=found.nearest_models_seen,message=found.message)
            if not groups:
                info['status']='no_candidates'
            for i,(kept,sources) in enumerate(groups.items()):
                source,removed=sources[0]
                details={**info,'candidate_index':i,'source_count':len(sources),
                         'source_length':len(source),'weakened_length':len(kept),'removed_count':len(removed),
                         'source_reason':json.dumps(source),'weakened_reason':json.dumps(kept),
                         'removed_literals':json.dumps(removed)}
                for split in ('val','test'):
                    outcome=evaluate_revision(data[f'{split}_features'],data[f'{split}_labels'],
                        preds[split],desired,kept,exclude_index=index if split=='val' else None)
                    revision_rows.append({**details,'evaluation_split':split,**outcome})
        except Exception as exc:
            info.update(status='error', message=f'{type(exc).__name__}: {exc}',
                        reason_count=0,distinct_revisions=0,enumeration_complete=False)
        info['seconds']=time.perf_counter()-begin
        mistake_rows.append(info)
        save_tables(out,[row],mistake_rows,revision_rows)
        print(f'{pos+1}/{len(indices)}: feedback {index}, {info["status"]}, {info.get("distinct_revisions",0)} distinct candidates',flush=True)
    row['seconds']=time.perf_counter()-started
    save_tables(out,[row],mistake_rows,revision_rows)
    return {'path':str(out),'model_id':model_id,'scenario':scenario,
            'accuracies':{k:row[f'{k}_accuracy'] for k in ('train','val','test')},
            'feedback_count':len(indices),'candidate_count':len(set((r['mistake_index'],r['candidate_index']) for r in revision_rows)),
            'complete_searches':sum(bool(m.get('enumeration_complete',False)) for m in mistake_rows),
            'marker_importance':float(model.feature_importances_[0]) if scenario=='shortcut_marker' else None}
