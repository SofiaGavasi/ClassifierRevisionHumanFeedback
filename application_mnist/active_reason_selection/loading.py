"""Load stored MNIST revision candidates and their *exact original* classifiers.

Supports:
  - standard revision_generalization runs (reconstruct tree using settings.json),
  - rule_failure and shortcut_sweep runs (trusted saved joblib tree and data.npz).
Does not rerun prime implicant search and does not consult candidate outcome scores.
"""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .selection import parse_term, satisfies
from application_mnist.experiments import run_groups


def list_saved_runs(repo_root):
    out = Path(repo_root) / 'application_mnist' / 'experiments' / 'revision_generalization' / 'outputs'
    if not out.exists():
        return []
    return sorted(p for p in out.iterdir() if p.is_dir() and
                  (all((p/f).is_file() for f in run_groups.FILES) or
                   (run_groups.is_group(p) and run_groups.members(p))))


def _read_tables(run_dir):
    path = Path(run_dir)
    files = ['models.csv','mistakes.csv','revisions.csv','settings.json']
    missing = [f for f in files if not (path / f).is_file()]
    if missing:
        raise FileNotFoundError(f'Missing saved experiment files in {path}: {missing}')
    return (pd.read_csv(path / 'models.csv'),
            pd.read_csv(path / 'mistakes.csv'),
            pd.read_csv(path / 'revisions.csv'),
            json.loads((path / 'settings.json').read_text(encoding='utf-8')))


def _match_task(settings, task_name):
    from application_mnist.data.pipeline import BinaryTask
    for description in settings.get('tasks', []):
        task = BinaryTask(**description)
        if task.name == task_name:
            return task
    raise ValueError(f'Task {task_name} not found in saved settings; cannot reconstruct original data')


def _load_original_tree(run_dir, settings, model_row, repo_root):
    """Use saved assets when available; otherwise recreate the deterministic tree."""
    from application_mnist.data.pipeline import load_prepared, prepare_dataset
    from application_mnist.data.features import FeatureSpec
    from application_mnist.decision_tree.training import TreeSettings, fit_tree

    model_id = str(model_row['model_id'])
    asset = Path(run_dir) / 'assets' / model_id
    saved_data = asset / 'data.npz'
    saved_model = asset / 'tree.joblib'
    if saved_data.is_file() and saved_model.is_file():
        import joblib
        # Only load trusted files produced by this repository (joblib uses pickle).
        return load_prepared(saved_data), joblib.load(saved_model), 'saved dataset + fitted tree'
    if settings.get('scenario_storage') == 'v1':
        raise FileNotFoundError(f'Scenario run requires saved assets, missing {saved_data} or {saved_model}')
    representation = settings.get('representation','pixels')
    if representation != 'pixels':
        key = f"{model_row['task']}_g{int(model_row['grid'])}_t{float(model_row['threshold']):g}"
        prepared = Path(run_dir)/'prepared'/f'{key}_{representation}.npz'
        if not prepared.is_file():
            raise FileNotFoundError(f'Concept-based legacy run requires its exact prepared dataset: {prepared}')
        data = load_prepared(prepared)
        if data['metadata'].get('representation',{}).get('mode') != representation:
            raise ValueError('Saved feature representation mismatch')
    else:
        from application_mnist.data.mnist_io import load_mnist
        raw = load_mnist()
        task = _match_task(settings, str(model_row['task']))
        data = prepare_dataset(raw, task=task,
                               features=FeatureSpec(grid_size=int(model_row['grid']), threshold=float(model_row['threshold'])),
                               train_limit=settings.get('train_limit', 2000), test_limit=settings.get('test_limit', 400),
                               val_fraction=settings.get('val_fraction', 0.2), seed=int(settings['seed']),
                               balance=bool(settings.get('balance', False)))
    # The standard runner includes a zero-based tree index inside model_id.
    match = re.search(r'_(\d+)_s\d+$', model_id)
    tree_index = int(match.group(1)) if match else None
    trees = settings.get('trees', [])
    if tree_index is not None and 0 <= tree_index < len(trees):
        config = trees[tree_index]
    else:
        matches = [t for t in trees if t.get('name') == model_row['tree']]
        if len(matches) != 1:
            raise ValueError(f'Cannot identify saved tree configuration for {model_id}')
        config = matches[0]
    expected_depth = model_row.get('requested_depth')
    model_seed = int(config.get('seed', model_row['seed']))
    model = fit_tree(data, TreeSettings(
        max_depth=config.get('max_depth'),
        min_samples_leaf=int(config.get('min_samples_leaf', 1)),
        ccp_alpha=float(config.get('ccp_alpha', 0.0)),
        criterion=config.get('criterion', 'gini'), seed=model_seed,
    ))
    return data, model, 'reconstructed tree from settings.json (identity not guaranteed)'


def _same_metric(expected, observed, name, model_id):
    if not pd.isna(expected) and not np.isclose(float(expected), observed, rtol=0, atol=1e-8):
        raise RuntimeError(f'Reconstructed tree mismatch for {model_id}, {name}: '
                           f'saved {expected}, reconstructed {observed}. '
                           'Cannot use the wrong model for changed-region membership.')


def load_saved_experiment(run_dir, model_id=None, mistake_index=None, *,
                          pool_split='val', max_candidates=None, require_complete=False, cap_strategy='random', cap_seed=12,
                          repo_root=None):
    """Prepare a session without exposing ANY pool/test labels to the algorithm.

    Returns a dictionary containing:
      data, model, feedback image/labels, candidate terms,
      unlabeled pool features/predictions/images, pool_labels_for_simulation,
      and a test set used only for final evaluation.

    `model_id` and `mistake_index` can be None for an automatic illustrative case.
    This loader DOES NOT use revisions.csv corrections/new_errors/net_gain columns.
    """
    if pool_split not in ('train','val'):
        raise ValueError('The query pool must be train or val, never test')
    if run_groups.is_group(run_dir):
        if model_id is None:
            # Select by available candidate count and completeness, never gain/harm.
            choices=[]
            for r in run_groups.group_rows(run_dir,'mistakes.csv'):
                if r.get('status')!='ok' or int(r.get('distinct_revisions') or 0)<=0: continue
                if mistake_index is not None and int(r['mistake_index'])!=int(mistake_index): continue
                complete=str(r.get('enumeration_complete')).lower() in ('true','1','yes')
                if require_complete and not complete: continue
                choices.append((-int(r['distinct_revisions']),not complete,r['model_id'],int(r['mistake_index'])))
            if not choices: raise ValueError('No matching successful feedback case in group')
            _,_,model_id,mistake_index=min(choices)
        folder, original=run_groups.resolve_model(run_dir,model_id)
        result=load_saved_experiment(folder,original,mistake_index,pool_split=pool_split,
            max_candidates=max_candidates,require_complete=require_complete,cap_strategy=cap_strategy,
            cap_seed=cap_seed,repo_root=repo_root)
        result.update(group_dir=Path(run_dir),group_model_id=model_id)
        return result
    models, mistakes, revisions, settings = _read_tables(run_dir)
    if len(revisions) == 0:
        raise ValueError('No saved candidate revisions in this experiment')
    if model_id is not None:
        models = models[models.model_id == model_id]
        mistakes = mistakes[mistakes.model_id == model_id]
    else:
        # Prefer examples with multiple alternatives, then complete searches,
        # without referencing results or saved accuracy-change outcomes.
        counts = revisions.drop_duplicates(['model_id','mistake_index','candidate_index']).groupby(
            ['model_id','mistake_index']).size().rename('candidate_count').reset_index()
        mistakes = mistakes.merge(counts, on=['model_id','mistake_index'], how='left')
        mistakes['candidate_count'] = mistakes['candidate_count'].fillna(0)
        mistakes['_complete'] = mistakes.enumeration_complete.map(lambda s: str(s).lower() in ('true','1','yes'))
        mistakes = mistakes.sort_values(['candidate_count','_complete','model_id','mistake_index'],
                                        ascending=[False, False, True, True], kind='stable')
    if mistake_index is not None:
        mistakes = mistakes[mistakes.mistake_index == int(mistake_index)]
    if require_complete:
        mistakes = mistakes[mistakes.enumeration_complete.map(
            lambda s: str(s).strip().lower() in ('true','1','yes'))]
    mistakes = mistakes[mistakes.status.astype(str) == 'ok']
    if mistakes.empty:
        raise ValueError('No saved successful feedback mistake matches the selection')
    row = mistakes.iloc[0]
    model_id = str(row['model_id'])
    model_rows = models[models.model_id == model_id]
    if len(model_rows) != 1:
        raise ValueError(f'Expected exactly one saved model row for {model_id}')
    model_row = model_rows.iloc[0]
    data, model, origin = _load_original_tree(run_dir, settings, model_row, repo_root)

    # Verify against TRAIN labels only. Validation/query labels and TEST labels
    # are not consulted for reconstruction; these are reserved for simulated
    # answers and final assessment respectively.
    predicted_train = model.predict(data['train_features']).astype(np.uint8)
    _same_metric(model_row.get('train_accuracy'),
                 float(np.mean(predicted_train == data['train_labels'])),
                 'train_accuracy', model_id)
    for metric, actual in (('actual_depth', model.get_depth()),
                           ('leaves', model.get_n_leaves())):
        if metric in model_row and not pd.isna(model_row[metric]):
            if int(model_row[metric]) != int(actual):
                raise RuntimeError(f'Reconstructed tree mismatch for {model_id}: {metric}')

    feedback_split = str(row.get('feedback_split', 'val'))
    feedback_index = int(row['mistake_index'])
    feedback_X = data[f'{feedback_split}_features'][feedback_index]
    feedback_y = int(data[f'{feedback_split}_labels'][feedback_index])
    old = int(model.predict(feedback_X[None,:])[0])
    if feedback_y == old or feedback_y != int(row['desired_label']):
        raise RuntimeError('Feedback example not misclassified as recorded in mistakes.csv')
    selected = revisions[(revisions.model_id == model_id) &
                         (revisions.mistake_index == feedback_index)]
    # Only use terms and identifier columns. Outcomes are intentionally ignored.
    selected = selected.drop_duplicates('candidate_index').sort_values('candidate_index')
    saved_count = len(selected)
    if max_candidates is not None and max_candidates < 1: raise ValueError('max_candidates must be positive or None')
    from .candidates import class_paths, validate_candidate
    paths, opposite = class_paths(model, data['feature_names'], feedback_y)
    candidates = []
    for _, item in selected.iterrows():
        rho = parse_term(item['weakened_reason'])
        if not satisfies(feedback_X[None, :], rho)[0]:
            raise RuntimeError(f'Revision {item.candidate_index} does not cover feedback image')
        candidates.append({'id': int(item['candidate_index']), 'reason': rho,
                           'source_reason': parse_term(item['source_reason']),
                           'removed_literals': parse_term(item['removed_literals'])})
    if not candidates:
        raise ValueError('Selected feedback mistake has no saved candidate terms')
    for candidate in candidates:
        validate_candidate(candidate,feedback_X,paths,opposite)

    # Pool = unlabeled images. Remove original feedback instance, if present.
    all_indices = np.arange(len(data[f'{pool_split}_features']))
    if feedback_split == pool_split:
        all_indices = all_indices[all_indices != feedback_index]
    pool_X = data[f'{pool_split}_features'][all_indices]
    pool_preds = model.predict(pool_X).astype(np.uint8)
    from .benchmark import cap_candidates
    candidates = cap_candidates(candidates,pool_X,pool_preds,feedback_y,max_candidates,cap_strategy,cap_seed)
    known_complete = str(row.get('enumeration_complete')).lower() in ('true','1','yes')
    return {'run_dir': Path(run_dir), 'model_id': model_id, 'model_origin': origin,
            'model': model, 'data': data, 'model_row': model_row,
            'mistake_row': row, 'feedback_split': feedback_split,
            'feedback_index': feedback_index, 'feedback_image': data[f'{feedback_split}_images'][feedback_index],
            'feedback_X': feedback_X, 'feedback_y': feedback_y, 'feedback_prediction': old,
            'candidate_count_saved': len(revisions[(revisions.model_id == model_id) &
                                                    (revisions.mistake_index == feedback_index)].candidate_index.unique()),
            'candidates': candidates, 'enumeration_complete': known_complete,
            'family_complete': known_complete and len(candidates)==saved_count,
            'candidate_truncated': len(candidates)<saved_count,
            'pool_split': pool_split, 'pool_indices': all_indices,
            'pool_X': pool_X, 'pool_images': data[f'{pool_split}_images'][all_indices],
            # Kept OUTSIDE ActiveReasonSelection. Use only as a simulated human oracle.
            'oracle_labels': data[f'{pool_split}_labels'][all_indices],
            'pool_predictions': pool_preds,
            'test_X': data['test_features'], 'test_y': data['test_labels'],
            'test_predictions': model.predict(data['test_features']).astype(np.uint8)}


def load_prepared_session(suite_dir, model_id=None, mistake_index=None, *,
                          search=None, max_candidates=None, cap_strategy='random',cap_seed=12,
                          require_complete=False,feedback_seed=42):
    """On-demand single-session bridge for phase-1 suites and the demo notebook.

    Feedback is selected only from the saved feedback reservoir; the disjoint
    query pool is unchanged. No candidate outcomes are used. Exact model assets
    are checked before generating reasons. Test labels are returned separately
    for the notebook's retrospective evaluation, never passed to ARS.
    """
    from application_mnist.experiments.ars_suite import load_asset
    from .candidates import CandidateGenerator
    from .benchmark import cap_candidates
    suite=Path(suite_dir)
    models=pd.read_csv(suite/'models.csv'); models=models[models.status=='ok']
    if model_id is not None: models=models[models.model_id==model_id]
    for row in models.itertuples():
        data, model, meta=load_asset(suite,row.model_id)
        X=data['val_features']; pred=model.predict(X); reservoir=data['ars_feedback_indices']
        mistakes=reservoir[pred[reservoir]!=data['val_labels'][reservoir]]
        if mistake_index is not None: mistakes=mistakes[mistakes==int(mistake_index)]
        if not len(mistakes): continue
        i=int(np.random.default_rng(feedback_seed).choice(mistakes)); y=int(data['val_labels'][i]); x=X[i]
        generator=CandidateGenerator(model,data['feature_names'],**(search or {}))
        candidates,info=generator.generate(x,y)
        if not candidates or (require_complete and not info['enumeration_complete']):
            raise ValueError(f'No eligible candidate family for {row.model_id}/{i}: {info}')
        query=data['ars_query_indices']; count=len(candidates)
        candidates=cap_candidates(candidates,X[query],pred[query],y,max_candidates,cap_strategy,cap_seed)
        return dict(run_dir=suite,model_id=row.model_id,model_origin='verified exact suite assets',model=model,data=data,model_row=meta,
                    mistake_row=info,feedback_split='val',feedback_index=i,feedback_image=data['val_images'][i],feedback_X=x,
                    feedback_y=y,feedback_prediction=int(pred[i]),candidate_count_saved=count,candidates=candidates,
                    enumeration_complete=info['enumeration_complete'],family_complete=info['enumeration_complete'] and len(candidates)==count,
                    candidate_truncated=len(candidates)<count,pool_split='val',pool_indices=query,pool_X=X[query],pool_images=data['val_images'][query],
                    oracle_labels=data['val_labels'][query],pool_predictions=pred[query],test_X=data['test_features'],test_y=data['test_labels'],
                    test_predictions=model.predict(data['test_features']))
    raise ValueError('No matching model/feedback mistake in the prepared suite')
