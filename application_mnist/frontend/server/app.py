"""Local MNIST visual-revision API. Run from repository root with uvicorn.

Uses saved revision_generalization candidate CSVs. Rebuilds the exact original
MNIST decision tree lazily for imagery and label-free examples, *not* an SDD PI
search. Incomplete saved PI enumerations remain explicitly flagged.
"""

import csv
import json
import os
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from .logic import annotate, matches, parse_term, weaken, verify_candidate, choose_diverse, completions
from .atlas import build_atlas

ROOT = Path(__file__).resolve().parents[3]
OUTPUTS = Path(os.environ.get('MNIST_REVISION_OUTPUTS',
    str(ROOT / 'application_mnist' / 'experiments' / 'revision_generalization' / 'outputs'))).resolve()

app = FastAPI(title='MNIST visual reason revision', version='0.1.0')
# Local development only; frontend uses same-origin /api via Vite proxy.
app.add_middleware(CORSMiddleware, allow_origins=['http://localhost:5174', 'http://127.0.0.1:5174'],
                   allow_methods=['GET'], allow_headers=['*'])


def run_dir(run):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', run) or run in ('.', '..'):
        raise HTTPException(400, 'Invalid run name')
    folder = (OUTPUTS / run).resolve()
    if folder.parent != OUTPUTS:
        raise HTTPException(400, 'Invalid run path')
    required = ('models.csv', 'mistakes.csv', 'revisions.csv', 'settings.json')
    if not all((folder / f).is_file() for f in required):
        raise HTTPException(404, f'Experiment files not found in {folder}')
    return folder


@lru_cache(maxsize=40)
def table(run, filename):
    with (run_dir(run) / filename).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


@lru_cache(maxsize=20)
def settings(run):
    return json.loads((run_dir(run) / 'settings.json').read_text(encoding='utf-8'))


def model_row(run, model_id):
    row = next((r for r in table(run, 'models.csv') if r['model_id'] == model_id and r['status'] == 'ok'), None)
    if row is None:
        raise HTTPException(404, 'Unknown or unsuccessful model')
    return row


def mistake_row(run, model_id, mistake_index):
    row = next((r for r in table(run, 'mistakes.csv')
                if r['model_id'] == model_id and int(r['mistake_index']) == mistake_index), None)
    if row is None:
        raise HTTPException(404, 'Unknown feedback image')
    return row


def candidate_rows(run, model_id, index):
    rows = [r for r in table(run, 'revisions.csv')
            if r['model_id'] == model_id and int(r['mistake_index']) == index]
    # Same candidate appears once per evaluation split. Do not read their outcomes.
    result = {}
    for row in rows:
        number = int(row['candidate_index'])
        if number not in result:
            result[number] = {'index': number,
                              'source': parse_term(row['source_reason']),
                              'kept': parse_term(row['weakened_reason']),
                              'removed': parse_term(row['removed_literals']),
                              'source_count': int(row['source_count'])}
    return [result[i] for i in sorted(result)]


@lru_cache(maxsize=1)
def raw_mnist():
    from application_mnist.data.mnist_io import load_mnist
    return load_mnist()


@lru_cache(maxsize=8)
def prepared_data(run, model_id):
    from application_mnist.data.features import FeatureSpec
    from application_mnist.data.pipeline import BinaryTask, prepare_dataset
    row, cfg = model_row(run, model_id), settings(run)
    if cfg.get('scenario_storage') == 'v1':
        from application_mnist.data.pipeline import load_prepared
        return load_prepared(run_dir(run) / 'assets' / model_id / 'data.npz')
    task = next((BinaryTask(**t) for t in cfg['tasks'] if BinaryTask(**t).name == row['task']), None)
    if task is None:
        raise ValueError('Task not found in settings.json')
    return prepare_dataset(raw_mnist(), task=task,
        features=FeatureSpec(grid_size=int(row['grid']), threshold=float(row['threshold'])),
        train_limit=cfg.get('train_limit', 2000), test_limit=cfg.get('test_limit', 400),
        val_fraction=cfg.get('val_fraction', 0.2), seed=cfg.get('seed', 42))


@lru_cache(maxsize=5)
def fitted_tree(run, model_id):
    from application_mnist.decision_tree.training import TreeSettings, fit_tree
    row, cfg = model_row(run, model_id), settings(run)
    if cfg.get('scenario_storage') == 'v1':
        import joblib
        # Only load locally generated, trusted artifacts. joblib uses pickle.
        tree = joblib.load(run_dir(run) / 'assets' / model_id / 'tree.joblib')
        data = prepared_data(run,model_id)
        accuracy=float(np.mean(tree.predict(data['val_features'])==data['val_labels']))
        if not np.isclose(accuracy,float(row['val_accuracy']),rtol=0,atol=1e-10):
            raise ValueError('Saved scenario tree does not match model metrics')
        return tree
    match = re.search(r'_(\d+)_s\d+$', model_id)
    if not match:
        raise ValueError('Cannot recover tree configuration index from model ID')
    tree_index = int(match.group(1))
    entry = cfg['trees'][tree_index]
    data = prepared_data(run, model_id)
    model = fit_tree(data, TreeSettings(max_depth=entry.get('max_depth'),
        min_samples_leaf=entry.get('min_samples_leaf', 1),
        criterion=entry.get('criterion', 'gini'), ccp_alpha=entry.get('ccp_alpha', 0.0),
        seed=entry.get('seed', cfg['seed'])))
    accuracy = float(np.mean(model.predict(data['val_features']) == data['val_labels']))
    if not np.isclose(accuracy, float(row['val_accuracy']), rtol=0, atol=1e-10):
        raise ValueError('Rebuilt tree differs from saved experiment; check data/settings')
    return model


def context(run, model_id, index):
    info = mistake_row(run, model_id, index)
    split = info['feedback_split']
    if split not in ('train', 'val'):
        raise ValueError('Feedback must come from train or validation, not test')
    data = prepared_data(run, model_id)
    tree = fitted_tree(run, model_id)
    if not 0 <= index < len(data[f'{split}_features']):
        raise HTTPException(404, 'Feedback index is out of bounds')
    x = data[f'{split}_features'][index]
    prediction = int(tree.predict(x[None, :])[0])
    desired = int(data[f'{split}_labels'][index])
    if (prediction != int(info['predicted_label']) or desired != int(info['desired_label'])
            or desired == prediction or int(data[f'{split}_source_indices'][index]) != int(info['source_index'])):
        raise ValueError('Feedback image does not reproduce the saved experiment')
    candidates = candidate_rows(run, model_id, index)
    for candidate in candidates:
        verify_candidate(candidate, x)
    return data, tree, info, x, candidates


def pixels(image):
    return np.asarray(image, dtype=np.uint8).reshape(-1).astype(int).tolist()


def label_name(data, value):
    task = data['metadata']['task']
    if task['kind'] == 'pair':
        return str(task['positive_digit'] if value == 1 else task['negative_digit'])
    if task['kind'] == 'digit':
        return str(task['positive_digit']) if value == 1 else f"not {task['positive_digit']}"
    parity = task.get('positive_parity', 'odd')
    return parity if value == 1 else ('even' if parity == 'odd' else 'odd')


@app.get('/api/health')
def health():
    return {'ok': True, 'outputs': str(OUTPUTS)}


@app.get('/api/runs')
def runs():
    found = []
    if OUTPUTS.is_dir():
        for directory in sorted(OUTPUTS.iterdir()):
            if directory.is_dir() and all((directory / f).exists() for f in ('models.csv','mistakes.csv','revisions.csv','settings.json')):
                found.append(directory.name)
    return {'runs': found, 'location': str(OUTPUTS)}


@app.get('/api/models')
def models(run: str):
    rows = table(run, 'models.csv')
    mistakes = table(run, 'mistakes.csv')
    counts = {}
    for m in mistakes:
        if m['status'] == 'ok' and int(m['distinct_revisions'] or 0) > 0:
            counts[m['model_id']] = counts.get(m['model_id'], 0) + 1
    return {'models': [{'id': r['model_id'], 'task': r['task'], 'grid': int(r['grid']),
                        'tree': r['tree'], 'valAccuracy': round(float(r['val_accuracy']), 4),
                        'feedbackCount': counts.get(r['model_id'], 0),
                        'scenario': settings(run).get('scenario'),
                        'description': settings(run).get('scenario_details',{}).get('description','')}
                       for r in rows if r['status'] == 'ok' and counts.get(r['model_id'], 0)]}


@app.get('/api/mistakes')
def mistakes(run: str, model_id: str):
    model_row(run, model_id)
    records = [r for r in table(run, 'mistakes.csv')
               if r['model_id'] == model_id and r['status'] == 'ok' and int(r['distinct_revisions'] or 0) > 0]
    return {'mistakes': [{'index': int(r['mistake_index']),
                          'candidateCount': int(r['distinct_revisions']),
                          'complete': r['enumeration_complete'].lower() == 'true',
                          'distance': int(float(r['nearest_distance'])),
                          'actual': int(r['desired_label']), 'predicted': int(r['predicted_label'])}
                         for r in records]}


@app.get('/api/example')
def example(run: str, model_id: str, mistake_index: int = Query(ge=0)):
    try:
        data, tree, info, x, candidates = context(run, model_id, mistake_index)
        grid = int(data['metadata']['feature_spec']['grid_size'])
        split = info['feedback_split']
        return {'modelId': model_id, 'index': mistake_index, 'split': split,
                'pixels': pixels(data[f'{split}_images'][mistake_index]),
                'features': x.astype(int).tolist(), 'grid': grid,
                'threshold': float(model_row(run, model_id)['threshold']),
                'predicted': label_name(data, int(info['predicted_label'])),
                'desired': label_name(data, int(info['desired_label'])),
                'desiredBinary': int(info['desired_label']),
                'distance': int(float(info['nearest_distance'])),
                'complete': info['enumeration_complete'].lower() == 'true',
                'scenario': data['metadata'].get('scenario'),
                'scenarioDetails': data['metadata'].get('scenario_details'),
                'candidates': [{**{k: c[k] for k in ('index','source_count')},
                                'source': annotate(c['source'], grid),
                                'kept': annotate(c['kept'], grid),
                                'removed': annotate(c['removed'], grid)} for c in candidates]}
    except (ValueError, IndexError, KeyError) as exc:
        raise HTTPException(422, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from exc


@app.get('/api/family')
def family(run: str, model_id: str, mistake_index: int = Query(ge=0), candidate_index: int = Query(ge=0), sample_seed: int = Query(default=0, ge=0, le=10000)):
    try:
        data, _, info, x, candidates = context(run, model_id, mistake_index)
        candidate = next((c for c in candidates if c['index'] == candidate_index), None)
        if candidate is None:
            raise HTTPException(404, 'Unknown candidate')
        source, kept, removed = candidate['source'], candidate['kept'], candidate['removed']
        train = data['train_features']
        original_mask = matches(train, source)
        relaxed_mask = matches(train, kept) & ~original_mask
        def actual_examples(mask):
            ids = choose_diverse(train, mask, count=3, anchor=x)
            return [{'pixels': pixels(data['train_images'][i]),
                     'features': train[i].astype(int).tolist()} for i in ids]
        old_synthetic, new_synthetic = completions(train, source, kept, removed, count=3, seed=candidate_index+42+sample_seed)
        counterfactual = x.copy()
        for i, value in removed:
            counterfactual[i] = int(value)
        return {'candidateIndex': candidate_index,
                'realOriginal': actual_examples(original_mask),
                'realNewlyAllowed': actual_examples(relaxed_mask),
                'realOriginalCount': int(original_mask.sum()),
                'realNewlyAllowedCount': int(relaxed_mask.sum()),
                'syntheticOriginal': old_synthetic,
                'syntheticRelaxed': new_synthetic,
                'counterfactual': counterfactual.astype(int).tolist(),
                'feedbackFeatures': x.astype(int).tolist(),
                'removed': annotate(removed, int(data['metadata']['feature_spec']['grid_size'])),
                'note': 'Real examples are unlabeled training images. Synthetic completions are Boolean patterns, not real handwritten digits.'}
    except (ValueError, IndexError, KeyError) as exc:
        raise HTTPException(422, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from exc


@app.get('/api/revision-export')
def revision_export(run: str, model_id: str, mistake_index: int = Query(ge=0), candidate_index: int = Query(ge=0)):
    """Export a revision directly readable by application_mnist.revision.revise.load_revision.

    This is based on the saved PI provenance and reconstructed positive DNF.
    No training labels outside the original feedback are used for selection.
    """
    try:
        data, tree, info, x, candidates = context(run, model_id, mistake_index)
        candidate = next((c for c in candidates if c['index'] == candidate_index), None)
        if candidate is None:
            raise HTTPException(404, 'Unknown candidate')
        from application_mnist.decision_tree.boolean_formula import tree_to_dnf, assert_equivalent
        dnf = tree_to_dnf(tree, data['feature_names'])
        assert_equivalent(tree, dnf, data['val_features'])
        active = sorted(set(dnf.used_indices) | {i for i, _ in candidate['kept']})
        return {'feature_names': list(map(str, data['feature_names'])),
                'original_positive_dnf_terms': [[[int(i), bool(v)] for i, v in term] for term in dnf.terms],
                'active_feature_indices': active,
                'desired_label': int(info['desired_label']),
                'source_reason': [[int(i), bool(v)] for i, v in candidate['source']],
                'weakened_reason': [[int(i), bool(v)] for i, v in candidate['kept']],
                'removed_literals': [[int(i), bool(v)] for i, v in candidate['removed']],
                'provenance': {'run': run, 'model_id': model_id, 'feedback_split': info['feedback_split'],
                               'mistake_index': mistake_index, 'candidate_index': candidate_index,
                               'enumeration_complete': info['enumeration_complete'].lower() == 'true'},
                'note': 'Load with application_mnist.revision.revise.load_revision(path).'
                }
    except (ValueError, KeyError, IndexError) as exc:
        raise HTTPException(422, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from exc


@app.get('/api/atlas')
def atlas(run: str, model_id: str, mistake_index: int = Query(ge=0)):
    """Class prototype vs saved discovered PIs, without validation/test outcomes."""
    try:
        data, _, info, x, candidates = context(run, model_id, mistake_index)
        desired = int(info['desired_label'])
        # Only source PIs belonging to the DESIRED class of this feedback image.
        # A PI(Delta) and PI(not Delta) must never be mixed.
        sources = []
        for row in table(run,'revisions.csv'):
            if row['model_id']==model_id and int(row['desired_label'])==desired:
                sources.append(parse_term(row['source_reason']))
        grid=int(data['metadata']['feature_spec']['grid_size'])
        return build_atlas(
            data['train_features'],data['train_labels'],desired,x,candidates,sources,grid,
            clean_train=data.get('train_clean_features'),
            complete=info['enumeration_complete'].lower()=='true')
    except (ValueError, KeyError,IndexError) as exc:
        raise HTTPException(422,str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(503,str(exc)) from exc
