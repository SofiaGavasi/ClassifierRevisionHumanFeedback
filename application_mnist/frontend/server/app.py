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
from .atlas import build_atlas, concept_evidence
from . import notebook_models, ars_revision_models
from application_mnist.experiments import run_groups

ROOT = Path(__file__).resolve().parents[3]
OUTPUTS = Path(os.environ.get('MNIST_REVISION_OUTPUTS',
    str(ROOT / 'application_mnist' / 'experiments' / 'revision_generalization' / 'outputs'))).resolve()

app = FastAPI(title='MNIST visual reason revision', version='0.1.0')
from .concepts import router as concepts_router
app.include_router(concepts_router)
# Local development only; frontend uses same-origin /api via Vite proxy.
app.add_middleware(CORSMiddleware, allow_origins=['http://localhost:5174', 'http://127.0.0.1:5174'],
                   allow_methods=['GET', 'POST'], allow_headers=['*'])


def run_dir(run):
    if run.startswith('draft--'):
        from .revision_training import draft_path
        return draft_path(run)
    if run.startswith(notebook_models.PREFIX):
        try:
            folder = notebook_models.cache_path(ROOT, OUTPUTS, run)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        if not all((folder / f).is_file() for f in notebook_models.FILES):
            raise HTTPException(404, "Select the notebook model first")
        return folder
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', run) or run in ('.', '..'):
        raise HTTPException(400, 'Invalid run name')
    folder = (OUTPUTS / run).resolve()
    if folder.parent != OUTPUTS:
        raise HTTPException(400, 'Invalid run path')
    if run_groups.is_group(folder) or ars_revision_models.is_prepared(folder):
        return folder
    required = ('models.csv', 'mistakes.csv', 'revisions.csv', 'settings.json')
    if not all((folder / f).is_file() for f in required):
        raise HTTPException(404, f'Experiment files not found in {folder}')
    return folder


@lru_cache(maxsize=40)
def table(run, filename, model_id=None):
    folder = run_dir(run)
    if ars_revision_models.is_prepared(folder):
        try:
            if filename == 'models.csv':
                return [ars_revision_models.summary(folder, model_id)] if model_id else [ars_revision_models.summary(folder, r['model_id']) for r in ars_revision_models.model_rows(folder)]
            with ars_revision_models.lock:
                mistakes, revisions, _ = ars_revision_models.discover(folder, model_id)
            return mistakes if filename == 'mistakes.csv' else revisions
        except (ValueError, OSError, KeyError, RuntimeError) as exc:
            raise HTTPException(422, f'ARS model: {exc}') from exc
    if run_groups.is_group(folder):
        try:
            return run_groups.group_rows(folder, filename, model_id)
        except ValueError as exc:
            raise HTTPException(404, str(exc)) from exc
    with (folder / filename).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


@lru_cache(maxsize=20)
def settings(run, model_id=None):
    folder = run_dir(run)
    if ars_revision_models.is_prepared(folder):
        return ars_revision_models.summary(folder, model_id)
    if run_groups.is_group(folder):
        try:
            folder, _ = run_groups.resolve_model(folder, model_id)
        except ValueError as exc:
            raise HTTPException(404, str(exc)) from exc
    cfg = json.loads((folder / 'settings.json').read_text(encoding='utf-8'))
    return cfg


def model_row(run, model_id):
    row = next((r for r in table(run, 'models.csv', model_id) if r['model_id'] == model_id and r['status'] == 'ok'), None)
    if row is None:
        raise HTTPException(404, 'Unknown or unsuccessful model')
    return row


def mistake_row(run, model_id, mistake_index):
    row = next((r for r in table(run, 'mistakes.csv', model_id)
                if r['model_id'] == model_id and int(r['mistake_index']) == mistake_index), None)
    if row is None:
        raise HTTPException(404, 'Unknown feedback image')
    return row


def candidate_rows(run, model_id, index):
    rows = [r for r in table(run, 'revisions.csv', model_id)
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
    folder = run_dir(run)
    if ars_revision_models.is_prepared(folder):
        return ars_revision_models.assets(folder, model_id)[0]
    from application_mnist.data.features import FeatureSpec
    from application_mnist.data.pipeline import BinaryTask, prepare_dataset
    row, cfg = model_row(run, model_id), settings(run, model_id)
    folder, original_id = run_groups.resolve_model(run_dir(run), model_id)
    if cfg.get('scenario_storage') == 'v1':
        from application_mnist.data.pipeline import load_prepared
        return load_prepared(folder / 'assets' / original_id / 'data.npz')
    mode = cfg.get('representation', 'pixels')
    if mode != 'pixels':
        from application_mnist.data.pipeline import load_prepared
        key = f"{row['task']}_g{row['grid']}_t{float(row['threshold']):g}"
        path = folder / 'prepared' / f'{key}_{mode}.npz'
        if not path.is_file():
            raise ValueError(f'Saved concept dataset missing: {path}; rerun the experiment')
        data = load_prepared(path)
        if representation(data) != mode:
            raise ValueError('Saved feature representation differs from experiment settings')
        return data
    task = next((BinaryTask(**t) for t in cfg['tasks'] if BinaryTask(**t).name == row['task']), None)
    if task is None:
        raise ValueError('Task not found in settings.json')
    return prepare_dataset(raw_mnist(), task=task,
        features=FeatureSpec(grid_size=int(row['grid']), threshold=float(row['threshold'])),
        train_limit=cfg.get('train_limit', 2000), test_limit=cfg.get('test_limit', 400),
        val_fraction=cfg.get('val_fraction', 0.2), seed=cfg.get('seed', 42))


@lru_cache(maxsize=5)
def fitted_tree(run, model_id):
    folder = run_dir(run)
    if ars_revision_models.is_prepared(folder):
        return ars_revision_models.assets(folder, model_id)[1]
    from application_mnist.decision_tree.training import TreeSettings, fit_tree
    row, cfg = model_row(run, model_id), settings(run, model_id)
    folder, original_id = run_groups.resolve_model(run_dir(run), model_id)
    if cfg.get('scenario_storage') == 'v1':
        import joblib
        # Only load locally generated, trusted artifacts. joblib uses pickle.
        tree = joblib.load(folder / 'assets' / original_id / 'tree.joblib')
        data = prepared_data(run,model_id)
        accuracy=float(np.mean(tree.predict(data['val_features'])==data['val_labels']))
        if not np.isclose(accuracy,float(row['val_accuracy']),rtol=0,atol=1e-10):
            raise ValueError('Saved scenario tree does not match model metrics')
        return tree
    match = re.search(r'_(\d+)_s\d+$', original_id)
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
        if any(not 0 <= i < len(x) for key in ('source', 'kept', 'removed') for i, _ in candidate[key]):
            raise ValueError('Stored reason contains an invalid feature index')
        verify_candidate(candidate, x)
    return data, tree, info, x, candidates


def pixels(image):
    return np.asarray(image, dtype=np.uint8).reshape(-1).astype(int).tolist()


def representation(data):
    return data['metadata'].get('representation', {}).get('mode', 'pixels')


def boolean_grid(data, split, index):
    key = f'{split}_features' if representation(data) == 'pixels' else f'{split}_pixel_features'
    row = np.asarray(data[key][index]).reshape(-1)
    grid = int(data['metadata']['feature_spec']['grid_size'])
    if len(row) != grid * grid or not np.isin(row, [0, 1]).all():
        raise ValueError('Missing or invalid saved Boolean pixel grid')
    return row.astype(int).tolist()


def feature_definitions(data):
    from application_mnist.concept_patterns.miner import PatternSettings, pattern_mismatch_budget
    rep = data['metadata'].get('representation', {})
    mode = representation(data)
    if mode == 'pixels':
        return []
    grid = int(data['metadata']['feature_spec']['grid_size'])
    doc = rep['dictionary']
    settings = PatternSettings(**doc['settings'])
    definitions = []
    if mode == 'hybrid':
        definitions.extend({'index': i, 'name': str(data['feature_names'][i]), 'kind': 'pixel',
                            'cells': [[i, True]], 'maxMismatches': 0} for i in range(grid * grid))
    for number, pattern in enumerate(doc['patterns'], 1):
        cells = [[int(i), bool(v)] for i, v in pattern['literals']]
        if any(not 0 <= i < grid * grid for i, _ in cells):
            raise ValueError('Concept cell outside Boolean grid')
        definitions.append({'index': len(definitions), 'name': f'Concept {number}', 'kind': 'concept',
                            'cells': cells, 'maxMismatches': pattern_mismatch_budget(pattern, settings)})
    if len(definitions) != len(data['feature_names']):
        raise ValueError('Feature dictionary length does not match model')
    return definitions


def describe_term(term, data, definitions=None):
    grid = int(data['metadata']['feature_spec']['grid_size'])
    if representation(data) == 'pixels':
        return annotate(term, grid)
    definitions = feature_definitions(data) if definitions is None else definitions
    return [{'index': i, 'requiresInk': bool(v), **definitions[i]} for i, v in term]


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
    prepared = []
    if OUTPUTS.is_dir():
        for directory in sorted(OUTPUTS.iterdir()):
            if directory.name.startswith('.'):
                continue
            if directory.is_dir() and not directory.is_symlink() and ars_revision_models.is_prepared(directory):
                if ars_revision_models.model_rows(directory):
                    found.append(directory.name)
                    prepared.append(directory.name)
                continue
            if directory.is_dir() and (
                    (run_groups.is_group(directory) and run_groups.members(directory)) or
                    all((directory / f).is_file() for f in run_groups.FILES)):
                found.append(directory.name)
    found.extend(notebook_models.bundles(ROOT))
    return {'runs': found, 'location': str(OUTPUTS), 'preparedRuns': prepared}


@app.get('/api/models')
def models(run: str):
    if not run.startswith(notebook_models.PREFIX):
        folder = run_dir(run)
        if ars_revision_models.is_prepared(folder):
            ars_revision_models.clear()
            for cached in (table, settings, prepared_data, fitted_tree):
                cached.cache_clear()
            try:
                rows = [ars_revision_models.summary(folder, r['model_id']) for r in ars_revision_models.model_rows(folder)]
                return {'models': [{'id': r['model_id'], 'task': r['task'], 'grid': int(r['grid']),
                                   'tree': r['tree'], 'valAccuracy': round(r['val_accuracy'], 4),
                                   'feedbackCount': r['feedback_count'], 'representation': r['representation'],
                                   'scenario': r['scenario'], 'description': r['scenario_details'].get('description', ''),
                                   'prepared': True} for r in rows]}
            except (ValueError, OSError, KeyError, RuntimeError) as exc:
                raise HTTPException(422, f'ARS suite: {exc}') from exc
    if run.startswith(notebook_models.PREFIX):
        try:
            notebook_models.prepare(ROOT, OUTPUTS, run)
        except Exception as exc:
            raise HTTPException(400, f'Notebook model: {type(exc).__name__}: {exc}') from exc
        for cached in (table, settings, prepared_data, fitted_tree):
            cached.cache_clear()
    if run_groups.is_group(run_dir(run)):
        # Refresh after a notebook appends or reruns members.
        for cached in (table, settings, prepared_data, fitted_tree):
            cached.cache_clear()
    rows = table(run, 'models.csv')
    mistakes = table(run, 'mistakes.csv')
    counts = {}
    for m in mistakes:
        if m['status'] == 'ok' and int(m['distinct_revisions'] or 0) > 0:
            counts[m['model_id']] = counts.get(m['model_id'], 0) + 1
    return {'models': [{'id': r['model_id'], 'task': r['task'], 'grid': int(r['grid']),
                        'tree': r['tree'], 'valAccuracy': round(float(r['val_accuracy']), 4),
                        'feedbackCount': counts.get(r['model_id'], 0),
                        'representation': settings(run, r['model_id']).get('representation', 'pixels'),
                        'scenario': (r['member_run'].rsplit('_', 1)[0] if r.get('member_run') else settings(run, r['model_id']).get('scenario')),
                        'description': settings(run, r['model_id']).get('scenario_details',{}).get('description','')}
                       for r in rows if r['status'] == 'ok' and (counts.get(r['model_id'], 0) or run.startswith(notebook_models.PREFIX))]}


@app.get('/api/model-info')
def model_info(run: str, model_id: str):
    """Full validation metrics and actual fitted-tree diagnostics, not PI counts."""
    try:
        model_row(run, model_id)
        data, tree = prepared_data(run, model_id), fitted_tree(run, model_id)
        X, y = np.asarray(data['train_features']), np.asarray(data['train_labels'])
        labels = np.asarray(data['val_labels'])
        errors = tree.predict(data['val_features']) != labels
        used = tree.tree_.feature[tree.tree_.feature >= 0]
        varying = np.any(X != X[0], axis=0)
        result = dict(validationAccuracy=float(1-errors.mean()), validationSize=len(labels),
                      validationMistakes=int(errors.sum()), actualDepth=int(tree.get_depth()),
                      requestedDepth=tree.max_depth, leaves=int(tree.get_n_leaves()),
                      features=X.shape[1], varyingFeatures=int(varying.sum()),
                      usedFeatures=int(len(np.unique(used))), trainSize=len(y),
                      trainAccuracy=float(np.mean(tree.predict(X)==y)),
                      minLeaf=tree.min_samples_leaf, pruningAlpha=tree.ccp_alpha,
                      trainPositiveFraction=float(np.mean(y)),
                      validationPositiveFraction=float(np.mean(labels)))
        # Estimate the best possible *training* accuracy for this fixed feature
        # representation: identical signatures cannot receive different outputs.
        if representation(data) == 'concepts':
            _, inverse = np.unique(np.packbits(X, axis=1), axis=0, return_inverse=True)
            inverse = inverse.ravel()
            positives = np.bincount(inverse, weights=y)
            totals = np.bincount(inverse)
            result.update(distinctTrainSignatures=len(totals),
                          trainRepresentationCeiling=float(np.maximum(positives, totals-positives).sum()/len(y)))
        if ars_revision_models.is_prepared(run_dir(run)):
            reservoir = np.asarray(data['ars_feedback_indices'], dtype=int)
            result.update(feedbackSize=len(reservoir), feedbackMistakes=int(errors[reservoir].sum()),
                          feedbackLimit=ars_revision_models.LIMIT)
        return result
    except (ValueError, OSError, KeyError, RuntimeError) as exc:
        raise HTTPException(422, f'Model information: {exc}') from exc


@app.get('/api/mistakes')
def mistakes(run: str, model_id: str):
    model_row(run, model_id)
    records = [r for r in table(run, 'mistakes.csv', model_id)
               if r['model_id'] == model_id and r['status'] == 'ok' and int(r['distinct_revisions'] or 0) > 0]
    message = ''
    folder = run_dir(run)
    if ars_revision_models.is_prepared(folder):
        with ars_revision_models.lock:
            _, _, message = ars_revision_models.discover(folder, model_id)
    return {'message': message, 'mistakes': [{'index': int(r['mistake_index']),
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
        definitions = feature_definitions(data)
        return {'representation': representation(data), 'definitions': definitions,
                'booleanPixels': boolean_grid(data, split, mistake_index),
                'modelId': model_id, 'index': mistake_index, 'split': split,
                'pixels': pixels(data[f'{split}_images'][mistake_index]),
                'features': x.astype(int).tolist(), 'grid': grid,
                'threshold': float(model_row(run, model_id)['threshold']),
                'predicted': label_name(data, int(info['predicted_label'])),
                'desired': label_name(data, int(info['desired_label'])),
                'desiredBinary': int(info['desired_label']),
                'distance': int(float(info['nearest_distance'])),
                'complete': info['enumeration_complete'].lower() == 'true',
                'scenario': data['metadata'].get('scenario'),
                'scenarioDetails': data['metadata'].get('scenario_details') if data['metadata'].get('scenario') != 'notebook_model' else None,
                'candidates': [{**{k: c[k] for k in ('index','source_count')},
                                'source': describe_term(c['source'], data, definitions),
                                'kept': describe_term(c['kept'], data, definitions),
                                'removed': describe_term(c['removed'], data, definitions)} for c in candidates]}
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
                     'features': train[i].astype(int).tolist(), 'booleanPixels': boolean_grid(data, 'train', i)} for i in ids]
        old_synthetic, new_synthetic = (completions(train, source, kept, removed, count=3, seed=candidate_index+42+sample_seed)
                                        if representation(data) == 'pixels' else ([], []))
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
                'counterfactual': counterfactual.astype(int).tolist() if representation(data) == 'pixels' else [],
                'feedbackFeatures': x.astype(int).tolist(),
                'removed': describe_term(removed, data),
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
                'representation': data['metadata'].get('representation', {'mode': 'pixels'}),
                'feature_spec': data['metadata']['feature_spec'],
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
        for row in table(run,'revisions.csv', model_id):
            if row['model_id']==model_id and int(row['desired_label'])==desired:
                sources.append(parse_term(row['source_reason']))
        grid=int(data['metadata']['feature_spec']['grid_size'])
        if representation(data) != 'pixels':
            X, y = data['train_features'], data['train_labels']
            definitions = feature_definitions(data)
            classes = []
            for label in (0, 1):
                terms = [parse_term(row['source_reason']) for row in table(run, 'revisions.csv', model_id)
                         if row['model_id'] == model_id and int(row['desired_label']) == label]
                evidence = concept_evidence(definitions, X, y, grid, terms, label)
                evidence.update(label=label, name=label_name(data, label),
                                empiricalInk=data['train_pixel_features'][y == label].mean(axis=0).tolist())
                classes.append(evidence)
            return {'representation': representation(data), 'grid': grid, 'targetLabel': desired,
                    'classes': classes, 'featureRows': classes[desired]['featureRows'],
                    'discoveredUniqueSourceReasons': classes[desired]['discoveredUniqueSourceReasons'],
                    'caveat': 'Distinct saved source PIs only; not all classifier PIs. Search limits and feedback selection bias the sample.'}
        return build_atlas(
            data['train_features'],data['train_labels'],desired,x,candidates,sources,grid,
            clean_train=data.get('train_clean_features'),
            complete=info['enumeration_complete'].lower()=='true')
    except (ValueError, KeyError,IndexError) as exc:
        raise HTTPException(422,str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(503,str(exc)) from exc

# ARS workbench has its own API; existing revision and concept routes are unchanged.
from .ars import router as ars_router
app.include_router(ars_router)

# Train a new Revision model using a previously saved concept dictionary.
from .revision_training import router as revision_training_router
app.include_router(revision_training_router)
