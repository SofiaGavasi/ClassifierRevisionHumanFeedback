"""Run independent unary revisions across MNIST tasks and decision trees.

This module reuses the project's dataset/tree/SDD/reason code. It never
recompiles a revised SDD merely to count its effects on a finite dataset.
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from application_mnist.data.features import FeatureSpec
from application_mnist.data.pipeline import prepare_dataset, save_prepared
from application_mnist.decision_tree.training import TreeSettings, fit_tree
from application_mnist.decision_tree.boolean_formula import tree_to_dnf, assert_equivalent
from application_mnist.revision.reasons import min_disagreement_reasons


MODEL_COLUMNS = [
    'model_id', 'task', 'grid', 'threshold', 'tree', 'seed', 'requested_depth',
    'min_leaf', 'actual_depth', 'leaves', 'used_variables', 'sdd_elements',
    'train_accuracy', 'val_accuracy', 'test_accuracy', 'train_balanced_accuracy',
    'val_balanced_accuracy', 'test_balanced_accuracy', 'n_mistakes', 'status',
    'message', 'seconds',
]
MISTAKE_COLUMNS = [
    'model_id', 'task', 'grid', 'threshold', 'tree', 'seed', 'feedback_split',
    'mistake_index', 'source_index', 'true_label', 'predicted_label',
    'desired_label', 'nearest_distance', 'reason_count', 'distinct_revisions',
    'enumeration_complete', 'models_seen', 'seconds', 'status', 'message',
]
REVISION_COLUMNS = [
    'model_id', 'task', 'grid', 'threshold', 'tree', 'seed', 'feedback_split',
    'mistake_index', 'source_index', 'true_label', 'predicted_label',
    'desired_label', 'nearest_distance', 'enumeration_complete',
    'candidate_index', 'source_count', 'source_length', 'weakened_length',
    'removed_count', 'source_reason', 'weakened_reason', 'removed_literals',
    'evaluation_split', 'n_evaluated', 'baseline_accuracy', 'corrections',
    'new_errors', 'changed', 'net_gain', 'accuracy_change', 'revision_precision',
    'revision_reach', 'reason_coverage',
]


def sample_mistakes(labels, predictions, limit, seed=42):
    """Sample misclassifications approximately equally from both true classes."""
    if limit < 1:
        raise ValueError('mistakes_per_tree must be positive')
    rng = np.random.default_rng(seed)
    groups = [rng.permutation(np.flatnonzero((labels != predictions) & (labels == cls)))
              for cls in (0, 1)]
    chosen = []
    while len(chosen) < limit and any(len(g) for g in groups):
        for i in (0, 1):
            if len(chosen) < limit and len(groups[i]):
                chosen.append(int(groups[i][0]))
                groups[i] = groups[i][1:]
    return chosen


def matches_reason(X, reason):
    """Boolean mask: which rows satisfy a conjunction of feature literals?"""
    mask = np.ones(len(X), dtype=bool)
    for feature, value in reason:
        mask &= X[:, int(feature)] == int(value)
    return mask


def weakened_reason(source, target):
    """Drop exactly the literals of source that disagree with the target."""
    kept = tuple((int(i), bool(v)) for i, v in source if bool(target[i]) == bool(v))
    removed = tuple((int(i), bool(v)) for i, v in source if bool(target[i]) != bool(v))
    return kept, removed


def distinct_revisions(reasons, target):
    """Group tied source PIs producing the same actual weakened conjunction."""
    grouped = {}
    for source in reasons:
        source = tuple((int(i), bool(v)) for i, v in source)
        kept, removed = weakened_reason(source, target)
        grouped.setdefault(kept, []).append((source, removed))
    return grouped


def evaluate_revision(X, y, old_predictions, desired, reason, exclude_index=None):
    """Compute the exact finite-sample consequences of Δ∨ρ or Δ∧¬ρ.

    A single-source weakening flips *only* points satisfying ρ that the
    original classifier assigns the opposite label. No SDD recompilation.
    """
    X = np.asarray(X)
    y = np.asarray(y)
    old_predictions = np.asarray(old_predictions)
    if X.ndim != 2 or len(X) != len(y) or len(y) != len(old_predictions):
        raise ValueError('X, labels and predictions have incompatible shapes')
    if desired not in (0, 1):
        raise ValueError('desired must be 0 or 1')

    evaluated = np.ones(len(y), dtype=bool)
    if exclude_index is not None:
        evaluated[int(exclude_index)] = False

    applies = matches_reason(X, reason)
    affected = applies & (old_predictions != desired) & evaluated
    corrections = int(np.count_nonzero(affected & (y == desired)))
    new_errors = int(np.count_nonzero(affected & (y != desired)))
    changed = corrections + new_errors
    n = int(evaluated.sum())
    before = float(np.mean(old_predictions[evaluated] == y[evaluated])) if n else float('nan')
    return {
        'n_evaluated': n,
        'baseline_accuracy': before,
        'corrections': corrections,
        'new_errors': new_errors,
        'changed': changed,
        'net_gain': corrections - new_errors,
        'accuracy_change': (corrections - new_errors) / n if n else float('nan'),
        'revision_precision': corrections / changed if changed else float('nan'),
        'revision_reach': changed / n if n else float('nan'),
        'reason_coverage': int(np.count_nonzero(applies & evaluated)) / n if n else float('nan'),
    }


def save_tables(output_dir, models, mistakes, revisions):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, rows, columns in [
        ('models', models, MODEL_COLUMNS),
        ('mistakes', mistakes, MISTAKE_COLUMNS),
        ('revisions', revisions, REVISION_COLUMNS),
    ]:
        # A temporary file avoids half-written CSVs when a run is interrupted.
        file = output_dir / f'{name}.csv'
        temp = output_dir / f'{name}.csv.tmp'
        pd.DataFrame(rows, columns=columns).to_csv(temp, index=False)
        temp.replace(file)


def load_tables(output_dir):
    output_dir = Path(output_dir)
    return tuple(pd.read_csv(output_dir / f'{name}.csv')
                 for name in ('models', 'mistakes', 'revisions'))


def run_experiments(
    raw, tasks, grids, thresholds, trees, output_dir,
    train_limit=2000, test_limit=400, val_fraction=0.2, seed=42,
    mistakes_per_tree=20, feedback_split='val',
    evaluation_splits=('train', 'val', 'test'),
    max_models=8, max_reasons=20, max_queries_per_model=400,
    max_sdd_elements=150000,
    representation="pixels", concept_settings=None, concept_dictionary=None,
):
    """Run all configurations; save CSVs after each tree.

    `trees` is a list of simple dictionaries, e.g.:
      {'name': 'shallow', 'max_depth': 3, 'min_samples_leaf': 10}

    Candidate search uses the original rgr/PySDD engine. If a cap is reached,
    results explicitly say enumeration_complete=False. No wall-clock timeout
    is claimed: the current rgr engine has its own internal deadline.
    """
    from application_mnist.revision._rgr import require_rgr
    from application_mnist.revision.robdd import ROBDD

    require_rgr()  # fail early with a useful dependency error
    if feedback_split not in ('train', 'val'):
        raise ValueError('Choose train or val for feedback; do not use the test set for feedback')
    if not evaluation_splits or any(s not in ('train', 'val', 'test') for s in evaluation_splits):
        raise ValueError('evaluation_splits must contain train, val, and/or test')
    if max_models < 1 or max_reasons < 1 or max_queries_per_model < 1:
        raise ValueError('Reason-search caps must be positive')
    if not tasks or not grids or not thresholds or not trees:
        raise ValueError('Provide at least one task, grid, threshold and tree')

    model_rows, mistake_rows, revision_rows = [], [], []
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    settings = {
        'tasks': [vars(t) for t in tasks], 'grids': list(grids),
        'thresholds': list(thresholds), 'trees': trees, 'train_limit': train_limit,
        'test_limit': test_limit, 'val_fraction': val_fraction, 'seed': seed,
        'mistakes_per_tree': mistakes_per_tree, 'feedback_split': feedback_split,
        'evaluation_splits': list(evaluation_splits), 'max_models': max_models,
        'max_reasons': max_reasons, 'max_queries_per_model': max_queries_per_model,
        'max_sdd_elements': max_sdd_elements,
        'representation': representation,
        'concept_settings': concept_settings,
        'concept_dictionary': str(concept_dictionary) if concept_dictionary else None,
        'prepared_directory': str((output_dir / 'prepared').resolve()) if representation != 'pixels' else None,
    }
    (output_dir / 'settings.json').write_text(json.dumps(settings, indent=2) + '\n', encoding='utf-8')
    save_tables(output_dir, model_rows, mistake_rows, revision_rows)

    for task in tasks:
        for grid in grids:
            for threshold in thresholds:
                print(f'Preparing {task.name}, {grid}×{grid}, threshold {threshold}', flush=True)
                data = prepare_dataset(
                    raw, task=task, features=FeatureSpec(grid_size=grid, threshold=threshold),
                    train_limit=train_limit, test_limit=test_limit,
                    val_fraction=val_fraction, seed=seed,
                )
                if representation != 'pixels':
                    from application_mnist.data.representations import prepare_representation
                    key = f'{task.name}_g{grid}_t{threshold:g}'
                    data = prepare_representation(data, representation,
                        output_dir / 'concept_patterns' / key, concept_settings, concept_dictionary)
                    save_prepared(data, output_dir / 'prepared' / f'{key}_{representation}.npz')
                for tree_index, tree_config in enumerate(trees):
                    name = tree_config.get('name', f'tree_{tree_index}')
                    model_id = f'{task.name}_g{grid}_t{threshold:g}_{name}_{tree_index}_s{seed}'
                    base = dict(model_id=model_id, task=task.name, grid=grid,
                                threshold=threshold, tree=name, seed=tree_config.get('seed', seed))
                    started = time.perf_counter()
                    model_row = dict(base, requested_depth=tree_config.get('max_depth'),
                                     min_leaf=tree_config.get('min_samples_leaf', 1),
                                     status='ok', message='')
                    print(f'  Tree {name}: training and compiling', flush=True)
                    try:
                        ts = TreeSettings(
                            max_depth=tree_config.get('max_depth'),
                            min_samples_leaf=tree_config.get('min_samples_leaf', 1),
                            criterion=tree_config.get('criterion', 'gini'),
                            ccp_alpha=tree_config.get('ccp_alpha', 0.0),
                            seed=tree_config.get('seed', seed),
                        )
                        model = fit_tree(data, ts)
                        dnf = tree_to_dnf(model, data['feature_names'])
                        predictions = {}
                        for split in ('train', 'val', 'test'):
                            X = data[f'{split}_features']
                            assert_equivalent(model, dnf, X)
                            predictions[split] = model.predict(X).astype(np.uint8)
                            labels = data[f'{split}_labels']
                            model_row[f'{split}_accuracy'] = float(np.mean(predictions[split] == labels))
                            rates = [np.mean(predictions[split][labels == cls] == cls)
                                     for cls in (0, 1) if np.any(labels == cls)]
                            model_row[f'{split}_balanced_accuracy'] = float(np.mean(rates))

                        bdd = ROBDD(len(data['feature_names']),
                                    max_nodes=max_sdd_elements,
                                    active_indices=dnf.used_indices)
                        root = bdd.dnf(dnf.terms)
                        # Verify compiled symbolic predictions on all available splits.
                        # Cost is paid once per tree, not once per revision.
                        for split in ('train', 'val', 'test'):
                            if not np.array_equal(bdd.evaluate_batch(root, data[f'{split}_features']),
                                                  predictions[split]):
                                raise AssertionError('Compiled SDD differs from fitted tree')
                        model_row.update(actual_depth=model.get_depth(),
                                         leaves=model.get_n_leaves(),
                                         used_variables=len(dnf.used_indices),
                                         sdd_elements=bdd.reachable_nodes(root))
                    except Exception as exc:
                        model_row.update(status='error', message=f'{type(exc).__name__}: {exc}',
                                         n_mistakes=0, seconds=time.perf_counter() - started)
                        model_rows.append(model_row)
                        save_tables(output_dir, model_rows, mistake_rows, revision_rows)
                        print(f'    Skipped model: {model_row["message"]}', flush=True)
                        continue

                    labels_feedback = data[f'{feedback_split}_labels']
                    predictions_feedback = predictions[feedback_split]
                    mistakes = sample_mistakes(labels_feedback, predictions_feedback,
                                               mistakes_per_tree, seed=seed + tree_index)
                    model_row['n_mistakes'] = len(mistakes)
                    print(f'    {len(mistakes)} feedback mistakes', flush=True)
                    for count, idx in enumerate(mistakes, start=1):
                        target = data[f'{feedback_split}_features'][idx]
                        desired = int(labels_feedback[idx])
                        old_label = int(predictions_feedback[idx])
                        mistake = dict(base, feedback_split=feedback_split,
                                       mistake_index=idx,
                                       source_index=int(data[f'{feedback_split}_source_indices'][idx]),
                                       true_label=desired, predicted_label=old_label,
                                       desired_label=desired, status='ok', message='')
                        lookup_started = time.perf_counter()
                        try:
                            result = min_disagreement_reasons(
                                bdd, root, target, desired_label=desired,
                                max_models=max_models, max_reasons=max_reasons,
                                max_queries_per_model=max_queries_per_model,
                            )
                            grouped = distinct_revisions(result.reasons, target)
                            mistake.update(nearest_distance=result.nearest_distance,
                                           reason_count=len(result.reasons),
                                           distinct_revisions=len(grouped),
                                           enumeration_complete=result.complete,
                                           models_seen=result.nearest_models_seen,
                                           message=result.message)
                            if not grouped:
                                mistake['status'] = 'no_candidates'
                            pending_rows = []
                            for candidate_idx, (rho, sources) in enumerate(grouped.items()):
                                source, removed = sources[0]
                                # Every weakening must cover the target and remove d literals.
                                if not matches_reason(target[None, :], rho)[0]:
                                    raise AssertionError('Weakened reason does not cover target')
                                if len(removed) != result.nearest_distance:
                                    raise AssertionError('Wrong number of removed literals')
                                info = dict(mistake, candidate_index=candidate_idx,
                                            source_count=len(sources),
                                            source_length=len(source), weakened_length=len(rho),
                                            removed_count=len(removed),
                                            source_reason=json.dumps(source),
                                            weakened_reason=json.dumps(rho),
                                            removed_literals=json.dumps(removed))
                                for split in evaluation_splits:
                                    # A feedback point must not count as generalization.
                                    exclude = idx if split == feedback_split else None
                                    outcome = evaluate_revision(
                                        data[f'{split}_features'], data[f'{split}_labels'],
                                        predictions[split], desired, rho, exclude_index=exclude,
                                    )
                                    pending_rows.append({**info, 'evaluation_split': split, **outcome})
                            revision_rows.extend(pending_rows)
                        except Exception as exc:
                            mistake.update(status='error', message=f'{type(exc).__name__}: {exc}',
                                           reason_count=0, distinct_revisions=0,
                                           enumeration_complete=False)
                        mistake['seconds'] = time.perf_counter() - lookup_started
                        mistake_rows.append(mistake)
                        print(f'      {count}/{len(mistakes)} feedback #{idx}: '
                              f'{mistake["status"]}, {mistake.get("distinct_revisions", 0)} revisions, '
                              f'{mistake["seconds"]:.1f}s', flush=True)

                    model_row['seconds'] = time.perf_counter() - started
                    model_rows.append(model_row)
                    save_tables(output_dir, model_rows, mistake_rows, revision_rows)
                    print(f'    Saved {len(revision_rows)} revision/split rows so far', flush=True)

    return (pd.DataFrame(model_rows, columns=MODEL_COLUMNS),
            pd.DataFrame(mistake_rows, columns=MISTAKE_COLUMNS),
            pd.DataFrame(revision_rows, columns=REVISION_COLUMNS))
