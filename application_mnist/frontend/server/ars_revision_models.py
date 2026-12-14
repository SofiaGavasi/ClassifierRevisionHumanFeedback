"""Expose prepared ARS suites to the direct-revision workbench.

Read the exact saved assets; generate only the selected model's reason examples.
The cache is in memory and separate from the benchmark/session files. No outcome
metrics or test labels are used to enumerate or rank revision candidates.
"""
import json
from functools import lru_cache
from threading import RLock

import numpy as np

from application_mnist.active_reason_selection.candidates import CandidateGenerator
from application_mnist.experiments.ars_suite import load_asset
from application_mnist.experiments.revision_generalization.runner import sample_mistakes
from application_mnist.experiments import run_groups

LIMIT = 20  # Same number of feedback examples as the notebook-model workbench.
SEARCH = dict(max_models=48, max_reasons=100, max_queries_per_model=1000,
              max_sdd_elements=150000)
lock = RLock()


def is_prepared(folder):
    try:
        return ((folder / 'models.csv').is_file() and
                json.loads((folder / 'settings.json').read_text(encoding='utf-8')).get('schema') == 'ars_suite_v1')
    except (OSError, ValueError):
        return False


def model_rows(folder):
    return [r for r in run_groups.read_rows(folder, 'models.csv') if r.get('status') == 'ok']


def model_dir(folder, mid):
    # Model IDs must be from the suite and may not escape the assets directory.
    if mid not in {r['model_id'] for r in model_rows(folder)}:
        raise ValueError('Unknown or unsuccessful ARS model')
    root = (folder / 'assets').resolve()
    asset = (root / mid).resolve()
    if asset.parent != root:
        raise ValueError('Invalid ARS model path')
    return asset


@lru_cache(maxsize=64)
def summary(folder, mid):
    asset = model_dir(folder, mid)
    row = next(r for r in model_rows(folder) if r['model_id'] == mid)
    # Read only the small validation arrays, not images or test outcomes.
    with np.load(asset / 'data.npz', allow_pickle=False) as data:
        meta = json.loads(str(data['metadata_json'].item()))
        labels = data['val_labels']
        reservoir = np.asarray(data['ars_feedback_indices'], dtype=int)
    pred = np.load(asset / 'val_predictions.npy', allow_pickle=False)
    if pred.shape != labels.shape or np.any(reservoir < 0) or np.any(reservoir >= len(labels)):
        raise ValueError('Invalid saved validation data or feedback indices')
    details = meta.get('scenario_details', {})
    return {**row, 'threshold': meta['feature_spec']['threshold'],
            'val_accuracy': float(np.mean(pred == labels)),
            'feedback_count': min(LIMIT, int(np.count_nonzero(pred[reservoir] != labels[reservoir]))),
            'scenario': row.get('condition') or meta.get('scenario'),
            'scenario_details': details,
            'representation': meta.get('representation', {}).get('mode', 'pixels')}


@lru_cache(maxsize=5)
def assets(folder, mid):
    model_dir(folder, mid)
    data, tree, _ = load_asset(folder, mid)
    feedback = np.asarray(data['ars_feedback_indices'], dtype=int)
    pool = np.asarray(data['ars_query_indices'], dtype=int)
    both = np.r_[feedback, pool]
    if (len(np.unique(both)) != len(both) or np.any(both < 0)
            or np.any(both >= len(data['val_labels']))):
        raise ValueError('Invalid saved ARS feedback/query partition')
    return data, tree


@lru_cache(maxsize=12)
def discover(folder, mid):
    data, tree = assets(folder, mid)
    labels = data['val_labels']
    pred = tree.predict(data['val_features']).astype(int)
    feedback = np.asarray(data['ars_feedback_indices'], dtype=int)
    seed = int(summary(folder, mid).get('data_seed') or 10)
    indices = feedback[sample_mistakes(labels[feedback], pred[feedback], LIMIT, seed=seed)]
    if not len(indices):
        return [], [], 'No misclassified images in this model’s saved feedback reservoir.'
    # Constant-class fallbacks have no source PI in the desired class. The
    # direct-revision visualisation requires a real source and removed literals.
    if len(tree.classes_) == 1 or tree.get_n_leaves() == 1:
        return [], [], ('This classifier has no sufficient reason for the desired class. '
                        'Use ARS for the basic-edit fallback; direct reason weakening is unavailable.')
    generator = CandidateGenerator(tree, data['feature_names'], **SEARCH)
    mistakes, revisions, failures = [], [], []
    for index in indices:
        i = int(index)
        desired = int(labels[i])
        try:
            candidates, meta = generator.generate(data['val_features'][i], desired)
            candidates = [c for c in candidates if not c.get('fallback')]
            info = dict(model_id=mid, mistake_index=i, feedback_split='val',
                        source_index=int(data['val_source_indices'][i]),
                        predicted_label=int(pred[i]), desired_label=desired,
                        distinct_revisions=len(candidates),
                        nearest_distance=meta['nearest_distance'],
                        enumeration_complete=str(meta['enumeration_complete']),
                        status='ok' if candidates else 'no_candidates')
            mistakes.append(info)
            for c in candidates:
                revisions.append({**info, 'candidate_index': c['id'],
                                  'source_reason': c['source_reason'],
                                  'weakened_reason': c['reason'],
                                  'removed_literals': c['removed_literals'],
                                  'source_count': c['source_count']})
            if not candidates:
                failures.append(f'#{i}: no source-reason candidates found')
        except Exception as exc:
            failures.append(f'#{i}: {type(exc).__name__}: {exc}')
    message = (f'{len(failures)} of {len(indices)} feedback searches did not yield candidates. '
               + failures[0]) if failures else ''
    return mistakes, revisions, message


def clear():
    with lock:
        summary.cache_clear()
        assets.cache_clear()
        discover.cache_clear()
