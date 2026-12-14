"""Turn a saved decision-tree bundle into a cached revision experiment."""

import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from threading import Lock

import joblib
import numpy as np

from application_mnist.data.pipeline import load_prepared
from application_mnist.decision_tree.training import split_metrics, validate_prepared
from application_mnist.experiments.rule_failure import run_failure_experiment

PREFIX = 'notebook--'
FILES = ('models.csv', 'mistakes.csv', 'revisions.csv', 'settings.json')
SEARCH = dict(mistakes_limit=20, max_models=48, max_reasons=40,
              max_queries_per_model=1000, max_sdd_elements=150000)
lock = Lock()


def bundles(root):
    folder = root / 'application_mnist' / 'decision_tree' / 'outputs'
    if not folder.is_dir():
        return {}
    return {PREFIX + p.name: p for p in sorted(folder.iterdir())
            if p.is_dir() and (p / 'model_info.json').is_file()
            and (p / 'decision_tree.joblib').is_file()}


def dataset_path(root, bundle):
    path = bundle / 'data.npz'
    if path.is_file():
        return path
    # Older pixel exports did not include their prepared dataset.
    path = root / 'application_mnist' / 'data' / 'processed' / (bundle.name + '.npz')
    if path.is_file():
        return path
    raise ValueError('Matching dataset missing. Re-export the tree with the updated training.py, or copy its exact prepared dataset to data.npz in the model folder.')


def cache_folder(root, outputs):
    # Keep temporary writes away from OneDrive on Windows.
    override = os.environ.get('MNIST_NOTEBOOK_CACHE')
    if override:
        folder = Path(override).expanduser().resolve()
    elif os.name == 'nt':
        local = Path(os.environ.get('LOCALAPPDATA') or tempfile.gettempdir())
        folder = local / 'ClassifierRevisionHumanFeedback' / 'notebook_cache'
    else:
        return outputs / '.notebook_cache'
    # Keep separate repositories and output configurations isolated.
    identity = json.dumps([str(root.resolve()), str(outputs.resolve())])
    return folder / hashlib.sha256(identity.encode()).hexdigest()[:16]


def cache_path(root, outputs, run):
    bundle = bundles(root).get(run)
    if bundle is None:
        raise ValueError('Unknown notebook model')
    data_path = dataset_path(root, bundle)
    # Include file identity and modification times, plus search settings.
    files = [bundle / 'model_info.json', bundle / 'decision_tree.joblib', data_path]
    key = [(str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns) for p in files]
    digest = hashlib.sha256(json.dumps([key, SEARCH, 1], sort_keys=True).encode()).hexdigest()[:24]
    return cache_folder(root, outputs) / digest


def load_bundle(root, bundle, *, verify_test=True):
    info = json.loads((bundle / 'model_info.json').read_text(encoding='utf-8'))
    data = load_prepared(dataset_path(root, bundle))
    validate_prepared(data)
    model = joblib.load(bundle / 'decision_tree.joblib')  # trusted local export only
    if list(map(str, data['feature_names'])) != info['feature_names']:
        raise ValueError('Dataset feature names differ from the saved model')
    if data['metadata'].get('task_name') != info['task'] or data['metadata']['feature_spec'] != info['encoding']:
        raise ValueError('Dataset task or encoding differs from the saved model')
    if data['metadata'].get('representation', {'mode': 'pixels'}) != info.get('representation', {'mode': 'pixels'}):
        raise ValueError('Dataset representation differs from the saved model')
    if model.n_features_in_ != len(data['feature_names']):
        raise ValueError('Saved model feature count differs from dataset')
    for split, key in [('train', 'train_metrics'), ('val', 'validation_metrics'), ('test', 'test_metrics')]:
        if split == 'test' and not verify_test:
            continue
        expected = info.get(key)
        if expected and 'accuracy' in expected:
            actual = split_metrics(model, data, split)
            if actual['n'] != expected.get('n', actual['n']) or not np.isclose(actual['accuracy'], expected['accuracy'], rtol=0, atol=1e-10):
                raise ValueError(f'Saved model {split} metrics do not match dataset')
    return model, data, info


def prepare(root, outputs, run):
    with lock:
        destination = cache_path(root, outputs, run)
        if all((destination / f).is_file() for f in FILES):
            return destination
        bundle = bundles(root)[run]
        model, data, info = load_bundle(root, bundle)
        data['metadata'] = dict(data['metadata'], scenario='notebook_model', scenario_details={})
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = Path(tempfile.mkdtemp(prefix='building-', dir=destination.parent))
        try:
            config = info['settings']
            run_failure_experiment(data, temporary, model_name='saved_tree',
                max_depth=config.get('max_depth'), min_leaf=config.get('min_samples_leaf', 1),
                seed=config.get('seed', 10), saved_model=model, **SEARCH)
            # Refuse to publish a cache if the source changed mid-search.
            if cache_path(root, outputs, run) != destination:
                raise ValueError('Model or dataset changed during revision search; select it again')
            if not all((temporary / f).is_file() for f in FILES):
                raise ValueError('Revision experiment did not produce all tables')
            if destination.exists():
                shutil.rmtree(destination)
            temporary.rename(destination)
        finally:
            if temporary.exists():
                shutil.rmtree(temporary)
        return destination
