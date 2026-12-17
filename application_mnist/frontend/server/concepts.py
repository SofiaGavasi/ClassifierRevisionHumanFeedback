"""Local concept workbench. All support statistics use the training split only."""
from collections import OrderedDict
from dataclasses import asdict
from tempfile import TemporaryDirectory
from threading import RLock
import shutil
from functools import lru_cache
from pathlib import Path
from uuid import uuid4
import json
import re

import numpy as np
from fastapi import APIRouter, HTTPException
from application_mnist.data.features import FeatureSpec
from application_mnist.data.pipeline import BinaryTask, prepare_dataset, load_prepared, save_prepared
from application_mnist.data.representations import training_fingerprint, apply_representation
from application_mnist.concept_patterns.miner import PatternSettings, ConceptPattern, MiningResult, matches, _compactness, _score
from application_mnist.concept_patterns.discover import discover, save_dictionary
from application_mnist.concept_patterns.data import class_names

router = APIRouter(prefix='/api/concepts')
ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / 'outputs' / 'concept_patterns'

# Local, bounded draft cache. Drafts are not visible in the saved catalog.
# Retain the exact source data and mining artifacts so saving never mines again.
PREVIEW_LIMIT = 4
_PREVIEWS = OrderedDict()
_PREVIEW_LOCK = RLock()


def files_named(name):
    for folder in (ROOT / 'outputs', ROOT / 'experiments', ROOT / 'data' / 'processed'):
        if folder.exists():
            yield from folder.rglob(name)


def checked_path(value, filename=None):
    path = (ROOT / value).resolve()
    if not path.is_relative_to(ROOT.resolve()) or not path.is_file() or (filename and path.name != filename):
        raise ValueError('Unknown file')
    return path


def pixel_data(data):
    rep = data['metadata'].get('representation', {})
    if rep.get('mode', 'pixels') == 'pixels':
        return data
    result = dict(data)
    spec = FeatureSpec(**data['metadata']['feature_spec'])
    result['metadata'] = dict(data['metadata'], representation={'mode': 'pixels'}, n_features=spec.n_features)
    result['feature_names'] = np.asarray(spec.feature_names())
    for key in data:
        if key.endswith('_pixel_features'):
            result[key.replace('_pixel_features', '_features')] = data[key]
    return result


def matching_data(path, doc):
    fingerprint = doc.get('provenance', {}).get('training_fingerprint')
    if not fingerprint:
        return None
    # Prefer the dictionary's own exports; then the surrounding experiment's assets.
    candidates = list(path.parent.glob('*.npz'))
    for parent in (path.parent.parent, path.parent.parent.parent):
        if parent.is_relative_to(ROOT) and parent != ROOT:
            for sub in ('prepared', 'assets'):
                candidates.extend((parent / sub).rglob('*.npz'))
    candidates.extend(files_named('*.npz'))
    for candidate in dict.fromkeys(candidates):
        try:
            with np.load(candidate, allow_pickle=False) as archive:
                meta = json.loads(str(archive['metadata_json'].item()))
            if meta.get('feature_spec') != doc['provenance'].get('feature_spec'):
                continue
            embedded = meta.get('representation', {}).get('dictionary', {})
            known = embedded.get('provenance', {}).get('training_fingerprint')
            if known and known != fingerprint:
                continue
            data = pixel_data(load_prepared(candidate))
            if training_fingerprint(data) == fingerprint:
                return data
        except (ValueError, KeyError, OSError):
            continue
    return None


@lru_cache(maxsize=1)
def raw():
    from application_mnist.data.mnist_io import load_mnist
    return load_mnist()


# A bounded cache avoids sending image matrices to the browser on every brush stroke.
@lru_cache(maxsize=6)
def dataset(config_json):
    config = json.loads(config_json)
    if config.get('prepared'):
        return pixel_data(load_prepared(checked_path(config['prepared'])))
    task = BinaryTask(**config['task'])
    spec = FeatureSpec(grid_size=int(config['grid']), threshold=float(config['threshold']))
    return prepare_dataset(raw(), task=task, features=spec,
                           train_limit=int(config['train_limit']), test_limit=int(config['test_limit']),
                           seed=int(config['seed']), val_fraction=float(config['val_fraction']))


def get_data(config):
    return dataset(json.dumps(config, sort_keys=True))


def averages(data):
    X, y = data['train_features'], data['train_labels']
    names = class_names(data)
    return [{'label': label, 'name': names[label], 'count': int((y == label).sum()),
             'average': X[y == label].mean(axis=0).tolist()} for label in (0, 1)]


def clean_pattern(pattern, grid):
    cells = pattern.get('literals', [])
    if not cells or len(cells) > grid ** 2:
        raise ValueError('Draw at least one cell')
    if any(len(pair) != 2 or not isinstance(pair[0], int) or not 0 <= pair[0] < grid ** 2 or pair[1] not in (0, 1) for pair in cells):
        raise ValueError('Invalid cell')
    if len({i for i, _ in cells}) != len(cells):
        raise ValueError('Duplicate cells')
    group = pattern.get('group', 1)
    if group not in (0, 1):
        raise ValueError('Invalid class')
    return tuple(sorted((i, int(v)) for i, v in cells)), group


def count_by_class(mask, y):
    return [{'count': int((mask & (y == label)).sum()), 'total': int((y == label).sum())} for label in (0, 1)]


def statistics(data, patterns, selected, draft, tolerance):
    X, y = data['train_features'], data['train_labels']
    grid = data['metadata']['feature_spec']['grid_size']
    def activation(p):
        literals, _ = clean_pattern(p, grid)
        # Shared absolute tolerance; a concept must require at least one match.
        return matches(X, literals, min(tolerance, len(literals) - 1))
    masks = [activation(p) for p in patterns]
    chosen = [masks[i] for i in selected if 0 <= i < len(masks)]
    return {'individual': [count_by_class(m, y) for m in masks],
            'draft': count_by_class(activation(draft), y) if draft and draft.get('literals') else None,
            'any': count_by_class(np.logical_or.reduce(chosen), y) if chosen else None,
            'all': count_by_class(np.logical_and.reduce(chosen), y) if chosen else None}


def new_folder(name):
    slug = re.sub(r'[^A-Za-z0-9_-]+', '_', name).strip('_')[:80] or 'dictionary'
    return OUTPUT / f'{slug}_{uuid4().hex[:8]}'


def export(data, path):
    dest = path.parent / 'concepts.npz'
    save_prepared(apply_representation(data, path, 'concepts'), dest)
    return {'dictionary': str(path.relative_to(ROOT)), 'dataset': str(dest.relative_to(ROOT))}


def save_manual(data, patterns, tolerance, name):
    grid = data['metadata']['feature_spec']['grid_size']
    clean = [clean_pattern(p, grid) for p in patterns]
    if not clean or len({p for p, _ in clean}) != len(clean):
        raise ValueError('Add distinct concepts before saving')
    smallest = min(len(p) for p, _ in clean)
    # The existing format uses one shared mismatch rule, not per-concept tolerances.
    if not 0 <= tolerance < smallest:
        raise ValueError('Tolerance must be smaller than every concept')
    settings = PatternSettings(grid_size=grid, min_literals=smallest,
                               max_literals=max(len(p) for p, _ in clean), min_ink_literals=1,
                               max_blank_literals=max(len(p) for p, _ in clean), max_mismatches=tolerance)
    X, y = data['train_features'], data['train_labels']
    # Preserve the drawing order (including interleaved class assignments).
    results, groups = [], []
    for literals, label in clean:
        mask = matches(X, literals, tolerance)
        target = float(mask[y == label].mean())
        other = float(mask[y != label].mean())
        exact = float(matches(X[y == label], literals, 0).mean())
        pattern = ConceptPattern(literals, target, other, exact, target-other,
                                 _compactness(literals, grid), _score(settings, literals, target, other, exact))
        results.append(MiningResult([pattern], settings, None, int((y == label).sum()),
                                    int((y != label).sum()), 0, 0, 1, [], False, False, False))
        groups.append(label)
    path = save_dictionary(data, results, new_folder(name), groups)
    doc = json.loads(path.read_text(encoding='utf-8'))
    doc['provenance']['discovery_method'] = 'handcrafted'
    path.write_text(json.dumps(doc, indent=2), encoding='utf-8')
    (path.parent / 'metadata.json').write_text(json.dumps(doc['provenance'], indent=2), encoding='utf-8')
    return export(data, path)


def fail(exc):
    raise HTTPException(400, str(exc)) from exc


@router.get('/catalog')
def catalog():
    return {'dictionaries': sorted(str(p.relative_to(ROOT)) for p in files_named('concepts.json')),
            'datasets': sorted(str(p.relative_to(ROOT)) for p in files_named('*.npz')),
            'defaults': asdict(PatternSettings())}


@router.post('/dataset')
def prepare(body: dict):
    try:
        data = get_data(body)
        return {'grid': data['metadata']['feature_spec']['grid_size'], 'classes': averages(data),
                'task': data['metadata'].get('task_name')}
    except (ValueError, KeyError, OSError, RuntimeError) as exc:
        fail(exc)


@router.post('/sample')
def sample(body: dict):
    try:
        data = get_data(body['config'])
        label = body['label']
        if label not in (0, 1):
            raise ValueError('Invalid class')
        indices = np.flatnonzero(data['train_labels'] == label)
        if not len(indices):
            raise ValueError('No training images for this class')
        previous = body.get('previous')
        if len(indices) > 1:
            indices = indices[indices != previous]
        index = int(np.random.default_rng().choice(indices))
        return {'index': index, 'label': label,
                'pixels': data['train_features'][index].astype(int).tolist()}
    except (ValueError, KeyError, OSError, RuntimeError) as exc:
        fail(exc)


def dictionary_view(doc, data):
    """Use exactly the same visualization payload for drafts and saved dictionaries."""
    from application_mnist.concept_patterns.miner import pattern_mismatch_budget
    settings = PatternSettings(**doc['settings'])
    patterns = []
    groups = doc.get('pattern_groups', [None] * len(doc['patterns']))
    for i, p in enumerate(doc['patterns']):
        tolerance = pattern_mismatch_budget(p, settings)
        mask = matches(data['train_features'], p['literals'], tolerance) if data is not None else None
        counts = count_by_class(mask, data['train_labels']) if mask is not None else None
        patterns.append(dict(p, group=groups[i], tolerance=tolerance, stats=counts))
    return {'grid': settings.grid_size, 'patterns': patterns,
            'classes': averages(data) if data is not None else [],
            'provenance': doc.get('provenance', {}), 'settings': doc['settings'],
            'summary': doc.get('summary', {})}


@router.post('/load')
def load(body: dict):
    try:
        path = checked_path(body['path'], 'concepts.json')
        doc = json.loads(path.read_text(encoding='utf-8'))
        return dictionary_view(doc, matching_data(path, doc))
    except (ValueError, KeyError, OSError, RuntimeError) as exc:
        fail(exc)


@router.post('/stats')
def stats(body: dict):
    try:
        tolerance = int(body.get('tolerance', 0))
        if tolerance < 0:
            raise ValueError('Negative tolerance')
        return statistics(get_data(body['config']), body['patterns'], body['selected'], body.get('draft'), tolerance)
    except (ValueError, KeyError, OSError, RuntimeError) as exc:
        fail(exc)


def discovery_inputs(body):
    data = get_data(body['config'])
    options = dict(body['settings'], grid_size=data['metadata']['feature_spec']['grid_size'])
    target = body.get('target')
    if target not in (None, 0, 1):
        raise ValueError('Invalid target class')
    return data, PatternSettings(**options), target


@router.post('/generate')
def generate(body: dict):
    # Keep the original one-step API for backwards compatibility.
    try:
        data, settings, target = discovery_inputs(body)
        path = discover(data, settings, new_folder(body.get('name', 'automatic')), target=target)
        return export(data, path)
    except (ValueError, KeyError, OSError, RuntimeError, TypeError) as exc:
        fail(exc)


@router.post('/preview')
def preview(body: dict):
    try:
        data, settings, target = discovery_inputs(body)
        # Reuse the canonical exporter (including deduplication, explicit shortcut
        # concepts, per-pattern tolerances and provenance), but never write into
        # the saved catalog. Scratch files are removed before the response.
        with TemporaryDirectory(prefix='concept_preview_') as scratch:
            path = discover(data, settings, Path(scratch), target=target)
            doc = json.loads(path.read_text(encoding='utf-8'))
            view = dictionary_view(doc, data)
            artifacts = {p.name: p.read_bytes() for p in path.parent.iterdir() if p.is_file()}
        key = uuid4().hex
        with _PREVIEW_LOCK:
            _PREVIEWS[key] = (data, artifacts)
            # Replace the previous draft only after the new discovery succeeds.
            previous = body.get('previous_preview_id')
            if isinstance(previous, str):
                _PREVIEWS.pop(previous, None)
            while len(_PREVIEWS) > PREVIEW_LIMIT:
                _PREVIEWS.popitem(last=False)
        return dict(view, preview_id=key)
    except (ValueError, KeyError, OSError, RuntimeError, TypeError) as exc:
        fail(exc)


@router.post('/save-preview')
def save_preview(body: dict):
    try:
        key = body['preview_id']
        with _PREVIEW_LOCK:
            if not isinstance(key, str) or key not in _PREVIEWS:
                raise HTTPException(410, 'Preview expired or already saved. Generate patterns again.')
            data, artifacts = _PREVIEWS[key]
            # Use a compact name to avoid excessive Windows path lengths.
            folder = new_folder(str(body.get('name', 'automatic'))[:40])
            folder.mkdir(parents=True, exist_ok=False)
            try:
                for name, contents in artifacts.items():
                    (folder / name).write_bytes(contents)
                result = export(data, folder / 'concepts.json')
            except Exception:
                # A failed export must not leave a partially saved dictionary.
                shutil.rmtree(folder, ignore_errors=True)
                raise
            _PREVIEWS.pop(key)
        return result
    except (ValueError, KeyError, OSError, RuntimeError, TypeError) as exc:
        fail(exc)


@router.post('/discard-preview')
def discard_preview(body: dict):
    key = body.get('preview_id')
    if isinstance(key, str):
        with _PREVIEW_LOCK:
            _PREVIEWS.pop(key, None)
    return {'discarded': True}


@router.post('/save')
def save(body: dict):
    try:
        return save_manual(get_data(body['config']), body['patterns'], int(body.get('tolerance', 0)), body.get('name', 'manual'))
    except (ValueError, KeyError, OSError, RuntimeError) as exc:
        fail(exc)
