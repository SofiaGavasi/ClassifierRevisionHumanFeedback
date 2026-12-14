"""Shared Boolean feature conversion; original images and labels stay intact."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import numpy as np
from .shortcut_rules import shortcut_terms, truth_table, evaluate_rule
from .features import FeatureSpec, encode_boolean
from application_mnist.concept_patterns.miner import load_patterns, transform, pattern_mismatch_budget


def training_fingerprint(data):
    h = hashlib.sha256()
    for key in ('train_images', 'train_features', 'train_labels', 'train_digit_labels', 'train_source_indices'):
        if key in data:
            h.update(np.ascontiguousarray(data[key]).tobytes())
    return h.hexdigest()


def apply_representation(data, dictionary=None, mode='pixels', allow_external=False):
    if mode == 'pixels':
        if data['metadata'].get('representation', {}).get('mode', 'pixels') != 'pixels':
            raise ValueError('Expected original pixel dataset')
        return data
    if mode not in ('concepts', 'hybrid') or dictionary is None:
        raise ValueError('Choose concepts or hybrid and supply a dictionary')
    if data['metadata'].get('representation', {}).get('mode', 'pixels') != 'pixels':
        raise ValueError('Convert from original pixel data only')
    path = Path(dictionary)
    if path.is_dir():
        path = path / 'concepts.json'
    settings, patterns, _ = load_patterns(path)
    doc = json.loads(path.read_text(encoding='utf-8'))
    provenance = doc.get('provenance', {})
    spec = FeatureSpec(**data['metadata']['feature_spec'])
    if list(data['feature_names']) != spec.feature_names():
        raise ValueError('Expected row-major pixel feature names')
    if settings.grid_size != spec.grid_size:
        raise ValueError('Dictionary grid does not match data')
    if provenance.get('feature_spec') != asdict(spec):
        raise ValueError('Dictionary preprocessing is missing or differs; regenerate using discovery CLI')
    if not allow_external and provenance.get('training_fingerprint') != training_fingerprint(data):
        raise ValueError('Dictionary was not mined on this training split; use matching data or explicitly allow an audited external dictionary')
    if not patterns:
        raise ValueError('Empty concept dictionary')
    details = data['metadata'].get('scenario_details', {})
    if details.get('include_shortcut_concept', False):
        expected = set(shortcut_terms(details))
        actual = {p.literals for p in patterns if pattern_mismatch_budget(p, settings) == 0
                  and p.origin == 'synthetic_shortcut'}
        if not expected or actual != expected:
            raise ValueError('Dictionary lacks the required exact shortcut concept(s); regenerate it or disable explicit cue inclusion')
    elif details.get('include_shortcut_concept') is False and any(p.origin == 'synthetic_shortcut' for p in patterns):
        raise ValueError('Explicit shortcut concept disabled; regenerate the dictionary without it')
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    definitions = {'feature_spec': asdict(spec),
                   'patterns': [[p.literals, pattern_mismatch_budget(p, settings)] for p in patterns]}
    definition_id = hashlib.sha256(json.dumps(definitions, sort_keys=True).encode()).hexdigest()
    names = [f'concept_{definition_id[:12]}_{i+1:03d}' for i in range(len(patterns))]
    result = dict(data)
    metadata = dict(data['metadata'])
    metadata['representation'] = {'mode': mode, 'dictionary_sha256': digest,
                                  'definition_sha256': definition_id, 'dictionary': doc, 'external_allowed': allow_external}
    result['metadata'] = metadata
    result['feature_names'] = np.asarray((spec.feature_names() if mode == 'hybrid' else []) + names)
    metadata['n_features'] = len(result['feature_names'])
    for split in ('train', 'val', 'test'):
        for suffix in ('', '_clean'):
            key = f'{split}{suffix}_features'
            if key not in data:
                continue
            pixels = data[key]
            result[f'{split}{suffix}_pixel_features'] = pixels
            concepts = transform(pixels, patterns, settings)
            result[key] = np.column_stack((pixels, concepts)) if mode == 'hybrid' else concepts
    return result


def transform_pixels(pixels, data):
    """Transform Boolean grid rows using the embedded dictionary."""
    from application_mnist.concept_patterns.miner import PatternSettings, matches
    pixels = np.asarray(pixels, dtype=np.uint8)
    rep = data['metadata'].get('representation', {})
    if rep.get('mode', 'pixels') == 'pixels':
        return pixels
    doc = rep['dictionary']
    settings = PatternSettings(**doc['settings'])
    concepts = np.column_stack([matches(pixels, p['literals'], pattern_mismatch_budget(p, settings))
                                for p in doc['patterns']]).astype(np.uint8)
    return np.column_stack((pixels, concepts)) if rep['mode'] == 'hybrid' else concepts


def encode_for_dataset(images, data):
    """Apply the embedded feature definition to new raw images."""
    spec = FeatureSpec(**data['metadata']['feature_spec'])
    return transform_pixels(encode_boolean(images, spec), data)


def prepare_representation(data, mode, dictionary_dir, settings=None, dictionary=None):
    """Shared experiment entry: reuse a dictionary or mine on this training split."""
    current = data['metadata'].get('representation', {}).get('mode', 'pixels')
    if current != 'pixels':
        if mode not in ('pixels', current) or dictionary is not None:
            raise ValueError('Already converted; start from pixel data to change the representation')
        return data
    if mode == 'pixels':
        return data
    if dictionary is None:
        from application_mnist.concept_patterns.discover import discover
        from application_mnist.concept_patterns.miner import PatternSettings
        options = dict(settings or {})
        target_class = options.pop('target_class', None)
        options['grid_size'] = data['metadata']['feature_spec']['grid_size']

        dictionary = discover(
            data, PatternSettings(**options), dictionary_dir,
            target=target_class
        )
    return apply_representation(data, dictionary, mode)


def features_touching_pixels(data, pixels):
    """Find features whose definitions reference any of the specified grid cells."""
    pixels = set(map(int, pixels))
    rep = data['metadata'].get('representation', {})
    mode = rep.get('mode', 'pixels')
    if mode == 'pixels':
        return sorted(pixels)
    offset = data['metadata']['feature_spec']['grid_size'] ** 2 if mode == 'hybrid' else 0
    indices = sorted(pixels) if offset else []
    indices.extend(offset + i for i, p in enumerate(rep['dictionary']['patterns'])
                   if any(cell in pixels for cell, _ in p['literals']))
    return indices


def flip_pixel_features(data, split, cells):
    """Change the underlying pixels and recompute all dependent concept features."""
    X = data.get(f'{split}_pixel_features', data[f'{split}_features']).copy()
    X[:, cells] = 1 - X[:, cells]
    return transform_pixels(X, data)


def shortcut_feature_indices(data):
    """Direct marker features only; excludes ordinary concepts merely touching the cue."""
    cells = data['metadata'].get('scenario_details', {}).get('marker_feature_indices', [])
    rep = data['metadata'].get('representation', {})
    mode = rep.get('mode', 'pixels')
    if mode == 'pixels': return list(cells)
    offset = data['metadata']['feature_spec']['grid_size'] ** 2 if mode == 'hybrid' else 0
    indices = list(cells) if offset else []
    indices.extend(offset+i for i,p in enumerate(rep['dictionary']['patterns'])
                   if p.get('origin') == 'synthetic_shortcut')
    return indices


def flip_shortcut_rule(data, split):
    """Change a minimum number of cue bits to reverse the planted rule.

    Among equally near assignments, choose the first lexicographic one. Recompute
    every concept from the altered Boolean pixels. This is a deterministic
    intervention, not an exhaustive measure of dependence on all cue patterns.
    """
    details = data['metadata']['scenario_details']
    groups = details.get('cue_feature_groups') or [details['marker_feature_indices']]
    rule = details.get('shortcut_rule', 'single')
    X = data.get(f'{split}_pixel_features', data[f'{split}_features']).copy()
    bits = np.column_stack([np.all(X[:, group] == 1, axis=1) for group in groups]).astype(np.uint8)
    values = evaluate_rule(bits, rule)
    rows, outcomes = truth_table(rule)
    distances = np.sum(bits[:,None,:] != rows[None,:,:], axis=2)
    distances[values[:,None] == outcomes[None,:]] = len(groups)+1
    target = rows[np.argmin(distances, axis=1)]
    for i, group in enumerate(groups):
        X[:, group] = target[:,i,None]
    return transform_pixels(X, data)
