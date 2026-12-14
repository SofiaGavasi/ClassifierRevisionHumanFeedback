"""Mine reusable Boolean concept dictionaries from prepared training data."""
import argparse
import csv
import json
import numpy as np
from dataclasses import asdict, replace
from pathlib import Path
from .miner import (PatternSettings, ConceptPattern, mine_patterns, save_patterns,
                    matches, pattern_mismatch_budget)
from application_mnist.data.shortcut_rules import shortcut_terms
from application_mnist.data.pipeline import load_prepared, save_prepared
from application_mnist.data.representations import apply_representation, training_fingerprint


def save_dictionary(data, results, output_dir, groups, group_kind='binary'):
    """Export the actual selected patterns, without mining them a second time."""
    if not results or len(groups) != len(results):
        raise ValueError('Provide a label for each mining result')
    if any(r.settings != results[0].settings for r in results):
        raise ValueError('All groups must use the same mining settings')
    if data['metadata'].get('representation', {}).get('mode', 'pixels') != 'pixels':
        raise ValueError('Expected original pixel data')
    if results[0].settings.grid_size != data['metadata']['feature_spec']['grid_size']:
        raise ValueError('Settings grid must match prepared dataset')
    # Class-specific support/contrast are retained with their originating group.
    pool = {}
    for group, result in zip(groups, results):
        for p in result.patterns:
            pool.setdefault(p.literals, (p, int(group)))
    # A controlled synthetic experiment can explicitly expose its visual cue.
    # This is not a discovered pattern, and is exempt from mining size/support limits.
    details = data['metadata'].get('scenario_details', {})
    if details.get('include_shortcut_concept', False):
        terms = shortcut_terms(details)
        if not terms:
            raise ValueError('Missing shortcut concept footprint')
        for literals in terms:
            cells = [i for i, _ in literals]
            if min(cells) < 0 or max(cells) >= results[0].settings.grid_size ** 2:
                raise ValueError('Invalid shortcut concept footprint')
            X, y = data['train_features'], data['train_labels']
            active = matches(X, literals, 0)
            target_support = float(active[y == 1].mean())
            other_support = float(active[y == 0].mean())
            grid = results[0].settings.grid_size
            rows, cols = zip(*(divmod(i, grid) for i in cells))
            compactness = len(cells)/((max(rows)-min(rows)+1)*(max(cols)-min(cols)+1))
            pool[literals] = (ConceptPattern(literals, target_support, other_support,
                target_support, target_support-other_support, compactness, 0.,
                mismatch_override=0, origin='synthetic_shortcut'), 1)
    if not pool:
        raise ValueError('No concepts selected; relax support, contrast or size constraints')
    patterns = [p for p, _ in pool.values()]
    sources = [group for _, group in pool.values()]
    first = replace(results[0], patterns=patterns, target_digit=None)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = save_patterns(first, out / 'concepts.json')
    doc = json.loads(path.read_text(encoding='utf-8'))
    doc['provenance'] = {'feature_spec': data['metadata']['feature_spec'],
                         'training_fingerprint': training_fingerprint(data),
                         'task': data['metadata'].get('task'),
                         'group_kind': group_kind, 'groups': list(map(int, groups))}
    doc['class_searches'] = [dict(r.summary(), group=int(group)) for group, r in zip(groups, results)]
    doc['summary'] = {'selected_patterns': len(pool),
                      'evaluated_candidates': sum(r.evaluated_candidates for r in results),
                      'search_complete': all(r.search_complete for r in results),
                      'explicit_shortcut_patterns': sum(p.origin == 'synthetic_shortcut' for p in patterns)}
    doc['pattern_groups'] = sources
    path.write_text(json.dumps(doc, indent=2), encoding='utf-8')
    for name, payload in [('settings', asdict(first.settings)), ('metadata', doc['provenance']),
                          ('search_statistics', doc['class_searches'])]:
        (out / (name + '.json')).write_text(json.dumps(payload, indent=2), encoding='utf-8')
    with (out / 'concept_statistics.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)
        writer.writerow(['concept', 'group', 'size', 'mismatch_budget', 'target_support',
                         'other_support', 'exact_support', 'contrast', 'compactness', 'score', 'origin'])
        for i, (p, group) in enumerate(pool.values(), 1):
            writer.writerow([i, group, p.size, pattern_mismatch_budget(p, first.settings), p.target_support,
                             p.other_support, p.exact_support, p.contrast, p.compactness, p.score, p.origin or 'mined'])
    return path


def discover(data, settings, output_dir, target=None):
    if data['metadata'].get('representation', {}).get('mode', 'pixels') != 'pixels':
        raise ValueError('Discovery requires a pixel dataset')
    if settings.grid_size != data['metadata']['feature_spec']['grid_size']:
        raise ValueError('Settings grid must match prepared dataset')
    X, y = data['train_features'], data['train_labels']
    groups = (0, 1) if target is None else (target,)
    results = [mine_patterns(X[y == label], X[y != label], settings) for label in groups]
    return save_dictionary(data, results, output_dir, groups)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', required=True, type=Path)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--settings', type=Path, help='JSON object of PatternSettings overrides')
    p.add_argument('--mode', choices=['concepts', 'hybrid'], default='concepts')
    p.add_argument('--target', type=int, choices=[0, 1])
    args = p.parse_args(argv)
    data = load_prepared(args.data)
    options = json.loads(args.settings.read_text()) if args.settings else {}
    options.setdefault('grid_size', data['metadata']['feature_spec']['grid_size'])
    settings = PatternSettings(**options)
    path = discover(data, settings, args.out, args.target)
    converted = apply_representation(data, path, args.mode)
    dest = args.out / f'{args.data.stem}_{args.mode}.npz'
    save_prepared(converted, dest)
    print('Dictionary:', path, '\nPrepared data:', dest)


if __name__ == '__main__':
    main()
