"""Descriptive diagnostics, not a measure of human interpretability."""
from dataclasses import replace
from itertools import combinations
import numpy as np
from .miner import mine_patterns, transform
from .search_strategies import jaccard, region


STRATEGIES = ('global_beam', 'local_search', 'random_restart',
              'spatial_beam', 'diversity_beam', 'hybrid_beam')


def pattern_statistics(result, X_target, X_other):
    patterns, settings = result.patterns, result.settings
    X = np.concatenate((X_target, X_other))
    if not patterns:
        return {'patterns': 0, 'mean_size': 0, 'mean_contrast': None,
                'mean_activation_jaccard': None, 'mean_literal_jaccard': None,
                'covered_regions': 0, 'covered_cells': 0}
    A = transform(X, patterns, settings).astype(bool)
    contrasts = A[:len(X_target)].mean(axis=0) - A[len(X_target):].mean(axis=0)
    literal_overlap, activation_overlap = [], []
    for i, j in combinations(range(len(patterns)), 2):
        literal_overlap.append(jaccard(patterns[i].literals, patterns[j].literals))
        activation_overlap.append(np.count_nonzero(A[:, i] & A[:, j]) /
                                  max(1, np.count_nonzero(A[:, i] | A[:, j])))
    return {'patterns': len(patterns), 'mean_size': float(np.mean([p.size for p in patterns])),
            'mean_contrast': float(contrasts.mean()),
            'mean_activation_jaccard': float(np.mean(activation_overlap)) if activation_overlap else None,
            'mean_literal_jaccard': float(np.mean(literal_overlap)) if literal_overlap else None,
            'covered_regions': len({region(p.literals, settings.grid_size, settings.spatial_bins) for p in patterns}),
            'covered_cells': len({i for p in patterns for i, _ in p.literals})}


def compare_strategies(X_target, X_other, settings, validation=None, strategies=STRATEGIES):
    """Same input, scoring and candidate cap; only the search policy changes."""
    rows, results = [], {}
    for strategy in strategies:
        result = mine_patterns(X_target, X_other, replace(settings, search_strategy=strategy))
        results[strategy] = result
        row = dict(strategy=strategy, evaluated=result.evaluated_candidates,
                   seconds=result.elapsed_seconds, complete=result.search_complete)
        row.update(pattern_statistics(result, X_target, X_other))
        if validation is not None:
            row.update({f'val_{k}': v for k, v in pattern_statistics(result, *validation).items()})
        rows.append(row)
    return rows, results
