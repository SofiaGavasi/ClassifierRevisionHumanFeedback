"""Pure helpers for the MNIST visual-revision workbench.

Terms are lists of (feature index, required Boolean value). No model labels
are inspected by these functions. Candidate PIs originate in experiment CSVs.
"""

import json
import numpy as np


def parse_term(value):
    term = json.loads(value) if isinstance(value, str) else value
    if not isinstance(term, (list, tuple)):
        raise ValueError('Reason must be a list of literals')
    result = tuple((int(i), bool(v)) for i, v in term)
    if len(set(i for i, _ in result)) != len(result):
        raise ValueError('Repeated feature index in reason')
    return result


def matches(X, term):
    X = np.asarray(X)
    result = np.ones(len(X), dtype=bool)
    for i, value in term:
        result &= X[:, i] == int(value)
    return result


def weaken(source, image_features):
    x = np.asarray(image_features)
    kept = tuple((i, v) for i, v in source if int(x[i]) == int(v))
    removed = tuple((i, v) for i, v in source if int(x[i]) != int(v))
    return kept, removed


def annotate(term, grid):
    return [{'index': int(i), 'row': int(i // grid), 'col': int(i % grid),
             'requiresInk': bool(v)} for i, v in term]


def overlap_rank(candidates, marked):
    """Only a spatial preference; not a benefit/risk prediction.

    Return all candidates so zero-overlap cases cannot silently select an
    unrelated repair. No labels or measured generalization enter ranking.
    """
    selected = set(int(i) for i in marked)
    ranked = []
    for candidate in candidates:
        blocking = {int(i) for i, _ in candidate['removed']}
        ranked.append({**candidate, 'matched': len(blocking & selected),
                       'blocking_total': len(blocking),
                       'matching_indices': sorted(blocking & selected)})
    ranked.sort(key=lambda c: (-c['matched'], c['blocking_total'], c['index']))
    return ranked


def choose_diverse(X, mask, count=4, anchor=None):
    """Deterministic farthest-first representative real samples (unlabeled)."""
    X = np.asarray(X, dtype=np.uint8)
    indices = np.flatnonzero(mask)
    if len(indices) == 0:
        return []
    if len(indices) <= count:
        return [int(i) for i in indices]
    vectors = X[indices]
    if anchor is None:
        first = 0
    else:
        # Begin with a nearby example, then diversify.
        first = int(np.argmin(np.count_nonzero(vectors != anchor, axis=1)))
    picked = [first]
    nearest = np.count_nonzero(vectors != vectors[first], axis=1)
    for _ in range(min(count, len(indices)) - 1):
        nearest[picked] = -1
        choice = int(np.argmax(nearest))
        picked.append(choice)
        nearest = np.minimum(np.maximum(nearest, 0), np.count_nonzero(vectors != vectors[choice], axis=1))
    return [int(indices[i]) for i in picked]


def completions(train_features, source, kept, removed, count=4, seed=0):
    """Construct *synthetic* Boolean completions; these are not real digits.

    The relaxed completions intentionally violate at least one source literal
    while satisfying all kept literals. Both families share donor distribution.
    """
    X = np.asarray(train_features, dtype=np.uint8)
    if len(X) == 0:
        return [], []
    rng = np.random.default_rng(seed)
    donor_ids = rng.choice(len(X), size=min(count, len(X)), replace=False)
    old, relaxed = [], []
    for idx in donor_ids:
        before, after = X[idx].copy(), X[idx].copy()
        for i, value in source:
            before[i] = int(value)
        for i, value in kept:
            after[i] = int(value)
        # Ensure the relaxed example demonstrates the newly permitted branch.
        for i, value in removed:
            after[i] = int(not value)
        old.append(before.astype(int).tolist())
        relaxed.append(after.astype(int).tolist())
    return old, relaxed


def revised_predict(old_predictions, X, desired, kept):
    pred = np.asarray(old_predictions, dtype=np.uint8).copy()
    pred[matches(X, kept)] = int(desired)
    return pred


def verify_candidate(candidate, x):
    source = candidate['source']
    kept, removed = weaken(source, x)
    if set(kept) != set(candidate['kept']) or set(removed) != set(candidate['removed']):
        raise ValueError('Stored source/weakening does not agree with image features')
    if not matches(np.asarray(x)[None, :], kept)[0] or not removed:
        raise ValueError('Candidate does not correct this image')
