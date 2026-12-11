"""Visual/logical atlas derived from train images and already discovered source PIs.

Counts are descriptive, not probabilities of classifier correctness. Reason samples
are discovery-biased; do not identify their frequencies with all classifier PIs.
"""

from collections import defaultdict

import numpy as np


def build_atlas(train, train_labels, target_label, feature_row, candidates,
                all_sources, grid, clean_train=None, complete=False):
    X = np.asarray(train, dtype=np.uint8)
    y = np.asarray(train_labels,dtype=np.uint8)
    x = np.asarray(feature_row,dtype=np.uint8)
    n = grid*grid
    if X.ndim != 2 or X.shape[1] != n or len(y)!=len(X) or x.shape!=(n,):
        raise ValueError('Invalid atlas feature shapes')
    target = X[y==target_label]
    other = X[y!=target_label]
    if len(target)==0 or len(other)==0:
        raise ValueError('Atlas requires both training classes')
    ink = target.mean(axis=0)
    other_ink = other.mean(axis=0)
    clean_ink = (np.asarray(clean_train)[y==target_label].mean(axis=0)
                 if clean_train is not None else None)
    unique = sorted(set(tuple(sorted((int(i),bool(v)) for i,v in source))
                        for source in all_sources))
    req_ink = np.zeros(n)
    req_blank = np.zeros(n)
    for term in unique:
        for i,v in term:
            if not (0 <= i < n):
                raise ValueError('PI feature outside Boolean grid')
            (req_ink if v else req_blank)[i] += 1
    if unique:
        req_ink/=len(unique)
        req_blank/=len(unique)
    # A source PI condition demanding a feature value that is rare in the
    # target's observed training images signals an empirical/logical tension.
    tension = (req_ink*(1-ink) + req_blank*ink)
    groups = defaultdict(list)
    candidate_evidence = []
    for c in candidates:
        key = tuple(sorted((int(i),bool(v)) for i,v in c['removed']))
        groups[key].append(int(c['index']))
        evidence=[]
        for i,v in key:
            q = float(ink[i] if v else 1-ink[i])
            observed = float(ink[i] if x[i] else 1-ink[i])
            evidence.append({'index':i, 'row':i//grid,'col':i%grid,
                             'sourceRequiresInk':v, 'sourceRequirementFrequency':q,
                             'feedbackValueFrequency':observed,
                             'unusualRequirement':1-q})
        candidate_evidence.append({'candidateIndex':int(c['index']),
                                   'blockingCells':evidence,
                                   'meanSourceUnusualness':float(np.mean([e['unusualRequirement'] for e in evidence])) if evidence else 0.0})
    clusters=[]
    for key, ids in groups.items():
        clusters.append({'cells':[{'index':i,'row':i//grid,'col':i%grid,
                                   'sourceRequiresInk':v} for i,v in key],
                         'candidateIndices':ids, 'count':len(ids)})
    clusters.sort(key=lambda c:(-c['count'],c['cells'][0]['index'] if c['cells'] else -1))
    return {
        'grid':grid,'targetLabel':int(target_label), 'targetImageCount':len(target),
        'otherImageCount':len(other),'discoveredUniqueSourceReasons':len(unique),
        'completeForSelectedFeedback':bool(complete),
        'empiricalTargetInk':ink.tolist(), 'empiricalOtherInk':other_ink.tolist(),
        'cleanTargetInk':clean_ink.tolist() if clean_ink is not None else None,
        'sourcePIRequiresInk':req_ink.tolist(), 'sourcePIRequiresBlank':req_blank.tolist(),
        'sourcePITension':tension.tolist(),
        'clusters':clusters, 'candidateEvidence':candidate_evidence,
        'caveat':'PI frequencies describe DISTINCT SAVED source reasons for this model/target class, not all PIs. Class frequencies use labeled TRAIN images only. Incomplete searches/biased sampling can distort the map.'
    }


def concept_evidence(definitions, X, y, grid, sources, label):
    """One class, distinct saved source PIs; count each spatial cell once per PI."""
    unique = sorted(set(tuple(sorted(term)) for term in sources), key=lambda t: (len(t), t))
    n = grid * grid
    maps = {key: np.zeros(n) for key in ('all', 'active', 'inactive')}
    reasons = []
    for term in unique:
        cells = {'active': set(), 'inactive': set()}
        for i, value in term:
            if not 0 <= i < len(definitions):
                raise ValueError('PI feature outside dictionary')
            cells['active' if value else 'inactive'].update(c for c, _ in definitions[i]['cells'])
        for key, indices in [('all', cells['active'] | cells['inactive']), *cells.items()]:
            maps[key][list(indices)] += 1
        reasons.append([{'index': i, 'requiresInk': v} for i, v in term])
    rows = []
    for f in definitions:
        i = f['index']
        rows.append({**f, 'targetSupport': float(X[y == label, i].mean()),
                     'otherSupport': float(X[y != label, i].mean()),
                     'positivePI': sum((i, True) in t for t in unique) / max(1, len(unique)),
                     'negativePI': sum((i, False) in t for t in unique) / max(1, len(unique))})
    return {'reasons': reasons, 'featureRows': rows,
            'maps': {key: (values / max(1, len(unique))).tolist() for key, values in maps.items()},
            'discoveredUniqueSourceReasons': len(unique)}
