"""Query-efficient selection from a *fixed* family of unary revisions.

Only unlabeled Boolean features and baseline predictions enter this module.
Ground-truth labels arrive individually via answer(). The acquisition heuristic
is not an optimal policy. Confidence bounds apply to a fixed finite unlabeled
pool, under uniform without-replacement queries within each membership group.
"""

import json
from math import log, sqrt

import numpy as np
import pandas as pd


def parse_term(value):
    """Return a validated conjunction from JSON [(feature_index, boolean), ...]."""
    if isinstance(value, str):
        value = json.loads(value)
    if value is None:
        raise ValueError('Missing weakened_reason')
    assignments = {}
    for feature, val in value:
        feature = int(feature)
        if feature < 0 or int(val) not in (0, 1):
            raise ValueError('A reason must contain nonnegative Boolean literals')
        if feature in assignments and assignments[feature] != bool(val):
            raise ValueError('Contradictory literals in reason')
        assignments[feature] = bool(val)
    return tuple(sorted(assignments.items()))


def satisfies(X, reason):
    X = np.asarray(X)
    result = np.ones(len(X), dtype=bool)
    for feature, value in parse_term(reason):
        if feature >= X.shape[1]:
            raise ValueError(f'Feature index {feature} exceeds {X.shape[1]} features')
        result &= (X[:, feature] == int(value))
    return result


def changed_mask(X, old_predictions, desired, reason):
    """Exactly the instances changed by Δ∨ρ (desired=1) or Δ∧¬ρ (0)."""
    return satisfies(X, reason) & (np.asarray(old_predictions) != int(desired))


def evaluate_on_labels(X, y, old_predictions, desired, reason):
    """Final evaluation only; never called during query selection."""
    mask = changed_mask(X, old_predictions, desired, reason)
    y = np.asarray(y)
    correct = int(np.count_nonzero(mask & (y == desired)))
    mistakes = int(np.count_nonzero(mask & (y != desired)))
    n = len(y)
    return {'corrections': correct, 'new_errors': mistakes,
            'changed': correct + mistakes, 'net_gain': correct - mistakes,
            'accuracy_change': (correct - mistakes) / n if n else np.nan,
            'reach': (correct + mistakes) / n if n else np.nan}


class ActiveReasonSelection:
    """Rank and query fixed minimum-disagreement candidates on an unlabeled pool.

    Parameters
    ----------
    X, old_predictions: pool features and original classifier predictions.
    candidates: list of {'id': original_candidate_id, 'reason': [(i, bool), ...]}.
    desired: target binary class for the original feedback mistake.
    mode: 'simple' (heuristic) or 'confidence' (finite-pool certification).
    epsilon: maximum permitted *unconditional* new-error probability on pool.
    delta: total one-sided confidence failure probability (confidence mode).
    alpha: disagreement weight for acquisition score, 0 to 1.

    The pool excludes the initial feedback image. Empty or unreachable candidate
    regions are allowed but never beneficial on this pool. No labels are stored
    before they are individually submitted to answer().
    """

    def __init__(self, X, old_predictions, candidates, desired, *, mode='simple',
                 epsilon=0.10, delta=0.05, alpha=0.65, smoothing=1.0,
                 min_queries=5, min_gain=0.0, budget=30, seed=10,
                 pool_indices=None):
        self.X = np.asarray(X)
        self.old_predictions = np.asarray(old_predictions)
        self.desired = int(desired)
        if self.X.ndim != 2 or not len(self.X):
            raise ValueError('X must contain at least one unlabeled row')
        if len(self.old_predictions) != len(self.X):
            raise ValueError('X and predictions must have the same number of rows')
        if not np.all(np.isin(self.X, (0, 1))) or not np.all(np.isin(self.old_predictions, (0, 1))):
            raise ValueError('Boolean X and predictions are required')
        if self.desired not in (0, 1) or mode not in ('simple', 'confidence'):
            raise ValueError('Choose desired=0/1 and mode=simple/confidence')
        if not 0 <= epsilon <= 1 or not 0 < delta < 1 or not 0 <= alpha <= 1:
            raise ValueError('Invalid epsilon, delta or alpha')
        if budget < 0 or min_queries < 0 or smoothing <= 0:
            raise ValueError('budget/min_queries must be nonnegative and smoothing positive')
        self.mode, self.epsilon, self.delta = mode, float(epsilon), float(delta)
        self.alpha, self.smoothing = float(alpha), float(smoothing)
        self.budget, self.min_queries, self.min_gain = int(budget), int(min_queries), float(min_gain)
        self.rng = np.random.default_rng(seed)
        self.pool_indices = np.arange(len(self.X)) if pool_indices is None else np.asarray(pool_indices)
        if len(self.pool_indices) != len(self.X):
            raise ValueError('pool_indices must match pool length')
        self.candidates = []
        observed_ids, observed_reasons = set(), set()
        for candidate in candidates:
            reason = parse_term(candidate['reason'])
            cid = candidate['id']
            if cid in observed_ids or reason in observed_reasons:
                raise ValueError('Candidate IDs and terms must be unique')
            observed_ids.add(cid)
            observed_reasons.add(reason)
            self.candidates.append({'id': cid, 'reason': reason})
        if not self.candidates:
            raise ValueError('No candidate revisions provided')
        self.ids = [candidate['id'] for candidate in self.candidates]
        # Membership shape (number_of_pool_images, number_of_candidates)
        self.changes = np.column_stack([
            changed_mask(self.X, self.old_predictions, self.desired, item['reason'])
            for item in self.candidates
        ])
        self._construct_groups()
        self.history = []
        self.pending = None
        self.queried = set()

    def _construct_groups(self):
        # Group all pool instances with the same candidate-change signature;
        # an unchanged group is kept as part of the denominator, not queried.
        signatures, memberships = np.unique(self.changes, axis=0, return_inverse=True)
        self.groups = []
        self.group_for_row = memberships
        for i, signature in enumerate(signatures):
            indices = np.flatnonzero(memberships == i)
            self.groups.append({'id': i, 'indices': indices,
                                'members': np.flatnonzero(signature),
                                'weight': len(indices) / len(self.X),
                                'yes': 0, 'no': 0})
        self.active_groups = [g for g in self.groups if len(g['members'])]

    def _interval(self, g):
        n = g['yes'] + g['no']
        size = len(g['indices'])
        if n == size:  # Every image in the fixed empirical region was labeled.
            p = g['yes'] / size
            return p, p
        if n == 0:
            return 0.0, 1.0
        m = max(1, len(self.active_groups))
        # Two one-sided Hoeffding bounds, simultaneous across all groups and
        # all n>=1 via sum 1/[n(n+1)] = 1. Sampling WITHOUT replacement is
        # no less concentrated than i.i.d. sampling for finite populations.
        radius = sqrt(log(2 * m * n * (n + 1) / self.delta) / (2 * n))
        empirical = g['yes'] / n
        return max(0.0, empirical - radius), min(1.0, empirical + radius)

    def _posterior(self, g):
        n = g['yes'] + g['no']
        if n == len(g['indices']):
            return g['yes'] / n
        return (g['yes'] + self.smoothing) / (n + 2 * self.smoothing)

    def ranking(self):
        """Unlabeled reach and label-derived estimates, ordered best first."""
        n = len(self.candidates)
        mu = np.zeros(n)
        gain = np.zeros(n)
        harm = np.zeros(n)
        low_gain, upper_gain = np.zeros(n), np.zeros(n)
        upper_harm, lower_harm = np.zeros(n), np.zeros(n)
        for g in self.active_groups:
            members, w = g['members'], g['weight']
            p = self._posterior(g)
            lo, hi = self._interval(g)
            mu[members] += w
            gain[members] += w * (2*p-1)
            harm[members] += w * (1-p)
            low_gain[members] += w * (2*lo-1)
            upper_gain[members] += w * (2*hi-1)
            upper_harm[members] += w * (1-lo)
            lower_harm[members] += w * (1-hi)
        rows = []
        for i, item in enumerate(self.candidates):
            rows.append({'candidate_id': item['id'], 'literal_count': len(item['reason']),
                         'reach': mu[i], 'estimated_gain': gain[i], 'estimated_harm': harm[i],
                         'lower_gain': low_gain[i], 'upper_gain': upper_gain[i],
                         'upper_harm': upper_harm[i], 'lower_harm': lower_harm[i],
                         'certified': bool(low_gain[i] > 0 and upper_harm[i] <= self.epsilon),
                         'ruled_out': bool(upper_gain[i] <= 0 or lower_harm[i] > self.epsilon)})
        return pd.DataFrame(rows).sort_values(
            ['estimated_gain','reach','literal_count'], ascending=[False, True, False], kind='stable'
        ).reset_index(drop=True)

    def _query_scores(self):
        scores = []
        # Prioritize the candidate set not already ruled out by evidence.
        table = self.ranking()
        viable = set(table.loc[~table.ruled_out, 'candidate_id'])
        eligible = np.asarray([i for i, item in enumerate(self.candidates) if item['id'] in viable])
        if len(eligible) == 0:
            eligible = np.arange(len(self.candidates))
        k = len(eligible)
        for g in self.active_groups:
            n = g['yes'] + g['no']
            if n == len(g['indices']):
                continue
            num = len(np.intersect1d(g['members'], eligible, assume_unique=True))
            # Four normalized a(k-a)/k² is maximal at half of candidates.
            disagreement = 4 * num * (k-num) / (k*k) if k > 1 else 0.0
            affected = num / k
            # Use attainable sampling uncertainty; avoids overfocusing on fully labeled groups.
            uncertainty = sqrt(max(0.0, self._posterior(g)*(1-self._posterior(g)))) / sqrt(n+1)
            score = g['weight'] * uncertainty * (
                self.alpha*disagreement + (1-self.alpha)*affected
            )
            scores.append((score, g))
        return scores

    def decide(self, final=False):
        """Return select/reject/continue/abstain, never quietly apply a revision."""
        table = self.ranking()
        best = table.iloc[0]
        n = len(self.history)
        if self.mode == 'confidence':
            certified = table[table.certified]
            if not certified.empty:
                chosen = certified.sort_values('lower_gain', ascending=False, kind='stable').iloc[0]
                return {'status': 'select', 'candidate_id': int(chosen.candidate_id),
                        'reason': 'Simultaneous finite-pool confidence bounds pass.'}
            if bool(table.ruled_out.all()):
                return {'status': 'reject', 'candidate_id': None,
                        'reason': 'Every candidate is ruled out by current finite-pool bounds.'}
        else:
            if n >= self.min_queries and best.estimated_gain > self.min_gain and best.estimated_harm <= self.epsilon:
                return {'status': 'select', 'candidate_id': int(best.candidate_id),
                        'reason': 'Heuristic estimated gain/harm thresholds pass (not certified).'}
        if not self.active_groups or all(g['yes']+g['no'] == len(g['indices']) for g in self.active_groups):
            return {'status': 'abstain', 'candidate_id': None,
                    'reason': 'All affected pool instances examined without an acceptable revision.'}
        if final or n >= self.budget:
            return {'status': 'abstain', 'candidate_id': None,
                    'reason': 'Query budget exhausted without acceptable evidence.'}
        return {'status': 'continue', 'candidate_id': None, 'reason': 'More labels needed.'}

    def next_query(self):
        if self.pending is not None:
            raise RuntimeError('Answer the pending query before requesting another')
        decision = self.decide()
        if decision['status'] != 'continue':
            return None
        options = self._query_scores()
        if not options:
            return None
        # Deterministic highest score, random sampled individual within group.
        _, g = max(options, key=lambda pair: (pair[0], pair[1]['weight'], -pair[1]['id']))
        available = [int(i) for i in g['indices'] if int(i) not in self.queried]
        if not available:
            raise AssertionError('No unqueried rows in selected group')
        pool_row = int(self.rng.choice(available))
        self.pending = {'pool_row': pool_row, 'original_index': int(self.pool_indices[pool_row]),
                        'group_id': g['id'], 'group_mass': g['weight'],
                        'affected_ids': [self.ids[i] for i in g['members']],
                        'old_prediction': int(self.old_predictions[pool_row]),
                        'query_score': next(score for score, gg in options if gg is g)}
        return dict(self.pending)

    def answer(self, label):
        if self.pending is None:
            raise RuntimeError('Call next_query() first')
        if int(label) not in (0, 1):
            raise ValueError('The expert label must be 0 or 1')
        before = self.ranking()
        query = self.pending
        g = self.groups[query['group_id']]
        target = int(label) == self.desired
        g['yes' if target else 'no'] += 1
        self.queried.add(query['pool_row'])
        self.pending = None
        after = self.ranking()
        event = {**query, 'user_label': int(label), 'beneficial_if_changed': bool(target),
                 'step': len(self.history)+1,
                 'before': before, 'after': after, 'decision': None}
        self.history.append(event)
        event['decision'] = self.decide()
        return event

    def summary(self):
        return {'query_count': len(self.history), 'pool_size': len(self.X),
                'n_candidates': len(self.candidates), 'n_changed_groups': len(self.active_groups),
                'decision': self.decide(final=True), 'ranking': self.ranking()}

    def transcript(self):
        """Serializable log without images or hidden labels."""
        result = []
        for event in self.history:
            result.append({k: (v.item() if isinstance(v, np.generic) else v)
                           for k,v in event.items() if k not in ('before','after')})
        return result
