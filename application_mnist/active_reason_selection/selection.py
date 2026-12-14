"""Query-efficient selection from a *fixed* family of unary revisions.

Only unlabeled Boolean features and baseline predictions enter this module.
Ground-truth labels arrive individually via answer(). The acquisition heuristic
is not an optimal policy. Confidence bounds apply to a fixed finite unlabeled
pool, under uniform without-replacement queries within each membership group.
"""

import json
from math import log, sqrt
from functools import lru_cache
from numbers import Integral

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
        if not isinstance(feature, Integral) or isinstance(feature, (bool, np.bool_)) or feature < 0 or val not in (0, 1):
            raise ValueError('A reason must contain nonnegative Boolean literals')
        feature = int(feature)
        if feature in assignments and assignments[feature] != bool(val):
            raise ValueError('Contradictory literals in reason')
        assignments[feature] = bool(val)
    return tuple(sorted(assignments.items()))


def satisfies(X, reason):
    X = np.asarray(X)
    if X.ndim != 2:
        raise ValueError("X must be a matrix")
    result = np.ones(len(X), dtype=bool)
    for feature, value in parse_term(reason):
        if feature >= X.shape[1]:
            raise ValueError(f'Feature index {feature} exceeds {X.shape[1]} features')
        result &= (X[:, feature] == int(value))
    return result


def changed_mask(X, old_predictions, desired, reason):
    """Exactly the instances changed by Δ∨ρ (desired=1) or Δ∧¬ρ (0)."""
    predictions = np.asarray(old_predictions)
    if desired not in (0, 1) or predictions.shape != (len(X),) or not np.all(np.isin(predictions, (0, 1))):
        raise ValueError("Invalid binary predictions or desired class")
    return satisfies(X, reason) & (predictions != desired)


def evaluate_on_labels(X, y, old_predictions, desired, reason):
    """Final evaluation only; never called during query selection."""
    mask = changed_mask(X, old_predictions, desired, reason)
    y = np.asarray(y)
    if y.shape != (len(X),) or not np.all(np.isin(y, (0, 1))):
        raise ValueError("Invalid evaluation labels")
    correct = int(np.count_nonzero(mask & (y == desired)))
    mistakes = int(np.count_nonzero(mask & (y != desired)))
    n = len(y)
    return {'corrections': correct, 'new_errors': mistakes,
            'changed': correct + mistakes, 'net_gain': correct - mistakes,
            'accuracy_change': (correct - mistakes) / n if n else np.nan,
            'reach': (correct + mistakes) / n if n else np.nan}



@lru_cache(maxsize=65536)
def finite_interval(size, n, yes, groups, delta, budget, method):
    """Simultaneous finite-pool intervals; prefix-wise error spending.

    Hypergeometric inversion uses the exact without-replacement distribution.
    The fixed-horizon option spends delta/(groups * min(size,budget)) per prefix.
    Both methods intersect deterministic bounds; callers nest across prefixes.
    """
    if n == 0:
        return 0., 1.
    if n == size:
        return yes / size, yes / size
    tail = delta / (2 * groups * n * (n + 1))
    if method == 'hypergeom_budget':
        tail = delta / (2 * groups * min(size, budget))
    lo_count, hi_count = yes, size - n + yes
    if method.startswith('hypergeom'):
        from scipy.stats import hypergeom
        # First total-success count not rejected by the upper-tail test.
        a, b = lo_count, hi_count
        while a < b:
            mid = (a+b)//2
            if hypergeom.sf(yes-1, size, mid, n) >= tail:
                b = mid
            else:
                a = mid+1
        lo = a / size
        # Last count not rejected by the lower-tail test.
        a, b = lo_count, hi_count
        while a < b:
            mid = (a+b+1)//2
            if hypergeom.cdf(yes, size, mid, n) >= tail:
                a = mid
            else:
                b = mid-1
        hi = a / size
    else:
        radius = sqrt(log(1/tail)/(2*n))
        lo, hi = max(0., yes/n-radius), min(1., yes/n+radius)
    if method != 'legacy_hoeffding':
        lo, hi = max(lo, lo_count/size), min(hi, hi_count/size)
    return lo, hi

class ActiveReasonSelection:
    """Rank and query fixed minimum-disagreement candidates on an unlabeled pool.

    Parameters
    ----------
    X, old_predictions: pool features and original classifier predictions.
    candidates: list of {'id': original_candidate_id, 'reason': [(i, bool), ...]}.
    desired: target binary class for the original feedback mistake.
    mode: 'simple' (heuristic) or 'confidence' (finite-pool certification).
    epsilon: maximum permitted *unconditional* new-error probability on pool.
    delta: total simultaneous confidence failure probability (confidence mode).
    alpha: disagreement weight for acquisition score, 0 to 1.

    The pool excludes the initial feedback image. Empty or unreachable candidate
    regions are allowed but never beneficial on this pool. No labels are stored
    before they are individually submitted to answer().
    """

    def __init__(self, X, old_predictions, candidates, desired, *, mode='simple',
                 epsilon=0.10, delta=0.05, alpha=0.65, smoothing=1.0,
                 min_queries=5, min_gain=0.0, budget=30, seed=10,
                 pool_indices=None, acquisition="ars", interval="hypergeom_budget",
                 stopping="early", uncertainty="auto", eligibility="auto",
                 keep_history=True):
        self.X = np.asarray(X)
        self.old_predictions = np.asarray(old_predictions)
        if desired not in (0, 1):
            raise ValueError("desired must be binary")
        self.desired = int(desired)
        if self.X.ndim != 2 or not len(self.X):
            raise ValueError('X must contain at least one unlabeled row')
        if self.old_predictions.shape != (len(self.X),):
            raise ValueError('X and predictions must have the same number of rows')
        if not np.all(np.isin(self.X, (0, 1))) or not np.all(np.isin(self.old_predictions, (0, 1))):
            raise ValueError('Boolean X and predictions are required')
        if self.desired not in (0, 1) or mode not in ('simple', 'confidence'):
            raise ValueError('Choose desired=0/1 and mode=simple/confidence')
        if not 0 <= epsilon <= 1 or not 0 < delta < 1 or not 0 <= alpha <= 1:
            raise ValueError('Invalid epsilon, delta or alpha')
        if (not isinstance(budget, Integral) or not isinstance(min_queries, Integral)
                or budget < 0 or min_queries < 0 or not np.isfinite(smoothing) or smoothing <= 0
                or not np.isfinite(min_gain) or not 0 <= min_gain <= 1):
            raise ValueError('budget/min_queries must be nonnegative and smoothing positive')
        if acquisition not in ('ars', 'random_image', 'random_group', 'mass_uncertainty', 'certificate', 'legacy_ars'):
            raise ValueError('Unknown acquisition')
        if interval not in ('hypergeom_budget', 'hypergeom', 'hoeffding', 'legacy_hoeffding'):
            raise ValueError('Unknown interval method')
        if stopping not in ('early', 'fixed') or uncertainty not in ('auto', 'posterior', 'width') or eligibility not in ('auto', 'all', 'viable'):
            raise ValueError('Invalid policy settings')
        self.acquisition, self.interval_method, self.stopping = acquisition, interval, stopping
        self.uncertainty, self.eligibility, self.keep_history = uncertainty, eligibility, keep_history
        self._ranking_cache = None
        self.confidence_conflict = False
        self.mode, self.epsilon, self.delta = mode, float(epsilon), float(delta)
        self.alpha, self.smoothing = float(alpha), float(smoothing)
        self.budget, self.min_queries, self.min_gain = int(budget), int(min_queries), float(min_gain)
        self.rng = np.random.default_rng(seed)
        self.pool_indices = np.arange(len(self.X)) if pool_indices is None else np.asarray(pool_indices)
        if self.pool_indices.shape != (len(self.X),) or len(np.unique(self.pool_indices)) != len(self.X):
            raise ValueError('pool_indices must match pool length')
        self.candidates = []
        observed_ids, observed_reasons = set(), set()
        for candidate in candidates:
            reason = parse_term(candidate['reason'])
            cid = candidate['id']
            if not isinstance(cid, Integral): raise ValueError('Candidate IDs must be integers')
            cid = int(cid)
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
                                'yes': 0, 'no': 0, 'unsure': 0, 'bounds': (0., 1.)})
        self.active_groups = [g for g in self.groups if len(g['members'])]

    def _interval(self, g):
        return g['bounds']

    @staticmethod
    def _sample_count(g):
        return g['yes'] + g['no'] + g['unsure']

    def _update_interval(self, g):
        n = self._sample_count(g)
        args = (max(1,len(self.active_groups)), self.delta, self.budget, self.interval_method)
        # Unknown responses may depend on the true label. The actual success
        # count in the randomized prefix lies between yes and yes + unsure.
        # Monotone interval endpoints therefore give a conservative envelope,
        # without assuming missing-at-random or using hidden oracle labels.
        lo = finite_interval(len(g['indices']), n, g['yes'], *args)[0]
        hi = finite_interval(len(g['indices']), n, g['yes'] + g['unsure'], *args)[1]
        if self.interval_method != 'legacy_hoeffding':
            lo, hi = max(lo, g['bounds'][0]), min(hi, g['bounds'][1])
        if lo > hi:
            # A confidence event failed (or inconsistent data). Never certify on an empty set.
            self.confidence_conflict = True
            lo, hi = g['yes']/len(g['indices']), 1-g['no']/len(g['indices'])
        g['bounds'] = (lo, hi)

    def _posterior(self, g):
        n = self._sample_count(g)
        # Midpoint of possible smoothed estimates, not an observed class label.
        # It is a heuristic point estimate, not a missingness-adjusted estimator.
        successes = g['yes'] + .5 * g['unsure']
        if n == len(g['indices']):
            return successes / n
        return (successes + self.smoothing) / (n + 2 * self.smoothing)

    def ranking(self):
        """Unlabeled reach and label-derived estimates, ordered best first."""
        if self._ranking_cache is not None:
            return self._ranking_cache.copy()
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
                         'certified': bool(not self.confidence_conflict and low_gain[i] > self.min_gain + 1e-12 and upper_harm[i] <= self.epsilon + 1e-12),
                         'ruled_out': bool(not self.confidence_conflict and (upper_gain[i] <= self.min_gain + 1e-12 or lower_harm[i] > self.epsilon + 1e-12))})
        self._ranking_cache = pd.DataFrame(rows).sort_values(
            ['estimated_gain','reach','literal_count'], ascending=[False, True, False], kind='stable'
        ).reset_index(drop=True)
        return self._ranking_cache.copy()

    def _query_scores(self):
        scores = []
        # Prioritize the candidate set not already ruled out by evidence.
        table = self.ranking()
        use_viable = self.eligibility == 'viable' or (self.eligibility == 'auto' and (self.mode == 'confidence' or self.acquisition == 'legacy_ars'))
        viable = set(table.loc[~table.ruled_out, 'candidate_id']) if use_viable else set(self.ids)
        eligible = np.asarray([i for i, item in enumerate(self.candidates) if item['id'] in viable])
        if len(eligible) == 0:
            eligible = np.arange(len(self.candidates))
        k = len(eligible)
        target_index = None
        if self.acquisition == 'certificate':
            viable_table = table[~table.ruled_out]
            target = (viable_table if len(viable_table) else table).sort_values('lower_gain', ascending=False, kind='stable').iloc[0].candidate_id
            target_index = self.ids.index(target)
        for g in self.active_groups:
            n = self._sample_count(g)
            if n == len(g['indices']):
                continue
            num = len(np.intersect1d(g['members'], eligible, assume_unique=True))
            # Four normalized a(k-a)/k² is maximal at half of candidates.
            disagreement = 4 * num * (k-num) / (k*k) if k > 1 else 0.0
            affected = num / k
            # Use attainable sampling uncertainty; avoids overfocusing on fully labeled groups.
            uncertainty = sqrt(max(0.0, self._posterior(g)*(1-self._posterior(g)))) / sqrt(n+1)
            if self.acquisition != 'legacy_ars' and (self.uncertainty == 'width' or (self.uncertainty == 'auto' and self.mode == 'confidence')):
                lo, hi = self._interval(g)
                uncertainty = hi-lo
            if self.acquisition == 'random_image':
                score = len(g['indices'])-n
            elif self.acquisition == 'random_group':
                score = 1.
            elif self.acquisition == 'mass_uncertainty':
                score = g['weight'] * uncertainty
            elif self.acquisition == 'certificate':
                # Heuristic: prioritize groups contributing width to the most promising feasible candidate.
                lo, hi = self._interval(g)
                score = g['weight']*(hi-lo)*(1. if target_index in g['members'] else .05*affected)
            else:
                factor = self.alpha*disagreement + (1-self.alpha)*affected
                if self.acquisition != 'legacy_ars' and factor == 0 and num > 0:
                    factor = 1e-6 * affected  # shared regions remain queryable at alpha=1
                score = g['weight'] * uncertainty * factor
            scores.append((score, g))
        return scores

    def decide(self, final=False):
        """Return select/reject/continue/abstain, never quietly apply a revision."""
        table = self.ranking()
        n = len(self.history)
        exhausted = not self.active_groups or all(self._sample_count(g) == len(g['indices']) for g in self.active_groups)
        exact = exhausted and not any(g['unsure'] for g in self.active_groups)
        terminal = final or n >= self.budget or exhausted
        if self.stopping == 'fixed' and not terminal:
            return {'status': 'continue', 'candidate_id': None, 'reason': 'Fixed-budget evaluation.'}
        if self.mode == 'confidence':
            if self.confidence_conflict:
                return {'status':'abstain','candidate_id':None,'reason':'Inconsistent confidence sequence; no certificate.'}
            certified = table[table.certified]
            if not certified.empty and (n >= self.min_queries or exact):
                chosen = certified.sort_values('lower_gain', ascending=False, kind='stable').iloc[0]
                return {'status': 'select', 'candidate_id': int(chosen.candidate_id),
                        'reason': 'Simultaneous finite-pool confidence bounds pass.'}
            if bool(table.ruled_out.all()):
                return {'status': 'reject', 'candidate_id': None,
                        'reason': 'Every candidate is ruled out by current finite-pool bounds.'}
        else:
            feasible = table[(table.estimated_harm <= self.epsilon + 1e-12) & (table.estimated_gain > self.min_gain + 1e-12)]
            if not feasible.empty and (n >= self.min_queries or exact):
                return {'status': 'select', 'candidate_id': int(feasible.iloc[0].candidate_id),
                        'reason': 'Heuristic estimated gain/harm thresholds pass (not certified).'}
            if exact:
                return {'status':'reject','candidate_id':None,'reason':'Exact pool evaluation rules out every candidate.'}
        if terminal:
            return {'status': 'abstain', 'candidate_id': None,
                    'reason': 'No more queries available without acceptable evidence.' if exhausted else 'Query budget exhausted without acceptable evidence.'}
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
        if self.acquisition in ('random_image','random_group'):
            weights = np.array([q for q, _ in options], dtype=float)
            _, g = options[int(self.rng.choice(len(options), p=weights/weights.sum()))]
        else:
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
        if label not in (0, 1, 'unsure'):
            raise ValueError('The expert label must be 0, 1 or unsure')
        before = self.ranking() if self.keep_history else None
        query = self.pending
        g = self.groups[query['group_id']]
        target = None if label == 'unsure' else int(label) == self.desired
        g['unsure' if target is None else 'yes' if target else 'no'] += 1
        self.queried.add(query['pool_row'])
        self.pending = None
        self._update_interval(g)
        self._ranking_cache = None
        after = self.ranking() if self.keep_history else None
        event = {**query, 'user_label': 'unsure' if target is None else int(label), 'beneficial_if_changed': target,
                 'step': len(self.history)+1,
                 'before': before, 'after': after, 'decision': None}
        self.history.append(event)
        event['decision'] = self.decide()
        return event

    def summary(self):
        return {'query_count': len(self.history), 'pool_size': len(self.X),
                'unsure_count': sum(g['unsure'] for g in self.active_groups),
                'n_candidates': len(self.candidates), 'n_changed_groups': len(self.active_groups),
                'decision': self.decide(final=True), 'ranking': self.ranking()}

    def transcript(self):
        """Serializable log without images or hidden labels."""
        result = []
        for event in self.history:
            result.append({k: (v.item() if isinstance(v, np.generic) else v)
                           for k,v in event.items() if k not in ('before','after')})
        return result
