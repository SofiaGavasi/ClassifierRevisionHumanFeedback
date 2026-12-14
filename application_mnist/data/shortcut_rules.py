"""Truth-table shortcuts over independently rendered Boolean visual cues.

Each cue is an exact conjunction of its physical grid cells. No labels enter
feature transformation. The label is used only to generate synthetic images.
"""
from itertools import product
import numpy as np

RULE_ARITY = {'single': 1, 'and': 2, 'or': 2, 'xor': 2, 'xnor': 2,
              'implication': 2, 'majority': 3, 'multiplexer': 3}
DEFAULT_CUE_CELLS = ((0, 0), (0, 6), (6, 0))


def evaluate_rule(bits, rule):
    bits = np.asarray(bits, dtype=np.uint8)
    if rule not in RULE_ARITY or bits.shape[-1] != RULE_ARITY[rule]:
        raise ValueError(f'Invalid rule or cue arity: {rule}')
    a = bits[..., 0]
    if rule == 'single': return a
    b = bits[..., 1]
    if rule == 'and': return a & b
    if rule == 'or': return a | b
    if rule == 'xor': return a ^ b
    if rule == 'xnor': return 1 - (a ^ b)
    if rule == 'implication': return (1 - a) | b
    c = bits[..., 2]
    if rule == 'majority': return (a + b + c >= 2).astype(np.uint8)
    if rule == 'multiplexer': return np.where(a, b, c).astype(np.uint8)
    raise AssertionError(rule)


def truth_table(rule):
    if rule not in RULE_ARITY: raise ValueError(f'Unknown shortcut rule {rule}; choose {list(RULE_ARITY)}')
    rows = np.array(list(product((0, 1), repeat=RULE_ARITY[rule])), dtype=np.uint8)
    return rows, evaluate_rule(rows, rule)


def sample_cues(labels, rule, correlation, seed, class_correlation=None):
    """Draw rule output then uniformly draw a truth-table row with that output.

    class_correlation, if given, is (P(rule=0|y=0), P(rule=1|y=1)).
    Cue bits need not be statistically independent: conditioning on the rule
    output deliberately induces dependence. They are not redundant copies.
    """
    labels = np.asarray(labels, dtype=np.uint8)
    probs = np.asarray([correlation, correlation] if class_correlation is None else class_correlation, dtype=float)
    if probs.shape != (2,) or not np.isfinite(probs).all() or np.any((probs < 0) | (probs > 1)):
        raise ValueError('Correlation must be in [0,1]; class correlations are (negative, positive)')
    rng = np.random.default_rng(seed)
    target = np.where(rng.random(len(labels)) < probs[labels], labels, 1-labels).astype(np.uint8)
    rows, values = truth_table(rule)
    bits = np.empty((len(labels), rows.shape[1]), dtype=np.uint8)
    for value in (0, 1):
        indices = np.flatnonzero(target == value)
        choices = rows[values == value]
        bits[indices] = choices[rng.integers(len(choices), size=len(indices))]
    return bits, target


def shortcut_terms(details):
    """Exact component concepts, with backward compatibility for old assets."""
    groups = details.get('cue_feature_groups')
    if groups is None: groups = [details.get('marker_feature_indices', [])]
    return [tuple((int(i), 1) for i in sorted(set(group))) for group in groups if group]
