"""Apply / export a selected single-reason revision, without retraining."""

import json
from pathlib import Path

import numpy as np

from .selection import changed_mask, parse_term


class RevisedPredictor:
    """Prediction-only wrapper for Δ∨ρ (target 1) or Δ∧¬ρ (target 0)."""
    def __init__(self, base_model, desired, reason):
        self.base_model = base_model
        self.desired = int(desired)
        self.reason = parse_term(reason)
        if self.desired not in (0, 1):
            raise ValueError('desired must be 0 or 1')

    def predict(self, X):
        X = np.asarray(X)
        old = self.base_model.predict(X).astype(np.uint8)
        revised = old.copy()
        revised[changed_mask(X, old, self.desired, self.reason)] = self.desired
        return revised


def export_selected_revision(example, candidate_id, filename):
    """Export JSON directly compatible with application_mnist.revision.revise.load_revision.

    Requires an existing fitted Boolean decision tree (as saved in this repo).
    Uses no evaluation labels, and records the PI provenance from the saved CSV.
    """
    from application_mnist.decision_tree.boolean_formula import tree_to_dnf

    candidate = next((c for c in example['candidates'] if c['id'] == candidate_id), None)
    if candidate is None:
        raise ValueError(f'Candidate ID not found: {candidate_id}')
    model = example['model']
    names = tuple(map(str, example['data']['feature_names']))
    dnf = tree_to_dnf(model, names)
    active = sorted(set(dnf.used_indices) | {i for i, _ in candidate['reason']})
    as_list = lambda term: [[int(i), bool(v)] for i,v in term]
    payload = {
        'feature_names': list(names),
        'feature_metadata': {key: example['data']['metadata'][key] for key in ('feature_spec','representation') if key in example['data']['metadata']},
        'constant_fallback': bool(candidate.get('fallback',False)),
        'original_positive_dnf_terms': [as_list(term) for term in dnf.terms],
        'active_feature_indices': active,
        'desired_label': int(example['feedback_y']),
        'source_reason': as_list(candidate['source_reason']),
        'weakened_reason': as_list(candidate['reason']),
        'removed_literals': as_list(candidate['removed_literals']),
        'provenance': {
            'run': example['run_dir'].name, 'model_id': example['model_id'],
            'feedback_split': example['feedback_split'],
            'mistake_index': example['feedback_index'],
            'candidate_index': int(candidate_id),
            'enumeration_complete': bool(example['enumeration_complete']),
            'family_complete': bool(example.get('family_complete',False)),
            'selected_by': 'active_reason_selection',
        },
    }
    path = Path(filename)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2)+'\n',encoding='utf-8')
    return path
