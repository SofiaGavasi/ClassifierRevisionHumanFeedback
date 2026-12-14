"""Frequent spatially connected Boolean patterns for MNIST grids.

The miner works on the *existing* Boolean features (row-major g x g). It does not
need scikit-learn, SDD, pixel annotations, or additional labels. It can optionally
use training digit labels to rank class-contrasting patterns.

A pattern is a conjunction of literals on a four-/eight-connected footprint.
A fuzzy match is allowed when at most k literals differ. With a *fixed absolute*
mismatch budget k, support is anti-monotonic under literal addition, allowing
sound frequency pruning. Beam and candidate budgets make the search approximate;
results report this explicitly.
"""

from dataclasses import asdict, dataclass
from pathlib import Path
import json
import math
import time

import numpy as np
from .search_strategies import select_frontier, region, jaccard, balanced


@dataclass(frozen=True)
class PatternSettings:
    grid_size: int = 7
    connectivity: int = 4           # 4 or 8
    min_support: float = 0.12        # among TARGET class training images
    min_literals: int = 3
    max_literals: int = 9
    max_mismatches: int = 0         # absolute errors, not a fraction
    max_blank_literals: int = 0    # 0 = ink-only strokes
    min_ink_literals: int = 2
    max_candidates: int = 25000     # candidates *evaluated*; finite search budget
    beam_width: int | None = 500    # None means no beam pruning
    max_patterns: int = 24
    min_contrast: float = 0.0       # target support minus other-class support
    max_literal_jaccard: float = 0.75
    size_weight: float = 1.0
    support_weight: float = 0.65
    contrast_weight: float = 1.0
    compactness_weight: float = 0.35
    exactness_weight: float = 0.20
    seed: int = 10
    search_strategy: str = 'global_beam'
    spatial_bins: int = 3
    beam_jaccard: float = 0.65
    max_activation_jaccard: float = 1.0
    mismatch_fraction: float | None = None
    min_exact_support: float = 0.0
    restarts: int = 8
    restart_width: int = 8
    spatial_selection: bool = False

    def mismatch_budget(self, size):
        if self.mismatch_fraction is None:
            return self.max_mismatches
        return min(self.max_mismatches, math.floor(size * self.mismatch_fraction))

    def __post_init__(self):
        if self.search_strategy not in ('global_beam', 'local_search', 'random_restart',
                                        'spatial_beam', 'diversity_beam', 'hybrid_beam'):
            raise ValueError('Unknown search strategy')
        if self.spatial_bins < 1 or self.restarts < 1 or self.restart_width < 1:
            raise ValueError('Search settings must be positive')
        for value in (self.beam_jaccard, self.max_activation_jaccard, self.min_exact_support):
            if not 0 <= value <= 1:
                raise ValueError('Diversity/support settings must be in [0,1]')
        if self.mismatch_fraction is not None and not 0 <= self.mismatch_fraction < 1:
            raise ValueError('mismatch_fraction must be in [0,1)')
        if self.grid_size not in (4, 7, 14, 28):
            raise ValueError('grid_size must be 4, 7, 14, or 28')
        if self.connectivity not in (4, 8):
            raise ValueError('connectivity must be 4 or 8')
        if not (0 < self.min_support <= 1):
            raise ValueError('min_support must lie in (0,1]')
        if not (1 <= self.min_literals <= self.max_literals <= self.grid_size ** 2):
            raise ValueError('invalid pattern size limits')
        if self.max_mismatches < 0 or self.max_mismatches >= self.min_literals:
            raise ValueError('max_mismatches must be >=0 and below min_literals')
        if not (0 <= self.max_blank_literals <= self.max_literals):
            raise ValueError('invalid max_blank_literals')
        if not (1 <= self.min_ink_literals <= self.max_literals):
            raise ValueError('invalid min_ink_literals')
        if self.max_candidates <= 0 or (self.beam_width is not None and self.beam_width <= 0):
            raise ValueError('budgets must be positive')
        if self.max_patterns < 1:
            raise ValueError('max_patterns must be positive')
        if not (0 <= self.max_literal_jaccard <= 1):
            raise ValueError('max_literal_jaccard must be between 0 and 1')
        if self.min_contrast < -1 or self.min_contrast > 1:
            raise ValueError('min_contrast must be between -1 and 1')
        if any(getattr(self, name) < 0 for name in (
                'size_weight', 'support_weight', 'contrast_weight',
                'compactness_weight', 'exactness_weight')):
            raise ValueError('score weights must be nonnegative')


@dataclass(frozen=True)
class ConceptPattern:
    # Sorted (flattened feature index, required Boolean value) pairs.
    literals: tuple[tuple[int, int], ...]
    target_support: float
    other_support: float
    exact_support: float
    contrast: float
    compactness: float
    score: float
    mismatch_override: int | None = None
    origin: str | None = None

    @property
    def size(self):
        return len(self.literals)

    @property
    def ink_count(self):
        return sum(value == 1 for _, value in self.literals)

    @property
    def blank_count(self):
        return self.size - self.ink_count

    def to_dict(self):
        result = asdict(self)
        result['literals'] = [[int(index), int(value)] for index, value in self.literals]
        # Preserve the legacy JSON format for ordinary mined patterns.
        for field in ('mismatch_override', 'origin'):
            if result[field] is None: result.pop(field)
        return result


@dataclass
class MiningResult:
    patterns: list[ConceptPattern]
    settings: PatternSettings
    target_digit: int | None
    train_images: int
    comparison_images: int
    evaluated_candidates: int
    frequent_candidates: int
    stored_candidates: int
    frontier_sizes: list[int]
    search_complete: bool
    stopped_by_budget: bool
    truncated_by_beam: bool
    evaluated_by_depth: dict = None
    evaluated_by_region: dict = None
    elapsed_seconds: float = 0.0

    def summary(self):
        return {
            'target_digit': self.target_digit,
            'training_images': self.train_images,
            'comparison_images': self.comparison_images,
            'evaluated_candidates': self.evaluated_candidates,
            'frequent_candidates': self.frequent_candidates,
            'selected_patterns': len(self.patterns),
            'stored_candidates': self.stored_candidates,
            'search_complete': self.search_complete,
            'stopped_by_budget': self.stopped_by_budget,
            'truncated_by_beam': self.truncated_by_beam,
            'evaluated_by_depth': self.evaluated_by_depth,
            'evaluated_by_region': self.evaluated_by_region,
            'frontier_sizes': self.frontier_sizes,
            'elapsed_seconds': self.elapsed_seconds,
        }


def _check_features(X, grid_size, label):
    arr = np.asarray(X)
    if arr.ndim != 2 or arr.shape[1] != grid_size ** 2:
        raise ValueError(f'{label} must have shape (n, {grid_size ** 2})')
    if arr.shape[0] == 0:
        raise ValueError(f'{label} may not be empty')
    if not np.all((arr == 0) | (arr == 1)):
        raise ValueError(f'{label} must contain Boolean/0-1 values')
    return arr.astype(np.uint8, copy=False)


def _neighbors(grid_size, connectivity):
    step = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    if connectivity == 8:
        step += [(-1, -1), (-1, 1), (1, -1), (1, 1)]
    result = []
    for pos in range(grid_size ** 2):
        r, c = divmod(pos, grid_size)
        result.append(tuple(sorted((r + dr) * grid_size + (c + dc)
                                   for dr, dc in step
                                   if 0 <= r + dr < grid_size and 0 <= c + dc < grid_size)))
    return result


def _compactness(literals, grid_size):
    rows = [i // grid_size for i, _ in literals]
    cols = [i % grid_size for i, _ in literals]
    area = (max(rows) - min(rows) + 1) * (max(cols) - min(cols) + 1)
    return len(literals) / area


def _score(settings, literals, target_support, other_support, exact_support):
    length_term = len(literals) / settings.max_literals
    contrast = target_support - other_support
    compactness = _compactness(literals, settings.grid_size)
    return (settings.size_weight * length_term
            + settings.support_weight * target_support
            + settings.contrast_weight * max(0.0, contrast)
            + settings.compactness_weight * compactness
            + settings.exactness_weight * exact_support)


def matches(X, literals, max_mismatches=0):
    """Return the image-level activation of a (possibly fuzzy) concept."""
    X = np.asarray(X)
    if X.ndim != 2:
        raise ValueError('X must be 2-dimensional')
    if max_mismatches < 0:
        raise ValueError('max_mismatches cannot be negative')
    if not literals:
        return np.ones(X.shape[0], dtype=bool)
    cols = [int(i) for i, _ in literals]
    required = np.asarray([int(v) for _, v in literals], dtype=np.uint8)
    if max(cols) >= X.shape[1] or min(cols) < 0:
        raise IndexError('literal position out of range')
    return (X[:, cols] != required).sum(axis=1) <= max_mismatches


def pattern_mismatch_budget(pattern, settings):
    """Use a per-pattern tolerance when explicitly specified; legacy patterns inherit settings."""
    literals = pattern['literals'] if isinstance(pattern, dict) else pattern.literals
    override = pattern.get('mismatch_override') if isinstance(pattern, dict) else pattern.mismatch_override
    if override is not None:
        if not isinstance(override, int) or not 0 <= override < len(literals):
            raise ValueError('Invalid per-pattern mismatch override')
        return override
    return settings.mismatch_budget(len(literals)) if isinstance(settings, PatternSettings) else settings


def transform(X, patterns, max_mismatches=0):
    """Concept activation matrix (n_images, n_concepts), no ground truth used."""
    X = np.asarray(X)
    if X.ndim != 2:
        raise ValueError('X must have shape (n, n_features)')
    return np.column_stack([matches(X, p.literals, pattern_mismatch_budget(p, max_mismatches)) for p in patterns]).astype(np.uint8) if patterns else np.zeros((len(X), 0), dtype=np.uint8)


def _mine_once(X_target, X_other=None, settings=None, target_digit=None, seed_cell=None):
    """One bounded connected-pattern search, using only training data.

    An extension adds one neighboring literal. Each state stores per-image
    mismatch counts, so adding a literal is O(n) rather than rescanning the
    whole prefix. Support is anti-monotonic with a fixed absolute error budget.
    Returned search_complete is False if a budget or beam discarded states.
    """
    settings = settings or PatternSettings()
    target = _check_features(X_target, settings.grid_size, 'X_target')
    other = None if X_other is None else _check_features(X_other, settings.grid_size, 'X_other')
    near = _neighbors(settings.grid_size, settings.connectivity)
    n_target = len(target)
    min_count = max(1, math.ceil(settings.min_support * n_target - 1e-12))
    zero_target = np.zeros(n_target, dtype=np.int16)
    zero_other = None if other is None else np.zeros(len(other), dtype=np.int16)

    # Frontier tuples: (literal key, target mismatch count, other mismatch count, score)
    frontier = [((), zero_target, zero_other, 0.0)]
    frequent = []
    known = set()
    evaluations = 0
    frequent_count = 0
    truncated_beam = False
    stopped_budget = False
    frontier_sizes = []
    rng = np.random.default_rng(settings.seed)
    evaluated_by_depth = {}
    evaluated_by_region = {}

    for depth in range(1, settings.max_literals + 1):
        next_frontier = []
        hit_budget = False
        for key, mismatch_t, mismatch_o, _ in frontier:
            present = {index for index, _ in key}
            if key:
                allowed = set()
                for index in present:
                    allowed.update(near[index])
                allowed.difference_update(present)
            else:
                allowed = {seed_cell} if seed_cell is not None else set(range(settings.grid_size ** 2))
            # Baseline is deterministic; stochastic policies use the configured seed.
            indices = sorted(allowed)
            if settings.search_strategy in ('random_restart', 'hybrid_beam'):
                rng.shuffle(indices)
                if not key and settings.search_strategy == "random_restart":
                    indices = indices[:settings.restart_width]
            for index in indices:
                # Seeds start with foreground ink, avoid trivial background-only patterns.
                for value in ((1,) if not key else (1, 0)):
                    # In local search each pattern belongs to its smallest ink cell.
                    if seed_cell is not None and value == 1 and index < seed_cell:
                        continue
                    if value == 0 and sum(v == 0 for _, v in key) >= settings.max_blank_literals:
                        continue
                    new_key = tuple(sorted(key + ((index, value),)))
                    if new_key in known:
                        continue
                    if evaluations >= settings.max_candidates:
                        hit_budget = True
                        break
                    known.add(new_key)
                    evaluations += 1
                    next_t = mismatch_t + (target[:, index] != value)
                    evaluated_by_depth[depth] = evaluated_by_depth.get(depth, 0) + 1
                    bucket = str(region(new_key, settings.grid_size, settings.spatial_bins))
                    evaluated_by_region[bucket] = evaluated_by_region.get(bucket, 0) + 1
                    # Relative budgets may grow. Prune only with a safe upper bound
                    # on any descendant's activation, plus anti-monotone exact support.
                    if np.count_nonzero(next_t <= settings.mismatch_budget(settings.max_literals)) < min_count:
                        continue
                    s_exact = float(np.mean(next_t == 0))
                    if s_exact < settings.min_exact_support:
                        continue
                    budget = settings.mismatch_budget(depth)
                    hits = int(np.count_nonzero(next_t <= budget))
                    next_o = None if other is None else mismatch_o + (other[:, index] != value)
                    s_t = hits / n_target
                    s_o = float(np.mean(next_o <= budget)) if other is not None else 0.0
                    s_exact = float(np.mean(next_t == 0))
                    score = _score(settings, new_key, s_t, s_o, s_exact)
                    frequent_count += int(hits >= min_count)
                    if (hits >= min_count and depth >= settings.min_literals and
                            sum(v == 1 for _, v in new_key) >= settings.min_ink_literals and
                            (s_t - s_o) >= settings.min_contrast):
                        p = ConceptPattern(new_key, s_t, s_o, s_exact,
                                           s_t - s_o, _compactness(new_key, settings.grid_size), score)
                        frequent.append(p)
                    if depth < settings.max_literals:
                        next_frontier.append((new_key, next_t, next_o, score))
                if hit_budget:
                    break
            if hit_budget:
                break
        next_frontier.sort(key=lambda t: (-t[3], -len(t[0]), t[0]))
        if settings.beam_width is not None and len(next_frontier) > settings.beam_width:
            next_frontier = select_frontier(next_frontier, settings, rng)
            truncated_beam = True
        frontier_sizes.append(len(next_frontier))
        frontier = next_frontier
        if hit_budget:
            stopped_budget = True
            break
        if not frontier:
            break

    combined = target if other is None else np.concatenate((target, other))
    selected = _select_patterns(frequent, combined, settings)

    return MiningResult(
        selected, settings, target_digit, len(target), 0 if other is None else len(other),
        evaluations, frequent_count, len(frequent), frontier_sizes,
        not stopped_budget and not truncated_beam,
        stopped_budget, truncated_beam, evaluated_by_depth, evaluated_by_region,
    )


def _select_patterns(patterns, X, settings):
    ranked = sorted(patterns, key=lambda p: (-p.score, -p.size, -p.target_support, p.literals))
    if settings.spatial_selection:
        ranked = [p for _, p in balanced([(p.literals, p) for p in ranked], settings)]
    selected, active = [], []
    for p in ranked:
        if any(jaccard(p.literals, q.literals) > settings.max_literal_jaccard for q in selected):
            continue
        if settings.max_activation_jaccard < 1:
            a = matches(X, p.literals, settings.mismatch_budget(p.size))
            if any(np.count_nonzero(a & b) / max(1, np.count_nonzero(a | b))
                   > settings.max_activation_jaccard for b in active):
                continue
            active.append(a)
        selected.append(p)
        if len(selected) == settings.max_patterns:
            break
    return selected


def _mine(X_target, X_other=None, settings=None, target_digit=None):
    settings = settings or PatternSettings()
    if settings.search_strategy not in ('local_search', 'random_restart'):
        return _mine_once(X_target, X_other, settings, target_digit)
    from dataclasses import replace
    local = settings.search_strategy == 'local_search'
    count = min(settings.grid_size ** 2 if local else settings.restarts, settings.max_candidates)
    seeds = np.linspace(0, settings.grid_size ** 2 - 1, count, dtype=int) if local else [None] * count
    remaining = settings.max_candidates
    runs = []
    for i, cell in enumerate(seeds):
        # Unused budget from a pruned local search is available to later starts.
        budget = remaining // (count - i)
        cfg = replace(settings, seed=settings.seed + i, max_candidates=budget,
                      search_strategy='global_beam' if local else 'random_restart',
                      beam_width=settings.beam_width if local else settings.restart_width)
        result = _mine_once(X_target, X_other, cfg, target_digit, seed_cell=cell)
        remaining -= result.evaluated_candidates
        runs.append(result)
    pool = {p.literals: p for run in runs for p in run.patterns}
    X = np.asarray(X_target) if X_other is None else np.concatenate((X_target, X_other))
    selected = _select_patterns(list(pool.values()), X, settings)
    def totals(field):
        result = {}
        for run in runs:
            for key, value in getattr(run, field).items():
                result[key] = result.get(key, 0) + value
        return result
    # Local searches use independent candidate pools; merging selected lists is heuristic.
    return MiningResult(selected, settings, target_digit, len(X_target),
                        0 if X_other is None else len(X_other),
                        sum(r.evaluated_candidates for r in runs),
                        sum(r.frequent_candidates for r in runs), len(pool), [],
                        False, any(r.stopped_by_budget for r in runs),
                        any(r.truncated_by_beam for r in runs),
                        totals('evaluated_by_depth'), totals('evaluated_by_region'))


def mine_patterns(X_target, X_other=None, settings=None, target_digit=None):
    start = time.perf_counter()
    result = _mine(X_target, X_other, settings, target_digit)
    result.elapsed_seconds = time.perf_counter() - start
    return result


def save_patterns(result, path):
    """Portable JSON dictionary for concept functions and matching settings."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    doc = {'format': 'connected_boolean_concepts_v1',
           'settings': asdict(result.settings),
           'target_digit': result.target_digit,
           'summary': result.summary(),
           'patterns': [p.to_dict() for p in result.patterns]}
    dest.write_text(json.dumps(doc, indent=2), encoding='utf-8')
    return dest


def load_patterns(path):
    doc = json.loads(Path(path).read_text(encoding='utf-8'))
    if doc.get('format') != 'connected_boolean_concepts_v1':
        raise ValueError('Unrecognized concept-pattern JSON format')
    settings = PatternSettings(**doc['settings'])
    patterns = [ConceptPattern(
        literals=tuple((int(i), int(v)) for i, v in p['literals']),
        target_support=float(p['target_support']), other_support=float(p['other_support']),
        exact_support=float(p['exact_support']), contrast=float(p['contrast']),
        compactness=float(p['compactness']), score=float(p['score']),
        mismatch_override=p.get('mismatch_override'), origin=p.get('origin'))
        for p in doc['patterns']]
    return settings, patterns, doc.get('summary', {})
