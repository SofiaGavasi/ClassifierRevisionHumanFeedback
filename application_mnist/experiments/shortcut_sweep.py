"""Controlled MNIST shortcut variants for the unary-revision experiment.

This file extends rule_failure.py without changing the existing experiments.
All perturbations are deterministic and stored with every run's saved dataset.
"""

import numpy as np

from application_mnist.data.features import FeatureSpec, encode_boolean
from application_mnist.data.pipeline import BinaryTask, prepare_dataset


def marker_cells(grid, cell, shape):
    """Return the Boolean grid cells occupied by one cue.

    Geometries span different feature sets, not just different pixels inside
    a single binarized cell (which the classifier would see identically).
    """
    r, c = map(int, cell)
    if not (0 <= r < grid and 0 <= c < grid):
        raise ValueError('Marker anchor outside Boolean grid')
    if shape == 'single':
        offsets = [(0, 0)]
    elif shape == 'horizontal_pair':
        offsets = [(0, 0), (0, 1 if c < grid - 1 else -1)]
    elif shape == 'vertical_pair':
        offsets = [(0, 0), (1 if r < grid - 1 else -1, 0)]
    elif shape == 'diagonal_pair':
        offsets = [(0, 0), (1 if r < grid - 1 else -1, 1 if c < grid - 1 else -1)]
    else:
        raise ValueError('Choose single, horizontal_pair, vertical_pair, diagonal_pair')
    return [(r + dr, c + dc) for dr, dc in offsets]


def marker_cells_at_resolution(grid, cell, shape):
    """Keep the marker's PHYSICAL pixel footprint fixed across 7x7 and 14x14.

    All condition anchors are expressed on the original 7x7 grid. A 7x7 cue
    cell covers 4x4 MNIST pixels; on 14x14, that same area covers 2x2
    Boolean cells. The orientation and corner placement remain identical.
    """
    if grid not in (7, 14):
        raise ValueError('This matched-grid experiment supports grid=7 or 14')
    scale = grid // 7
    return [(r*scale+dr, c*scale+dc)
            for r, c in marker_cells(7, cell, shape)
            for dr in range(scale) for dc in range(scale)]


def add_cell_noise(images, spec, rate, seed, exclude_cells):
    """Flip randomly chosen entire Boolean cells; not independent pixel noise."""
    if not 0 <= rate <= 1:
        raise ValueError('Noise rate must be in [0,1]')
    original = np.asarray(images, dtype=np.uint8)
    changed = original.copy()
    if rate == 0:
        return changed
    n = spec.grid_size
    width = 28 // n
    X = encode_boolean(original, spec)
    rng = np.random.default_rng(seed)
    selected = rng.random((len(original), n*n)) < rate
    selected[:, list(exclude_cells)] = False
    for k in range(n*n):
        ids = np.flatnonzero(selected[:, k])
        if len(ids) == 0:
            continue
        r, c = divmod(k, n)
        changed[ids, r*width:(r+1)*width, c*width:(c+1)*width] = (
            (1 - X[ids, k]) * 255)[:, None, None]
    return changed


def place_marker(images, labels, grid, cell, shape, correlation, seed, cells=None):
    """Write a label-correlated cue into one or more Boolean grid cells."""
    if not 0 <= correlation <= 1:
        raise ValueError('Marker correlation must be in [0,1]')
    cells = marker_cells(grid, cell, shape) if cells is None else cells
    labels = np.asarray(labels, dtype=np.uint8)
    rng = np.random.default_rng(seed)
    on = (rng.random(len(labels)) < correlation) == (labels == 1)
    width = 28 // grid
    out = np.asarray(images, dtype=np.uint8).copy()
    for r, c in cells:
        out[:, r*width:(r+1)*width, c*width:(c+1)*width] = on[:, None, None] * 255
    return out, on.astype(np.uint8)


def shortcut_variant(raw, *, grid=7, threshold=0.2, marker_cell=(0, 0),
                     marker_shape='single', train_correlation=0.97,
                     evaluation_correlation=0.05, train_noise=0.0,
                     evaluation_noise=0.0, train_limit=1600, test_limit=400,
                     val_fraction=0.2, seed=10, task=None):
    """Make leak-free, paired, reproducible MNIST splits with a controlled shortcut.

    Source image IDs are identical for different conditions at the same seed.
    Only the added cue/noise differs. Validation is used for feedback, never test.
    """
    task = task or BinaryTask(kind='pair', positive_digit=3, negative_digit=8)
    spec = FeatureSpec(grid_size=grid, threshold=threshold)
    data = prepare_dataset(raw, task=task, features=spec,
                           train_limit=train_limit, test_limit=test_limit,
                           val_fraction=val_fraction, seed=seed)
    cell = tuple(map(int, marker_cell))
    actual_cells = marker_cells_at_resolution(grid, cell, marker_shape)
    feature_ids = [r*grid + c for r, c in actual_cells]
    data['metadata']['scenario'] = 'shortcut_marker'
    data['metadata']['scenario_details'] = {
        'description': 'Controlled shortcut cue at chosen cell, with optional Boolean-cell noise',
        'marker_cell': list(cell), 'marker_shape': marker_shape,
        'train_correlation': float(train_correlation),
        'evaluation_correlation': float(evaluation_correlation),
        'train_noise_rate': float(train_noise),
        'evaluation_noise_rate': float(evaluation_noise),
        'marker_feature_index': int(feature_ids[0]),
        'marker_feature_indices': feature_ids,
        'marker_cells': actual_cells,
        'reference_grid': 7, 'physical_cue_pixels_per_base_cell': 4,
        'physical_noise_grid': 7,
        'warning': 'Synthetic marker and cell-flip corruption; not untouched MNIST images.'}
    # Make the NOISE, like the marker, physically identical across grid resolutions.
    # Flip 4x4 reference cells; a 14x14 model sees four Boolean features per flipped block.
    noise_spec = FeatureSpec(grid_size=7, threshold=threshold)
    noise_excluded = [r*7 + c for r, c in marker_cells(7, cell, marker_shape)]
    for split, j in [('train', 0), ('val', 1), ('test', 2)]:
        imgs = data[f'{split}_images'].copy()
        data[f'{split}_clean_images'] = imgs.copy()
        data[f'{split}_clean_features'] = data[f'{split}_features'].copy()
        noise = train_noise if split == 'train' else evaluation_noise
        altered = add_cell_noise(imgs, noise_spec, noise, seed*101 + j + 11, noise_excluded)
        corr = train_correlation if split == 'train' else evaluation_correlation
        altered, marker = place_marker(altered, data[f'{split}_labels'], grid,
                                       cell, marker_shape, corr,
                                       seed*101 + j + 37, cells=actual_cells)
        data[f'{split}_images'] = altered
        data[f'{split}_features'] = encode_boolean(altered, spec).astype(np.uint8)
        data[f'{split}_marker'] = marker
        if not np.all(data[f'{split}_features'][:, feature_ids] == marker[:, None]):
            raise AssertionError('Marker is not correctly represented by Boolean features')
    return data


def pilot_conditions():
    """Fixed, explicitly motivated conditions, not selected from outcomes."""
    return [
        {'name': 'random_cue', 'cell': (0, 0), 'shape': 'single', 'train_corr': .50, 'eval_corr': .50, 'train_noise': 0., 'eval_noise': 0.},
        {'name': 'stable_cue', 'cell': (0, 0), 'shape': 'single', 'train_corr': .97, 'eval_corr': .97, 'train_noise': 0., 'eval_noise': 0.},
        {'name': 'reversed_tl_square', 'cell': (0, 0), 'shape': 'single', 'train_corr': .97, 'eval_corr': .05, 'train_noise': 0., 'eval_noise': 0.},
        {'name': 'reversed_tr_bar', 'cell': (0, 6), 'shape': 'horizontal_pair', 'train_corr': .97, 'eval_corr': .05, 'train_noise': 0., 'eval_noise': 0.},
        {'name': 'reversed_bl_vertical', 'cell': (6, 0), 'shape': 'vertical_pair', 'train_corr': .97, 'eval_corr': .05, 'train_noise': 0., 'eval_noise': 0.},
        {'name': 'reversed_br_diagonal', 'cell': (6, 6), 'shape': 'diagonal_pair', 'train_corr': .97, 'eval_corr': .05, 'train_noise': 0., 'eval_noise': 0.},
        {'name': 'weak_shortcut', 'cell': (0, 0), 'shape': 'single', 'train_corr': .80, 'eval_corr': .20, 'train_noise': 0., 'eval_noise': 0.},
        {'name': 'reversed_with_noise', 'cell': (0, 0), 'shape': 'single', 'train_corr': .97, 'eval_corr': .05, 'train_noise': .02, 'eval_noise': .02},
        {'name': 'reversed_eval_noise', 'cell': (0, 0), 'shape': 'single', 'train_corr': .97, 'eval_corr': .05, 'train_noise': 0., 'eval_noise': .04},
    ]


def make_condition_data(raw, condition, *, grid=7, threshold=.2,
                        train_limit=1600, test_limit=400, seed=10):
    return shortcut_variant(raw, grid=grid, threshold=threshold,
        marker_cell=condition['cell'], marker_shape=condition['shape'],
        train_correlation=condition['train_corr'],
        evaluation_correlation=condition['eval_corr'],
        train_noise=condition['train_noise'], evaluation_noise=condition['eval_noise'],
        train_limit=train_limit, test_limit=test_limit, seed=seed)
