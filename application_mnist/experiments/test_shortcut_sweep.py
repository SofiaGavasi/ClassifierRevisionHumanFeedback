"""Run with: pytest application_mnist/experiments/test_shortcut_sweep.py"""

import numpy as np

from application_mnist.experiments.shortcut_sweep import (
    marker_cells, pilot_conditions, make_condition_data,
)


def fake_mnist():
    rng = np.random.default_rng(7)
    raw = {}
    for split, n in [('train', 50), ('test', 20)]:
        digits = np.repeat(np.arange(10, dtype=np.uint8), n)
        imgs = rng.integers(0, 60, (len(digits), 28, 28), dtype=np.uint8)
        for i, d in enumerate(digits):
            imgs[i, 6:20, 7+int(d)%9:9+int(d)%9] = 220
        raw[f'{split}_images'] = imgs
        raw[f'{split}_labels'] = digits
    return raw


def test_every_variant_marker_encoding_and_unmodified_originals():
    raw = fake_mnist()
    snapshot = raw['train_images'].copy()
    for config in pilot_conditions():
        data = make_condition_data(raw, config, train_limit=60, test_limit=30, seed=13)
        ids = data['metadata']['scenario_details']['marker_feature_indices']
        assert len(ids) == len(marker_cells(7, config['cell'], config['shape']))
        for split in ('train', 'val', 'test'):
            assert np.array_equal(data[f'{split}_features'][:, ids],
                                  np.repeat(data[f'{split}_marker'][:, None], len(ids), axis=1))
        assert np.array_equal(data['train_clean_images'], raw['train_images'][data['train_source_indices']])
    assert np.array_equal(snapshot, raw['train_images'])


def test_seed_reproducibility_and_paired_ids():
    raw = fake_mnist()
    conditions = pilot_conditions()
    a = make_condition_data(raw, conditions[2], train_limit=60, test_limit=30, seed=31)
    b = make_condition_data(raw, conditions[3], train_limit=60, test_limit=30, seed=31)
    c = make_condition_data(raw, conditions[2], train_limit=60, test_limit=30, seed=31)
    for split in ('train', 'val', 'test'):
        assert np.array_equal(a[f'{split}_source_indices'], b[f'{split}_source_indices'])
        assert np.array_equal(a[f'{split}_images'], c[f'{split}_images'])
    assert not np.array_equal(a['val_images'], b['val_images'])


def test_7_14_same_physical_markers_and_paired_underlying_samples():
    from application_mnist.experiments.shortcut_sweep import marker_cells_at_resolution
    raw = fake_mnist()
    for config in pilot_conditions():
        a = make_condition_data(raw, config, grid=7, train_limit=60, test_limit=30, seed=13)
        b = make_condition_data(raw, config, grid=14, train_limit=60, test_limit=30, seed=13)
        for split in ('train', 'val', 'test'):
            assert np.array_equal(a[f'{split}_source_indices'], b[f'{split}_source_indices'])
            assert np.array_equal(a[f'{split}_images'], b[f'{split}_images'])
            for d, grid in ((a, 7), (b, 14)):
                ids = d['metadata']['scenario_details']['marker_feature_indices']
                assert np.array_equal(d[f'{split}_features'][:, ids],
                        np.repeat(d[f'{split}_marker'][:, None], len(ids), axis=1))
        assert len(marker_cells_at_resolution(14, config['cell'], config['shape'])) == 4 * len(marker_cells_at_resolution(7, config['cell'], config['shape']))


def test_same_tree_hyperparams_deterministic_for_matching_setup():
    from application_mnist.decision_tree.training import TreeSettings, fit_tree
    raw = fake_mnist()
    config = pilot_conditions()[2]
    for grid in (7, 14):
        d = make_condition_data(raw, config, grid=grid, train_limit=60, test_limit=30, seed=13)
        for depth, leaf in [(3, 10), (5, 5), (None, 2)]:
            settings = TreeSettings(max_depth=depth, min_samples_leaf=leaf, seed=13)
            t1, t2 = fit_tree(d, settings), fit_tree(d, settings)
            assert np.array_equal(t1.predict(d['val_features']), t2.predict(d['val_features']))
