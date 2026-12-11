import json
from dataclasses import replace
import numpy as np
import pytest
from .miner import PatternSettings, mine_patterns, transform, load_patterns
from .discover import discover
from application_mnist.data.pipeline import BinaryTask, prepare_dataset, save_prepared, load_prepared
from application_mnist.data.features import FeatureSpec
from application_mnist.data.representations import apply_representation, encode_for_dataset
from application_mnist.decision_tree.training import fit_tree
from application_mnist.decision_tree.boolean_formula import tree_to_dnf, assert_equivalent


def sample_data():
    rng = np.random.default_rng(42)
    y = np.tile([0, 1], 40).astype(np.uint8)
    X = rng.integers(0, 2, (len(y), 4, 4), dtype=np.uint8)
    X[y == 1, 0, :3] = 1
    X[y == 0, 0, :3] = 0
    images = X.repeat(7, axis=1).repeat(7, axis=2) * 255
    raw = dict(train_images=images, train_labels=y, test_images=images.copy(), test_labels=y.copy())
    return prepare_dataset(raw, task=BinaryTask('pair', positive_digit=1, negative_digit=0),
                           features=FeatureSpec(4), train_limit=60, test_limit=20)


@pytest.mark.parametrize('strategy', ['global_beam', 'local_search', 'random_restart', 'spatial_beam', 'diversity_beam', 'hybrid_beam'])
def test_search(strategy):
    data = sample_data()
    X, y = data['train_features'], data['train_labels']
    cfg = PatternSettings(grid_size=4, min_literals=2, max_literals=4, max_candidates=600,
                          beam_width=12, restarts=3, restart_width=5, search_strategy=strategy,
                          max_mismatches=1, mismatch_fraction=.3, min_exact_support=.02)
    a = mine_patterns(X[y==1], X[y==0], cfg)
    b = mine_patterns(X[y==1], X[y==0], cfg)
    assert a.patterns == b.patterns and a.patterns
    assert a.evaluated_candidates <= cfg.max_candidates
    assert sum(a.evaluated_by_depth.values()) == a.evaluated_candidates
    for p in a.patterns:
        assert np.isclose(transform(X[y==1], [p], cfg).mean(), p.target_support)
        cells = {i for i,v in p.literals}
        seen = {next(iter(cells))}
        while True:
            new = seen | {i for i in cells if any(abs(i//4-j//4)+abs(i%4-j%4)==1 for j in seen)}
            if new == seen: break
            seen = new
        assert seen == cells


def test_pipeline(tmp_path):
    data = sample_data()
    cfg = PatternSettings(grid_size=4, min_literals=2, max_literals=4, max_candidates=500, beam_width=20)
    dictionary = discover(data, cfg, tmp_path)
    for mode in ('concepts', 'hybrid'):
        converted = apply_representation(data, dictionary, mode)
        assert np.array_equal(encode_for_dataset(data['test_images'], converted), converted['test_features'])
        path = save_prepared(converted, tmp_path / (mode+'.npz'))
        loaded = load_prepared(path)
        model = fit_tree(loaded)
        dnf = tree_to_dnf(model, loaded['feature_names'])
        for split in ('train','val','test'):
            assert_equivalent(model, dnf, loaded[f'{split}_features'])
    changed = dict(data, train_images=data['train_images'][::-1])
    with pytest.raises(ValueError):
        apply_representation(changed, dictionary, 'concepts')


def test_saved_model_and_plots(tmp_path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from application_mnist.decision_tree.train_cli import main
    from application_mnist.decision_tree.visualize import plot_example, plot_used_regions
    from application_mnist.revision.plotting import plot_instance_reason
    from application_mnist.decision_tree.training import TreeSettings
    from application_mnist.data.representations import features_touching_pixels, flip_pixel_features, transform_pixels
    import joblib

    data = sample_data()
    pixel_path = save_prepared(data, tmp_path / 'pixels.npz')
    cfg = PatternSettings(grid_size=4, min_literals=2, max_literals=4, max_candidates=500, beam_width=20)
    dictionary = discover(data, cfg, tmp_path / 'dictionary')
    output = tmp_path / 'model'
    main(['--data', str(pixel_path), '--out', str(output), '--dictionary', str(dictionary),
          '--representation', 'concepts', '--depths', '2', '--min-leaf-sizes', '1'])
    loaded = load_prepared(output / 'data.npz')
    model = joblib.load(output / 'decision_tree.joblib')
    from application_mnist.revision.model_io import read_formula
    yes = read_formula(output / 'positive_formula.json')
    no = read_formula(output / 'negative_formula.json')
    X = loaded['val_features']
    assert_equivalent(model, yes, X)
    assert np.all(yes.evaluate(X) + no.evaluate(X) == 1)
    pixels = loaded['val_pixel_features'].copy()
    pixels[:, [0, 1]] = 1 - pixels[:, [0, 1]]
    assert np.array_equal(flip_pixel_features(loaded, 'val', [0, 1]), transform_pixels(pixels, loaded))
    assert all(0 <= i < len(loaded['feature_names']) for i in features_touching_pixels(loaded, [0, 1]))
    fig, _ = plot_example(model, loaded)
    plt.close(fig)
    plt.close(plot_used_regions(model, loaded))
    plt.close(plot_instance_reason(loaded, split='val', index=0, term=[(0, bool(X[0, 0]))]))
    assert json.loads((output / 'model_info.json').read_text())['representation']['mode'] == 'concepts'


def test_symbolic_revision(tmp_path):
    pytest.importorskip('pysdd')
    from application_mnist.decision_tree.train_cli import main
    from application_mnist.revision.model_io import load_experiment
    from application_mnist.revision.reasons import min_disagreement_reasons
    from application_mnist.revision.revise import apply_minimal_weakening, export_revision, load_revision
    data = sample_data()
    cfg = PatternSettings(grid_size=4, min_literals=2, max_literals=4, max_candidates=500, beam_width=20)
    dictionary = discover(data, cfg, tmp_path / 'dictionary')
    path = save_prepared(apply_representation(data, dictionary, 'concepts'), tmp_path / 'concepts.npz')
    output = tmp_path / 'model'
    main(['--data', str(path), '--out', str(output), '--depths', '2', '--min-leaf-sizes', '1'])
    ex = load_experiment(output)
    X = ex.data['val_features']
    predicted = ex.bdd.evaluate_batch(ex.root, X)
    assert set(predicted) == {0, 1}
    for desired in (0, 1):
        x = X[np.flatnonzero(predicted != desired)[0]]
        result = min_disagreement_reasons(ex.bdd, ex.root, x, desired_label=desired)
        assert result.reasons
        revision = apply_minimal_weakening(ex.bdd, ex.root, x, result.reasons[0],
                                           desired_label=desired, require_minimum_disagreement=result.nearest_distance)
        assert revision.target_label_after == desired and revision.preserved_old_target_class
        saved = export_revision(ex.bdd, revision, tmp_path / f'revision_{desired}.json', ex.feature_names, data=ex.data)
        bdd, root, metadata = load_revision(saved)
        assert bdd.evaluate(root, x) == desired
        assert metadata['feature_metadata']['representation']['mode'] == 'concepts'
