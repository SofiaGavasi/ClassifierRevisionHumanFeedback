"""Static matplotlib visualizations; no widgets, no new plotting dependencies."""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Rectangle, Patch

from .miner import matches

_TEMPLATE_CMAP = ListedColormap(['#f2a65a', '#f1f3f5', '#3659ad'])
_TEMPLATE_NORM = BoundaryNorm([-1.5, -0.5, 0.5, 1.5], _TEMPLATE_CMAP.N)


def template(pattern, grid_size):
    """-1 = no ink required; 0 = free; +1 = ink required."""
    canvas = np.zeros((grid_size, grid_size), dtype=np.int8)
    for pos, value in pattern.literals:
        canvas[divmod(pos, grid_size)] = 1 if value else -1
    return canvas


def plot_concept_gallery(patterns, grid_size, count=12, title='Discovered connected concepts'):
    items = list(patterns)[:count]
    if not items:
        raise ValueError('No patterns to display; lower min_support or min_literals')
    cols = min(4, len(items))
    rows = (len(items) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.2, rows * 3.5 + 1.4), squeeze=False)
    for ax in axes.ravel():
        ax.axis('off')
    for j, (ax, p) in enumerate(zip(axes.ravel(), items)):
        ax.imshow(template(p, grid_size), cmap=_TEMPLATE_CMAP, norm=_TEMPLATE_NORM, interpolation='nearest')
        ax.set_title(f'Concept {j + 1}  |  {p.size} conditions\n'
                     f'target {p.target_support:.0%}  ·  other {p.other_support:.0%}', fontsize=9, pad=10)
        ax.set_xticks(np.arange(-.5, grid_size, 1), minor=True)
        ax.set_yticks(np.arange(-.5, grid_size, 1), minor=True)
        ax.grid(which='minor', color='#c8cbd1', linewidth=.35)
        ax.tick_params(which='both', left=False, bottom=False, labelleft=False, labelbottom=False)
        ax.axis('on')
    fig.suptitle(title, fontweight='bold', fontsize=15, y=0.98)
    fig.legend(handles=[Patch(facecolor='#3659ad', label='Ink required'),
                        Patch(facecolor='#f2a65a', label='No ink required'),
                        Patch(facecolor='#f1f3f5', edgecolor='#999999', label='Unconstrained')],
               loc='lower center', bbox_to_anchor=(.5, 0.005), ncol=3, frameon=False)
    fig.subplots_adjust(left=.035, right=.965, bottom=.095, top=.91, wspace=.28, hspace=.64)
    return fig


def plot_frequency_maps(X_target, X_other, grid_size, label_target='Target', label_other='Other'):
    if len(X_target) == 0 or len(X_other) == 0:
        raise ValueError('Both groups must contain data')
    a = np.asarray(X_target).mean(axis=0).reshape(grid_size, grid_size)
    b = np.asarray(X_other).mean(axis=0).reshape(grid_size, grid_size)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for ax, data, name, limits in zip(axes, [a, b, a - b],
                                      [f'{label_target} · ink frequency', f'{label_other} · ink frequency', 'Target minus other'],
                                      [(0, 1), (0, 1), (-1, 1)]):
        im = ax.imshow(data, cmap='RdBu_r' if limits[0] < 0 else 'Greys',
                       vmin=limits[0], vmax=limits[1], interpolation='nearest')
        ax.set_title(name)
        ax.axis('off')
        fig.colorbar(im, ax=ax, shrink=.75)
    fig.tight_layout()
    return fig


def plot_tradeoff(patterns):
    if not patterns:
        raise ValueError('No patterns to plot')
    fig, ax = plt.subplots(figsize=(7, 4.5))
    p = list(patterns)
    im = ax.scatter([x.size for x in p], [x.target_support for x in p],
                    c=[x.contrast for x in p], s=[30 + x.score * 60 for x in p],
                    cmap='coolwarm', edgecolors='black', linewidths=.4)
    for j, x in enumerate(p):
        ax.annotate(str(j+1), (x.size, x.target_support), xytext=(3, 3),
                    textcoords='offset points', fontsize=8)
    ax.set_xlabel('Number of aggregated pixel conditions')
    ax.set_ylabel('Target-class frequency (training only)')
    ax.set_title('Concept size versus recurrence')
    fig.colorbar(im, ax=ax, label='Target minus other support')
    fig.tight_layout()
    return fig


def plot_matched_examples(pattern, X, images, grid_size, mismatch_budget=0,
                          count=6, seed=10, title='Real training images matching a discovered concept'):
    X = np.asarray(X)
    images = np.asarray(images)
    if len(X) != len(images) or images.shape[1:] != (28, 28):
        raise ValueError('X and images must be aligned; images must be 28×28')
    matching_indices = np.flatnonzero(matches(X, pattern.literals, mismatch_budget))
    if not len(matching_indices):
        raise ValueError('No matching training images')
    rng = np.random.default_rng(seed)
    shown = rng.choice(matching_indices, min(count, len(matching_indices)), replace=False)
    fig, axes = plt.subplots(1, len(shown), figsize=(len(shown)*2.1, 2.8), squeeze=False)
    pixel_size = 28 / grid_size
    for ax, idx in zip(axes.ravel(), shown):
        ax.imshow(images[idx], cmap='gray', vmin=0, vmax=255)
        for cell, req in pattern.literals:
            r, c = divmod(cell, grid_size)
            ax.add_patch(Rectangle((c*pixel_size-.5, r*pixel_size-.5), pixel_size, pixel_size,
                                   fill=False, linewidth=1.4,
                                   edgecolor='#3da5ff' if req else '#ffa546'))
        ax.set_title(f'Train #{int(idx)}', fontsize=9)
        ax.axis('off')
    fig.suptitle(f'{title}\nBlue: ink required  ·  Orange: no ink required', fontsize=12)
    fig.tight_layout()
    return fig


def plot_activations(X, patterns, limit=70, max_patterns=20, seed=10, mismatch_budget=0):
    from .miner import transform
    rng = np.random.default_rng(seed)
    sample = rng.choice(len(X), min(len(X), limit), replace=False)
    mat = transform(np.asarray(X)[sample], patterns[:max_patterns], mismatch_budget)
    # Use exact matches for a conservative visualization, independent of mining fuzziness.
    fig, ax = plt.subplots(figsize=(max(5, mat.shape[1]*.4), 5))
    im = ax.imshow(mat, cmap='Blues', interpolation='nearest', aspect='auto', vmin=0, vmax=1)
    ax.set_xlabel('Concept ID')
    ax.set_ylabel('Sampled target-class training image')
    ax.set_title('Activation of learned concept functions')
    ax.set_xticks(np.arange(mat.shape[1]), [str(i+1) for i in range(mat.shape[1])])
    fig.colorbar(im, ax=ax, fraction=.02, pad=.02)
    fig.tight_layout()
    return fig
