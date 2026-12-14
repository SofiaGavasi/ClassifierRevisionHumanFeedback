
from __future__ import annotations

import re
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

_PATTERN = re.compile(r'^ink_r(\d+)_c(\d+)$')


def boolean_grids(data, split):
    """Return the actual Boolean image grids, not the concept activation vectors."""
    from application_mnist.data.features import FeatureSpec, encode_boolean
    spec = FeatureSpec(**data['metadata']['feature_spec'])
    mode = data['metadata'].get('representation', {}).get('mode', 'pixels')
    if f'{split}_pixel_features' in data:
        pixels = data[f'{split}_pixel_features']
    elif mode == 'pixels':
        pixels = data[f'{split}_features']
    elif mode == 'hybrid':
        pixels = data[f'{split}_features'][:, :spec.n_features]
    else:
        pixels = encode_boolean(data[f'{split}_images'], spec)
    return np.asarray(pixels).reshape(-1, spec.grid_size, spec.grid_size)


def draw_grid(ax, image):
    ax.imshow(image, cmap='gray', vmin=0, vmax=1, interpolation='nearest')
    ax.axis('off')


def plot_instance_reason(data, *, split, index, term=None, title='Sufficient reason', show_boolean=True, show_original=False):
    grid_image = boolean_grids(data, split)[index]
    grid = grid_image.shape[0]
    if term is None:
        fig, axes = plt.subplots(1, 2 if show_original else 1,
                                 figsize=(8, 4) if show_original else (4, 4), squeeze=False)
        if show_original:
            axes[0, 0].imshow(data[f'{split}_images'][index], cmap='gray', vmin=0, vmax=255)
            axes[0, 0].set_title('Original MNIST (28 × 28)')
            axes[0, 0].axis('off')
        draw_grid(axes[0, -1], grid_image)
        axes[0, -1].set_title(f'Boolean input ({grid} × {grid})')
        fig.suptitle(title)
        fig.tight_layout()
        return fig
    if data['metadata'].get('representation', {}).get('mode', 'pixels') != 'pixels':
        return plot_concept_reason(data, split, index, term, title)
    fig, ax = plt.subplots(figsize=(4, 4))
    draw_pixel_reason(ax, grid_image, term, data[f'{split}_features'][index])
    ax.set_title(f'{grid} × {grid} Boolean grid')
    fig.suptitle(title + '\nBlue: ink required | Orange: blank required', fontsize=10)
    fig.tight_layout()
    return fig


def draw_pixel_reason(ax, image, reason, vector=None):
    draw_grid(ax, image)
    grid = image.shape[0]
    for feature, truth in reason:
        row, col = divmod(feature, grid)
        agrees = vector is None or bool(vector[feature]) == bool(truth)
        ax.add_patch(Rectangle((col-.5, row-.5), 1, 1, linewidth=2.5,
                               edgecolor='#3182CE' if truth else '#ED8936',
                               fill=False, linestyle='-' if agrees else '--'))


def plot_reasons_grid(data, *, split, index, reasons, max_show=4):
    rows = list(reasons[:max_show])
    if not rows:
        return None
    image = boolean_grids(data, split)[index]
    vector = data[f'{split}_features'][index]
    if data['metadata'].get('representation', {}).get('mode', 'pixels') != 'pixels':
        return plot_concept_rows(data, image, rows, vector=vector, title='Sufficient reasons')
    fig, axes = plt.subplots(1, len(rows), figsize=(3.4*len(rows), 3.6), squeeze=False)
    for i, (ax, reason) in enumerate(zip(axes[0], rows), 1):
        draw_pixel_reason(ax, image, reason, vector)
        ax.set_title(f'Reason {i} - {len(reason)} literals')
    fig.tight_layout()
    return fig


def concept_definition(data, index):
    from application_mnist.concept_patterns.miner import PatternSettings, pattern_mismatch_budget
    rep = data['metadata']['representation']
    doc = rep['dictionary']
    settings = PatternSettings(**doc['settings'])
    grid = settings.grid_size
    offset = grid**2 if rep['mode'] == 'hybrid' else 0
    if index < offset:
        return grid, [(index, 1)], 0, f'Pixel {index + 1}'
    pattern = doc['patterns'][index-offset]
    return grid, pattern['literals'], pattern_mismatch_budget(pattern, settings), f'Concept {index-offset+1}'


def draw_concept(ax, data, image, index, truth, vector=None):
    grid, literals, budget, name = concept_definition(data, index)
    draw_grid(ax, image)
    step = 1
    for cell, value in literals:
        row, col = divmod(cell, grid)
        color = '#3182CE' if value else '#ED8936'
        ax.add_patch(Rectangle((col*step-.5, row*step-.5), step, step,
                               edgecolor=color, facecolor=color, alpha=.28))
        ax.add_patch(Rectangle((col*step-.5, row*step-.5), step, step,
                               edgecolor=color, fill=False, linewidth=1.6,
                               linestyle='-' if truth else '--'))
    required = 'active' if truth else 'inactive'
    status = ''
    if vector is not None:
        actual = bool(vector[index])
        status = f'\nActual: {int(actual)} ({"matches" if actual == bool(truth) else "disagrees"})'
    ax.set_title(f'{name}: {required}\nTolerance: {budget}/{len(literals)}{status}', fontsize=9)
    ax.axis('off')


def plot_concept_rows(data, image, reasons, vector=None, title='Sufficient reason'):
    # Separate panels preserve the identity and polarity of overlapping concepts.
    rows = [list(reason) for reason in reasons]
    if not rows:
        return None
    # Wrap long reasons rather than creating an extremely wide figure.
    blocks = []
    for number, reason in enumerate(rows, 1):
        for start in range(0, max(1, len(reason)), 5):
            blocks.append((number, start, reason[start:start+5]))
    cols = 1 + max(len(items) for _, _, items in blocks)
    fig, axes = plt.subplots(len(blocks), cols, figsize=(3*cols, 3.2*len(blocks)), squeeze=False)
    for axs, (number, start, items) in zip(axes, blocks):
        for ax in axs:
            ax.axis('off')
        draw_grid(axs[0], image)
        axs[0].set_title(f'Reason {number}' + (' (continued)' if start else '') +
                         (' | True (empty)' if not items else ''))
        for ax, (index, truth) in zip(axs[1:], items):
            draw_concept(ax, data, image, index, truth, vector)
    fig.suptitle(title + '\nBlue: template ink | Orange: template blank | Dashed: detector required inactive', fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, .92])
    return fig


def plot_concept_reason(data, split, index, term=None, title='Sufficient reason'):
    image = boolean_grids(data, split)[index]
    if term is None:
        fig, ax = plt.subplots(figsize=(4, 4))
        draw_grid(ax, image)
        ax.set_title(title)
        ax.axis('off')
        return fig
    return plot_concept_rows(data, image, [term],
                             vector=data[f'{split}_features'][index], title=title)
