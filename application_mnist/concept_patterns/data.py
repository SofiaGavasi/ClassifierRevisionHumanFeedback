"""Reuse the repository's MNIST preprocessing and keep the exact discovery split."""
from dataclasses import asdict
from pathlib import Path
import numpy as np

from application_mnist.data.features import FeatureSpec, encode_boolean
from application_mnist.data.mnist_io import load_mnist
from application_mnist.data.pipeline import BinaryTask, load_prepared, prepare_dataset


def training_split(grid_size=7, threshold=0.20, *, prepared_path=None,
                   pair=(3, 8), task=None, train_limit=2500, seed=10):
    spec = FeatureSpec(grid_size=grid_size, threshold=threshold)
    if prepared_path is not None:
        prepared = load_prepared(prepared_path)
        if prepared['metadata'].get('representation', {}).get('mode', 'pixels') != 'pixels':
            raise ValueError('Use an original pixel dataset for discovery')
        # Preserve the exact split even when changing the grid or threshold.
        prepared['metadata']['feature_spec'] = asdict(spec)
        prepared['metadata']['n_features'] = spec.n_features
        prepared['feature_names'] = np.asarray(spec.feature_names())
        for split in ('train', 'val', 'test'):
            for suffix in ('', '_clean'):
                key = f'{split}{suffix}_images'
                if key in prepared:
                    prepared[f'{split}{suffix}_features'] = encode_boolean(prepared[key], spec).astype(np.uint8)
    else:
        if task is None:
            task = BinaryTask('pair', positive_digit=pair[0], negative_digit=pair[1])
        prepared = prepare_dataset(load_mnist(), task=task,
                    features=spec, train_limit=train_limit, val_fraction=.20, seed=seed)
    return {'train_images': prepared['train_images'], 'train_features': prepared['train_features'],
            'train_digit_labels': prepared['train_digit_labels'], 'feature_spec': spec,
            'prepared': prepared,
            'source': str(prepared_path) if prepared_path else 'application_mnist/data/raw/'}


def class_names(prepared):
    """Describe the actual task, including any digit subset."""
    task = BinaryTask(**prepared['metadata']['task'])
    if task.kind == 'pair':
        return {1: f'Digit {task.positive_digit}', 0: f'Digit {task.negative_digit}'}
    digits = sorted(set(task.digits if task.digits is not None else range(10)))
    if task.kind == 'digit':
        positive = [task.positive_digit]
        negative = [d for d in digits if d != task.positive_digit]
        return {1: f'Digit {task.positive_digit}', 0: 'Digits ' + ', '.join(map(str, negative))}
    odd = task.positive_parity == 'odd'
    positive = [d for d in digits if (d % 2 == 1) == odd]
    negative = [d for d in digits if d not in positive]
    return {1: task.positive_parity.capitalize() + ' (' + ', '.join(map(str, positive)) + ')',
            0: ('Even' if odd else 'Odd') + ' (' + ', '.join(map(str, negative)) + ')'}
