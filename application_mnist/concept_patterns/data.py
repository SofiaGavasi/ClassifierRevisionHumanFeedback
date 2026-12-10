"""Reuse the repository's existing MNIST and prepared-data paths."""

from pathlib import Path
import numpy as np

from application_mnist.data.features import FeatureSpec, encode_boolean
from application_mnist.data.mnist_io import load_mnist
from application_mnist.data.pipeline import BinaryTask, load_prepared, prepare_dataset


def training_split(grid_size=7, threshold=0.20, *, prepared_path=None,
                   pair=(3, 8), train_limit=2500, seed=10):
    """Return aligned training images, digit labels and Boolean features.

    If prepared_path is given, use its existing train split (and re-encode from
    preserved 28x28 train images when grid/threshold differs). Otherwise call
    the repository's standard MNIST raw loader and prepare_dataset, using the
    cache in application_mnist/data/raw/. Validation/test never used for mining.
    """
    spec = FeatureSpec(grid_size=grid_size, threshold=threshold)
    if prepared_path is not None:
        path = Path(prepared_path)
        if not path.is_file():
            raise FileNotFoundError(f'Prepared dataset not found: {path}')
        prepared = load_prepared(path)
        images = np.asarray(prepared['train_images'])
        labels = np.asarray(prepared['train_digit_labels'])
    else:
        raw = load_mnist()
        selected = prepare_dataset(raw, task=BinaryTask(kind='pair',
                    positive_digit=pair[0], negative_digit=pair[1]),
                    features=spec, train_limit=train_limit, val_fraction=.20, seed=seed)
        images = np.asarray(selected['train_images'])
        labels = np.asarray(selected['train_digit_labels'])
    features = encode_boolean(images, spec).astype(np.uint8)
    return {'train_images': images, 'train_features': features,
            'train_digit_labels': labels, 'feature_spec': spec,
            'source': str(prepared_path) if prepared_path else 'application_mnist/data/raw/'}
