"""Train Revision-page classifiers from a saved concept dictionary without mining.

New data preparation remains the responsibility of the existing ARS trainer.
Dictionary reuse is deliberately strict: require the matching training split and
feature encoding, and let the user choose among compatible saved populations.
"""
from pathlib import Path
from typing import Literal
from threading import RLock
from collections import OrderedDict
from uuid import uuid4
import json
import shutil
import tempfile

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from application_mnist.data.pipeline import load_prepared, BinaryTask
from application_mnist.data.representations import apply_representation, training_fingerprint
from application_mnist.concept_patterns.miner import load_patterns
from application_mnist.experiments.ars_suite import stable_id, file_hash, write_json, save_tree_asset, verify_asset
from . import concepts
from .ars import backend, Train, train_into

router = APIRouter(prefix='/api/revision-training')
lock = RLock()


def relative(path):
    return path.resolve().relative_to(concepts.ROOT.resolve()).as_posix()


def read_dictionary(value):
    path = concepts.checked_path(value, 'concepts.json')
    doc = json.loads(path.read_text(encoding='utf-8'))
    settings, patterns, _ = load_patterns(path)
    provenance = doc.get('provenance', {})
    if not patterns or not provenance.get('training_fingerprint') or not provenance.get('feature_spec'):
        raise ValueError('This dictionary has no concepts or verifiable training provenance. Save it again in Concepts.')
    return path, doc, settings, patterns


@router.get('/dictionaries')
def dictionaries():
    entries = []
    for path in sorted(set(concepts.files_named('concepts.json'))):
        try:
            value = relative(path)
            path, doc, settings, patterns = read_dictionary(value)
            provenance = doc['provenance']
            task = provenance.get('task')
            entries.append(dict(path=value, name=path.parent.name, count=len(patterns),
                                task=BinaryTask(**task).name if task else 'Unknown task',
                                grid=settings.grid_size, threshold=provenance['feature_spec']['threshold'],
                                method=provenance.get('discovery_method', 'discovered')))
        except (OSError, ValueError, KeyError, TypeError):
            # Unverifiable legacy dictionaries must not be used silently.
            continue
    return {'dictionaries': entries}


def matching_source(path, provenance):
    """Inspect only metadata and training arrays for an exact training match."""
    with np.load(path, allow_pickle=False) as archive:
        meta = json.loads(str(archive['metadata_json'].item()))
        if meta.get('feature_spec') != provenance['feature_spec']:
            return None
        if provenance.get('task') and meta.get('task') != provenance['task']:
            return None
        rep = meta.get('representation', {})
        # An embedded fingerprint is a useful prefilter, not proof of identity.
        embedded = rep.get('dictionary', {}).get('provenance', {}).get('training_fingerprint')
        if embedded and embedded != provenance['training_fingerprint']:
            return None
        arrays = {key: archive[key] for key in ('train_images', 'train_labels', 'train_digit_labels', 'train_source_indices') if key in archive}
        arrays['train_features'] = archive['train_features' if rep.get('mode', 'pixels') == 'pixels' else 'train_pixel_features']
        if training_fingerprint(arrays) != provenance['training_fingerprint']:
            return None
        return dict(path=relative(path), task=meta.get('task_name', 'unknown'),
                    condition=meta.get('scenario', 'normal'), grid=meta['feature_spec']['grid_size'],
                    threshold=meta['feature_spec']['threshold'],
                    train=len(arrays['train_labels']), validation=len(archive['val_labels']), test=len(archive['test_labels']))


class DictionarySource(BaseModel):
    dictionary: str


@router.post('/sources')
def sources(req: DictionarySource):
    try:
        path, doc, _, _ = read_dictionary(req.dictionary)
        # Prefer the dictionary's own concept export. Then suite assets, then
        # other saved splits. Several shifts can share a training fingerprint.
        candidates = sorted(path.parent.glob('*.npz'))
        for parent in (path.parent.parent, path.parent.parent.parent):
            if parent.is_relative_to(concepts.ROOT.resolve()) and parent != concepts.ROOT.resolve():
                for name in ('prepared', 'assets'):
                    candidates.extend(sorted((parent / name).rglob('*.npz')))
        candidates.extend(sorted(concepts.files_named('*.npz')))
        candidates.extend(sorted((concepts.ROOT/'decision_tree'/'outputs').rglob('data.npz')))
        result, seen = [], set()
        for candidate in candidates:
            try:
                candidate = candidate.resolve()
                if candidate in seen or not candidate.is_relative_to(concepts.ROOT.resolve()):
                    continue
                seen.add(candidate)
                match = matching_source(candidate, doc['provenance'])
                if match is not None:
                    result.append(match)
            except (OSError, KeyError, ValueError, TypeError):
                continue
        return {'sources': result}
    except (OSError, KeyError, ValueError, TypeError) as exc:
        raise HTTPException(400, str(exc)) from exc


class DictionaryTrain(DictionarySource):
    dataset: str
    representation: Literal['concepts', 'hybrid'] = 'concepts'
    max_depth: int | None = Field(5, ge=1, le=30)
    min_samples_leaf: int = Field(5, ge=1, le=1000)
    ccp_alpha: float = Field(0, ge=0, le=1)
    criterion: Literal['gini', 'entropy'] = 'gini'
    seed: int = Field(10, ge=0, le=2**32-1000)
    feedback_fraction: float = Field(.25, gt=0, lt=1)


@router.post('/train-dictionary')
def train_dictionary(req: DictionaryTrain):
    # Legacy explicit persistent API; the Revision UI uses the preview endpoints.
    return train_dictionary_into(req, backend().OUTPUTS)

def train_dictionary_into(req: DictionaryTrain, output):
    temporary = None
    try:
        with lock:
            dictionary, doc, _, _ = read_dictionary(req.dictionary)
            source = concepts.checked_path(req.dataset)
            if source.suffix.lower() != '.npz':
                raise ValueError('Select a prepared NPZ dataset')
            if matching_source(source, doc['provenance']) is None:
                raise ValueError('The selected dataset does not match the dictionary’s training split and encoding')
            # Hash the actual bytes so a modified dictionary or source produces
            # a different run instead of silently reusing an old model.
            config = dict(schema='ars_suite_v1', origin='revision_dictionary',
                          dictionary=relative(dictionary), dictionary_sha256=file_hash(dictionary),
                          source_dataset=relative(source), source_sha256=file_hash(source),
                          training=req.model_dump(), feedback_fraction=req.feedback_fraction)
            # Keep the final directory short: the descriptive dictionary name
            # remains in settings.json and models.csv. A long slug can make
            # Windows paths exceed MAX_PATH after the temporary directory is
            # renamed into place. The hash already uniquely identifies the run.
            run = f'revision_dictionary_{stable_id(config)}'
            out = output / run
            pixels = concepts.pixel_data(load_prepared(source))
            data = apply_representation(pixels, dictionary, req.representation)
            if file_hash(dictionary) != config['dictionary_sha256'] or file_hash(source) != config['source_sha256']:
                raise ValueError('Dictionary or dataset changed while loading; try again')
            metadata = data['metadata']
            # Keep the actual saved train/validation/test data. Reserve a new
            # reproducible validation partition without consulting its labels.
            order = np.random.default_rng(req.seed+901).permutation(len(data['val_labels']))
            if len(order) < 2:
                raise ValueError('Need at least two validation images')
            n = max(1, min(len(order)-1, round(req.feedback_fraction*len(order))))
            data['ars_feedback_indices'] = np.sort(order[:n])
            data['ars_query_indices'] = np.sort(order[n:])
            options = {k: getattr(req, k) for k in ('max_depth', 'min_samples_leaf', 'ccp_alpha', 'criterion', 'seed')}
            task = metadata['task']
            condition = metadata.get('scenario', 'normal')
            grid = metadata['feature_spec']['grid_size']
            mid = stable_id(dict(config=config, task=task, grid=grid, condition=condition))
            row = dict(model_id=mid, task=metadata['task_name'], task_spec=task, grid=grid,
                       condition=condition, scenario_kind=metadata.get('ars_condition', {}).get('kind', 'saved_dataset'),
                       data_seed=metadata.get('seed', req.seed), representation=req.representation,
                       tree='saved_dictionary', tree_seed=req.seed, requested_depth=req.max_depth,
                       min_leaf=req.min_samples_leaf, dictionary=relative(dictionary))
            if out.exists():
                if json.loads((out/'settings.json').read_text(encoding='utf-8')) != config:
                    raise ValueError('Existing run settings differ')
                asset = out/'assets'/mid
                verify_asset(asset, json.loads((asset/'manifest.json').read_text(encoding='utf-8')))
                if not (out/'models.csv').is_file():
                    raise ValueError('Saved model index missing')
            else:
                output.mkdir(parents=True, exist_ok=True)
                temporary = Path(tempfile.mkdtemp(prefix='.revision_dictionary_', dir=output))
                row = save_tree_asset(data, temporary/'assets'/mid, row, options)
                write_json(temporary/'settings.json', config)
                pd.DataFrame([row]).to_csv(temporary/'models.csv', index=False)
                temporary.rename(out)
            return {'run': run, 'model_id': mid}
    except Exception as exc:
        raise HTTPException(400, f'{type(exc).__name__}: {exc}') from exc
    finally:
        if temporary is not None and temporary.exists():
            shutil.rmtree(temporary)


# Drafts live outside the repository and therefore cannot appear in the saved
# model/dictionary catalogs. TemporaryDirectory also cleans up on normal exit.
DRAFT_PREFIX = 'draft--'
DRAFT_LIMIT = 4
_drafts = OrderedDict()


def draft_path(run):
    with lock:
        entry = _drafts.get(run)
        if entry is None:
            raise HTTPException(404, 'Unsaved classifier expired or was discarded. Train it again.')
        return entry['folder']


def clear_revision_caches():
    app = backend()
    app.ars_revision_models.clear()
    for cached in (app.table, app.settings, app.prepared_data, app.fitted_tree):
        cached.cache_clear()


def remove_draft(run):
    entry = _drafts.pop(run, None)
    if entry:
        clear_revision_caches()
        entry['temporary'].cleanup()


def create_draft(work):
    with lock:
        temporary = tempfile.TemporaryDirectory(prefix='mrev_')
        try:
            result = work(Path(temporary.name))
            run = DRAFT_PREFIX + uuid4().hex
            _drafts[run] = dict(temporary=temporary, folder=Path(temporary.name)/result['run'],
                                model_id=result['model_id'], saved_prefix=('revision_dictionary_' if result['run'].startswith('revision_dictionary_') else 'revision_model_'))
            while len(_drafts) > DRAFT_LIMIT:
                remove_draft(next(iter(_drafts)))
            return {'run':run, 'model_id':result['model_id']}
        except Exception:
            temporary.cleanup()
            raise


@router.post('/preview-dictionary')
def preview_dictionary(req: DictionaryTrain):
    return create_draft(lambda root: train_dictionary_into(req, root))


@router.post('/preview-new')
def preview_new(req: Train):
    return create_draft(lambda root: train_into(req, root))


class DraftRequest(BaseModel):
    run: str


@router.post('/discard')
def discard(req: DraftRequest):
    with lock:
        # Idempotent, including after server restart or cache eviction.
        remove_draft(req.run)
    return {'discarded': True}


@router.post('/save')
def save_draft(req: DraftRequest):
    with lock:
        folder = draft_path(req.run)
        entry = _drafts[req.run]
        mid = entry['model_id']
        asset = folder/'assets'/mid
        output = backend().OUTPUTS
        # Keep names short on Windows, and never replace an existing saved run.
        run = entry['saved_prefix'] + req.run.removeprefix(DRAFT_PREFIX)[:20]
        target = output/run
        temporary = None
        try:
            verify_asset(asset, json.loads((asset/'manifest.json').read_text(encoding='utf-8')))
            if target.exists():
                raise ValueError('Saved destination already exists; refusing to overwrite it')
            output.mkdir(parents=True, exist_ok=True)
            temporary = Path(tempfile.mkdtemp(prefix='.rev_', dir=output))
            shutil.copytree(folder, temporary, dirs_exist_ok=True)
            verify_asset(temporary/'assets'/mid, json.loads((asset/'manifest.json').read_text(encoding='utf-8')))
            temporary.rename(target)
        except Exception as exc:
            raise HTTPException(400, f'{type(exc).__name__}: {exc}') from exc
        finally:
            if temporary is not None and temporary.exists():
                shutil.rmtree(temporary)
        remove_draft(req.run)
        return {'run':run, 'model_id':mid}
