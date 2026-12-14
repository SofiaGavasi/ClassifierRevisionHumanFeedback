"""Storage-level groups for completed rule-failure runs (07/08).

Each member keeps its original CSVs, settings and exact model assets. No merged
copies or symlinks are needed. Qualified model IDs are unique within a group.
This is distinct from the preparation-only ARS suite format (notebook 09).
"""
import csv
import hashlib
import json
from pathlib import Path
import re
import shutil

FILES = ('models.csv', 'mistakes.csv', 'revisions.csv', 'settings.json')
MARKER = 'run_group.json'
FORMAT = 'revision_run_group_v1'


def _name(value):
    if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', value) or value in ('.', '..'):
        raise ValueError(f'Invalid directory name: {value!r}')
    return value


def is_group(folder):
    try:
        return json.loads((Path(folder) / MARKER).read_text(encoding='utf-8')).get('format') == FORMAT
    except (OSError, ValueError, AttributeError):
        return False


def ensure_group(outputs, name):
    folder = Path(outputs) / _name(name)
    if folder.exists() and not is_group(folder) and any(folder.iterdir()):
        raise ValueError(f'Not a revision run group: {folder}; choose another suite name')
    (folder / 'runs').mkdir(parents=True, exist_ok=True)
    # The marker is written only once; it is not a mutable member index.
    if not is_group(folder):
        (folder / MARKER).write_text(json.dumps({'format': FORMAT}, indent=2)+'\n', encoding='utf-8')
    return folder


def member_name(label, configuration):
    """Stable names include all settings that determine the experiment."""
    identity = json.dumps(configuration, sort_keys=True, separators=(',', ':'))
    digest = hashlib.blake2s(identity.encode(), digest_size=8).hexdigest()
    return f'{_name(label)}_{digest}'


def read_rows(folder, filename):
    if filename not in FILES[:3]:
        raise ValueError('Unknown experiment table')
    with (Path(folder) / filename).open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def complete_member(folder):
    """Do not expose a run until its saved feedback rows and assets exist.

    Search errors/incomplete PI enumeration are legitimate completed outcomes.
    """
    folder = Path(folder)
    if not all((folder / f).is_file() for f in FILES):
        return False
    try:
        settings = json.loads((folder / 'settings.json').read_text(encoding='utf-8'))
        models = read_rows(folder, 'models.csv')
        mistakes = read_rows(folder, 'mistakes.csv')
        if settings.get('scenario_storage') != 'v1' or len(models) != 1:
            return False
        model = models[0]
        mid = _name(model['model_id'])
        if model.get('status') != 'ok' or len(mistakes) != int(model['n_mistakes']):
            return False
        if any(m.get('model_id') != mid or not m.get('status') for m in mistakes):
            return False
        asset = folder / 'assets' / mid
        return all((asset / f).is_file() for f in ('data.npz', 'tree.joblib'))
    except (OSError, ValueError, KeyError, TypeError):
        return False


def members(group):
    if not is_group(group):
        return []
    parent = Path(group) / 'runs'
    if not parent.is_dir():
        return []
    return [p for p in sorted(parent.iterdir()) if p.is_dir() and not p.is_symlink() and complete_member(p)]


def qualified_id(member, model_id):
    return f'{_name(member)}::{_name(model_id)}'


def resolve_model(group, model_id):
    """Resolve a qualified ID to the original member path and original ID."""
    if not is_group(group):
        return Path(group), model_id
    member, sep, original = str(model_id).partition('::')
    if not sep:
        raise ValueError('Expected a qualified suite model ID')
    folder = Path(group) / 'runs' / _name(member)
    _name(original)
    if folder.is_symlink() or not complete_member(folder):
        raise ValueError('Unknown or incomplete suite member')
    if not any(r['model_id'] == original for r in read_rows(folder, 'models.csv')):
        raise ValueError('Unknown suite model ID')
    return folder, original


def group_rows(group, filename, model_id=None):
    """Join metadata on demand; scope candidate reads to a single member if possible."""
    if model_id is not None:
        folder, original = resolve_model(group, model_id)
        folders = [folder]
    else:
        folders = members(group)
        original = None
    rows = []
    for folder in folders:
        for row in read_rows(folder, filename):
            if original is not None and row['model_id'] != original:
                continue
            rows.append({**row, 'model_id': qualified_id(folder.name, row['model_id']),
                         'member_run': folder.name})
    return rows


def import_existing_runs(outputs, suite_name, run_names, *, move=False):
    """Explicitly import completed legacy scenario folders. Default copies;
    move=True relocates them (removing their separate frontend dropdown entries).
    Validate the whole request before changing any source. Never overwrite.
    """
    outputs = Path(outputs)
    group = ensure_group(outputs, suite_name)
    names = [_name(n) for n in run_names]
    if len(set(names)) != len(names):
        raise ValueError('Duplicate source runs')
    pairs = [(outputs / n, group / 'runs' / n) for n in names]
    for source, dest in pairs:
        if source.is_symlink() or not complete_member(source):
            raise ValueError(f'Not a completed scenario run: {source}')
        if dest.exists():
            raise FileExistsError(dest)
    for source, dest in pairs:
        if move:
            shutil.move(str(source), str(dest))
        else:
            shutil.copytree(source, dest)
    return group
