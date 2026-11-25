"""Extra analysis of SAVED revision-generalization results.

Reads the existing models/mistakes/revisions DataFrames. Does not train trees,
search for reasons, revise classifiers, or modify the experiment output files.

Unit of analysis: one feedback mistake (model_id, mistake_index), not one PI.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def _empty_plot(message, figsize=(8, 4)):
    fig, ax = plt.subplots(figsize=figsize)
    ax.text(0.5, 0.5, message, ha='center', va='center', transform=ax.transAxes)
    ax.axis('off')
    return fig


def _true(series):
    return series.fillna(False).astype(str).str.lower().eq('true')


def _tree_label(row):
    depth = 'unrestricted' if pd.isna(row['requested_depth']) else str(int(row['requested_depth']))
    leaf = str(int(row['min_leaf'])) if pd.notna(row['min_leaf']) else '?'
    return f"{row['tree']} (depth={depth}, leaf={leaf})"


def mistake_results(models, mistakes, revisions, split='test', complete_only=False):
    """One row per sampled feedback mistake; best candidate is an observed oracle.

    A successful mistake has any discovered revision with positive net gain.
    'Safe success' requires corrections > 0 and new_errors == 0.
    Search errors are flagged and should not enter denominators. A missing
    candidate is NOT evidence that no beneficial revision exists.
    """
    if split not in ('train', 'val', 'test'):
        raise ValueError('split must be train, val, or test')

    base = mistakes.copy()
    if base.empty:
        return pd.DataFrame()

    key = ['model_id', 'mistake_index']
    base = base.drop_duplicates(key)
    info = models[['model_id', 'requested_depth', 'min_leaf', 'actual_depth',
                   'leaves', 'used_variables', 'val_accuracy', 'test_accuracy']].drop_duplicates('model_id')
    base = base.merge(info, on='model_id', how='left', validate='many_to_one')
    base['tree_config'] = base.apply(_tree_label, axis=1)
    base['task_grid'] = base['task'].astype(str) + ' | ' + base['grid'].astype(str) + 'x' + base['grid'].astype(str)
    base['search_ok'] = base['status'].isin(['ok', 'no_candidates'])
    base['enumeration_complete'] = _true(base['enumeration_complete'])
    base['n_candidates'] = 0
    base['any_positive'] = False
    base['any_safe_positive'] = False
    for col in ['best_candidate_index', 'best_corrections', 'best_new_errors',
                'best_net_gain', 'best_changed', 'best_reach',
                'best_precision', 'best_safe_candidate_index',
                'best_safe_corrections', 'gain_spread']:
        base[col] = np.nan

    if not revisions.empty and split not in revisions['evaluation_split'].unique():
        raise ValueError(f'No revision data for evaluation split {split!r}')
    rows = revisions[revisions['evaluation_split'] == split].copy()
    if not rows.empty:
        # One candidate per mistake per split. The original runner's output
        # has one row per (mistake, candidate, evaluation_split).
        rows = rows.drop_duplicates(key + ['candidate_index'])
        flags = rows.assign(
            is_positive=rows['net_gain'] > 0,
            is_safe=(rows['corrections'] > 0) & (rows['new_errors'] == 0),
        )
        counts = (flags.groupby(key, dropna=False)
                  .agg(n_candidates=('candidate_index', 'nunique'),
                       any_positive=('is_positive', 'any'),
                       any_safe_positive=('is_safe', 'any'),
                       max_gain=('net_gain', 'max'),
                       min_gain=('net_gain', 'min'))
                  .reset_index())
        counts['gain_spread'] = counts['max_gain'] - counts['min_gain']
        counts = counts.drop(columns=['max_gain', 'min_gain'])

        # Oracle among DISCOVERED candidates: largest gain, then fewest new
        # errors, then most corrections, then lowest candidate_index.
        best = (rows.sort_values(key + ['net_gain', 'new_errors', 'corrections', 'candidate_index'],
                                 ascending=[True, True, False, True, False, True])
                .drop_duplicates(key))
        best = best[key + ['candidate_index', 'corrections', 'new_errors', 'net_gain',
                           'changed', 'revision_reach', 'revision_precision']]
        best = best.rename(columns={
            'candidate_index': 'best_candidate_index',
            'corrections': 'best_corrections',
            'new_errors': 'best_new_errors',
            'net_gain': 'best_net_gain',
            'changed': 'best_changed',
            'revision_reach': 'best_reach',
            'revision_precision': 'best_precision',
        })
        # Among zero-error positive revisions, choose the one correcting most.
        safe = rows[(rows['new_errors'] == 0) & (rows['corrections'] > 0)]
        safe = (safe.sort_values(key + ['corrections', 'candidate_index'],
                                ascending=[True, True, False, True])
                .drop_duplicates(key))
        safe = safe[key + ['candidate_index', 'corrections']].rename(columns={
            'candidate_index': 'best_safe_candidate_index',
            'corrections': 'best_safe_corrections',
        })
        # Update by aligned key without altering the saved DataFrames.
        extra = counts.merge(best, on=key, validate='one_to_one').merge(safe, on=key, how='left', validate='one_to_one')
        base = base.set_index(key)
        extra = extra.set_index(key)
        for col in extra.columns:
            base.loc[base.index.intersection(extra.index), col] = extra[col]
        base = base.reset_index()

    base['n_candidates'] = base['n_candidates'].fillna(0).astype(int)
    base['any_positive'] = _true(base['any_positive'])
    base['any_safe_positive'] = _true(base['any_safe_positive'])
    if complete_only:
        base = base[base['enumeration_complete']].copy()
    return base


def outcome_table(mistake_table, group='task', complete_only=False):
    """Fractions among successfully searched mistakes; one vote per mistake."""
    if mistake_table.empty:
        return pd.DataFrame()
    if isinstance(group, str):
        group = [group]
    if any(col not in mistake_table.columns for col in group):
        raise ValueError(f'Unknown grouping columns: {group}')
    rows = mistake_table[mistake_table['search_ok']].copy()
    if complete_only:
        rows = rows[rows['enumeration_complete']]
    if rows.empty:
        return pd.DataFrame()
    grouped = (rows.groupby(group, dropna=False, observed=True)
               .agg(n_mistakes=('mistake_index', 'size'),
                    n_models=('model_id', 'nunique'),
                    n_positive=('any_positive', 'sum'),
                    n_safe=('any_safe_positive', 'sum'),
                    no_candidates=('n_candidates', lambda x: (x == 0).sum()),
                    incomplete=('enumeration_complete', lambda x: (~x).sum()),
                    median_candidates=('n_candidates', 'median'),
                    median_best_corrections=('best_corrections', 'median'),
                    median_best_new_errors=('best_new_errors', 'median'),
                    median_best_gain=('best_net_gain', 'median'))
               .reset_index())
    grouped['fraction_positive'] = grouped['n_positive'] / grouped['n_mistakes']
    grouped['fraction_safe'] = grouped['n_safe'] / grouped['n_mistakes']
    return grouped


def overall_table(mistake_table):
    """One-row overview, plus the number of excluded search errors."""
    if mistake_table.empty:
        return pd.DataFrame()
    valid = mistake_table[mistake_table['search_ok']]
    return pd.DataFrame([{
        'sampled_mistakes': len(mistake_table),
        'search_failures': int((~mistake_table['search_ok']).sum()),
        'searches_analyzed': len(valid),
        'no_candidates': int((valid['n_candidates'] == 0).sum()),
        'incomplete_searches': int((~valid['enumeration_complete']).sum()),
        'any_positive': int(valid['any_positive'].sum()),
        'fraction_positive': valid['any_positive'].mean() if len(valid) else np.nan,
        'any_safe_positive': int(valid['any_safe_positive'].sum()),
        'fraction_safe': valid['any_safe_positive'].mean() if len(valid) else np.nan,
    }])


def _group_labels(table, columns):
    return [' | '.join(str(value) for value in values)
            for values in table[columns].itertuples(index=False, name=None)]


def plot_outcome_rates(mistake_table, group='task', complete_only=False):
    """Fraction of feedback mistakes with >=1 positive or safe-positive choice."""
    columns = [group] if isinstance(group, str) else list(group)
    table = outcome_table(mistake_table, columns, complete_only)
    if table.empty:
        return _empty_plot('No matching feedback mistakes')
    labels = _group_labels(table, columns)
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(max(9, len(labels) * 1.35), 5))
    ax.bar(x - .18, 100 * table['fraction_positive'], width=.36, label='Any positive gain')
    ax.bar(x + .18, 100 * table['fraction_safe'], width=.36, label='Positive gain, zero new errors')
    for i, count in enumerate(table['n_mistakes']):
        ax.text(i, 103, f'n={int(count)}', ha='center', fontsize=9)
    ax.set_xticks(x, labels, rotation=30, ha='right')
    ax.set_ylim(0, 112)
    ax.set_ylabel('Percentage of feedback mistakes')
    ax.set_title('Availability of beneficial revisions (among discovered candidates)')
    ax.legend()
    fig.tight_layout()
    return fig


def plot_best_scatter(mistake_table, color='task'):
    """One point per mistake: corrections and new errors of its best revision."""
    rows = mistake_table[mistake_table['search_ok']].dropna(subset=['best_corrections', 'best_new_errors'])
    if rows.empty:
        return _empty_plot('No candidate revisions')
    fig, ax = plt.subplots(figsize=(7, 6))
    for name, part in rows.groupby(color, dropna=False):
        ax.scatter(part['best_corrections'], part['best_new_errors'],
                   alpha=.55, label=str(name), s=28)
    highest = max(1, rows[['best_corrections', 'best_new_errors']].to_numpy().max())
    ax.plot([0, highest], [0, highest], linestyle='--', color='gray', label='No net gain')
    ax.set_xlim(-.5, highest * 1.04)
    ax.set_ylim(-.5, highest * 1.04)
    ax.set_xlabel('Additional mistakes corrected')
    ax.set_ylabel('New errors introduced')
    ax.set_title('Best discovered revision for each feedback mistake')
    ax.legend(loc='best', fontsize=8)
    fig.tight_layout()
    return fig


def plot_best_typical(mistake_table, group='tree_config'):
    """Median + interquartile range for best-candidate corrections and errors.

    This avoids means dominated by extreme outliers. Missing candidates do not
    enter the medians; use plot_outcome_rates to account for those mistakes.
    """
    rows = mistake_table[mistake_table['search_ok']].dropna(subset=['best_corrections', 'best_new_errors'])
    if rows.empty:
        return _empty_plot('No candidate revisions')
    if group not in rows.columns:
        raise ValueError(f'Unknown group {group}')
    groups = list(rows.groupby(group, dropna=False, sort=True))
    fig, axes = plt.subplots(1, 2, figsize=(13, max(4, len(groups) * .48 + 1.5)), sharey=True)
    y = np.arange(len(groups))
    for ax, metric, title in [
        (axes[0], 'best_corrections', 'Corrections'),
        (axes[1], 'best_new_errors', 'New errors'),
    ]:
        for i, (name, part) in enumerate(groups):
            q1, median, q3 = part[metric].quantile([.25, .5, .75])
            ax.errorbar(median, i, xerr=[[median - q1], [q3 - median]],
                        fmt='o', capsize=3)
        ax.set_title(f'{title}: median and interquartile range')
        ax.set_xlabel('Number of predictions')
        ax.grid(axis='x', alpha=.2)
        ax.set_ylim(-.7, len(groups) - .3)
    axes[0].set_yticks(y, [f'{name} (n={len(part)})' for name, part in groups])
    axes[0].invert_yaxis()
    fig.suptitle('Best observed revision per feedback mistake (not mean gain)')
    fig.tight_layout()
    return fig


def plot_task_tree_heatmaps(mistake_table, grid=7, metric='fraction_positive'):
    """Tasks x exact tree configurations at one resolution; cell includes n."""
    if metric not in ('fraction_positive', 'fraction_safe'):
        raise ValueError('metric must be fraction_positive or fraction_safe')
    rows = mistake_table[mistake_table['grid'] == grid]
    summary = outcome_table(rows, ['task', 'tree_config'])
    if summary.empty:
        return _empty_plot(f'No data for {grid}x{grid}')
    values = summary.pivot(index='task', columns='tree_config', values=metric)
    counts = summary.pivot(index='task', columns='tree_config', values='n_mistakes')
    matrix = np.ma.masked_invalid(values.to_numpy(dtype=float))
    fig, ax = plt.subplots(figsize=(max(9, len(values.columns) * 1.75), max(4, len(values.index) * .8 + 2)))
    im = ax.imshow(matrix, vmin=0, vmax=1, aspect='auto', cmap='viridis')
    ax.set_xticks(np.arange(len(values.columns)), values.columns, rotation=35, ha='right')
    ax.set_yticks(np.arange(len(values.index)), values.index)
    for i in range(len(values.index)):
        for j in range(len(values.columns)):
            value = values.iat[i, j]
            if pd.notna(value):
                ax.text(j, i, f'{value:.0%}\n(n={int(counts.iat[i,j])})',
                        ha='center', va='center', color='white' if value < .55 else 'black', fontsize=9)
    fig.colorbar(im, ax=ax, label='Fraction of feedback mistakes')
    label = 'Any positive gain' if metric == 'fraction_positive' else 'Positive gain and zero new errors'
    ax.set_title(f'{grid}x{grid} | {label} | discovered candidates')
    fig.tight_layout()
    return fig


def plot_resolution_pairs(mistake_table, metric='fraction_positive', grids=(7, 14)):
    """Compare resolutions at matched task, tree settings, threshold, seed.

    This is NOT a paired comparison of individual feedback images: changing
    resolution can change which examples the classifier misclassifies.
    """
    if metric not in ('fraction_positive', 'fraction_safe'):
        raise ValueError('metric must be fraction_positive or fraction_safe')
    summary = outcome_table(mistake_table,
                            ['task', 'tree_config', 'threshold', 'seed', 'grid'])
    if summary.empty:
        return _empty_plot('No results')
    pairs = summary.pivot_table(index=['task', 'tree_config', 'threshold', 'seed'],
                                columns='grid', values=metric)
    a, b = grids
    if a not in pairs.columns or b not in pairs.columns:
        return _empty_plot(f'Need both {a}x{a} and {b}x{b} results')
    pairs = pairs.dropna(subset=[a, b]).reset_index()
    if pairs.empty:
        return _empty_plot('No matched task/tree/seed configurations')
    fig, ax = plt.subplots(figsize=(7, 6))
    for task, part in pairs.groupby('task'):
        ax.scatter(100 * part[a], 100 * part[b], alpha=.8, label=f'{task} (n={len(part)})')
    ax.plot([0, 100], [0, 100], linestyle='--', color='gray', label='Equal rates')
    ax.set_xlim(-3, 103)
    ax.set_ylim(-3, 103)
    ax.set_xlabel(f'{a}x{a}: percent of mistakes with a good revision')
    ax.set_ylabel(f'{b}x{b}: percent of mistakes with a good revision')
    ax.set_title('Matched task/tree settings across resolutions\n'
                 + ('Any positive gain' if metric == 'fraction_positive' else 'Positive gain and zero new errors'))
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def plot_candidates_vs_success(mistake_table):
    """Search-coverage diagnostic: discovered candidates vs available gains."""
    rows = mistake_table[mistake_table['search_ok']].copy()
    if rows.empty:
        return _empty_plot('No searched mistakes')
    rows['candidate_bin'] = pd.cut(rows['n_candidates'],
                                   bins=[-1, 0, 1, 4, 9, np.inf],
                                   labels=['0', '1', '2–4', '5–9', '10+'])
    summary = outcome_table(rows, 'candidate_bin')
    if summary.empty:
        return _empty_plot('No searched mistakes')
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(summary))
    ax.bar(x - .18, 100 * summary['fraction_positive'], width=.36, label='Any positive')
    ax.bar(x + .18, 100 * summary['fraction_safe'], width=.36, label='Safe positive')
    ax.set_xticks(x, [f'{label}\n(n={n})' for label, n in zip(summary['candidate_bin'], summary['n_mistakes'])])
    ax.set_ylim(0, 105)
    ax.set_xlabel('Distinct candidate revisions found per feedback mistake')
    ax.set_ylabel('Percentage of feedback mistakes')
    ax.set_title('Observed success depends on how many candidates were discovered')
    ax.legend()
    fig.tight_layout()
    return fig
