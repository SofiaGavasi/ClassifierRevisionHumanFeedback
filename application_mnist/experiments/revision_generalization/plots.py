"""Simple plots and summaries for unary-revision generalization experiments."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def select_rows(revisions, split='test', task=None, model_id=None, complete_only=False):
    rows = revisions[revisions['evaluation_split'] == split].copy()
    if task is not None:
        rows = rows[rows['task'] == task]
    if model_id is not None:
        rows = rows[rows['model_id'] == model_id]
    if complete_only:
        rows = rows[rows['enumeration_complete'] == True]
    return rows


def summarize(revisions, split='test', complete_only=False):
    """One row per task/grid/tree; candidate-weighted summary."""
    rows = select_rows(revisions, split, complete_only=complete_only)
    if rows.empty:
        return pd.DataFrame()
    rows = rows.assign(mistake_key=rows['model_id'].astype(str) + ':' + rows['mistake_index'].astype(str))
    return (rows.groupby(['task', 'grid', 'threshold', 'tree'], dropna=False)
            .agg(revisions=('net_gain', 'size'),
                 mistakes=('mistake_key', 'nunique'),
                 beneficial_fraction=('net_gain', lambda x: (x > 0).mean()),
                 mean_net_gain=('net_gain', 'mean'),
                 median_net_gain=('net_gain', 'median'),
                 mean_corrections=('corrections', 'mean'),
                 mean_new_errors=('new_errors', 'mean'),
                 incomplete_fraction=('enumeration_complete', lambda x: (x == False).mean()))
            .reset_index())


def per_mistake(revisions, split='test', complete_only=False):
    """Report candidate-selection opportunities at the feedback-mistake level."""
    rows = select_rows(revisions, split, complete_only=complete_only)
    if rows.empty:
        return pd.DataFrame()
    result = []
    for (model_id, mistake_index), group in rows.groupby(['model_id', 'mistake_index']):
        first = group.sort_values('candidate_index').iloc[0]
        smallest = group.sort_values(['revision_reach', 'candidate_index']).iloc[0]
        result.append({
            'model_id': model_id, 'task': first['task'], 'grid': first['grid'],
            'tree': first['tree'], 'mistake_index': int(mistake_index),
            'n_candidates': len(group),
            'first_gain': float(first['net_gain']),
            'random_expected_gain': float(group['net_gain'].mean()),
            'minimum_reach_gain': float(smallest['net_gain']),
            'oracle_best_gain': float(group['net_gain'].max()),
            'oracle_worst_gain': float(group['net_gain'].min()),
            'gain_spread': float(group['net_gain'].max() - group['net_gain'].min()),
            'enumeration_complete': bool(first['enumeration_complete']),
        })
    return pd.DataFrame(result)


def plot_corrections_vs_errors(revisions, split='test', task=None, complete_only=False):
    rows = select_rows(revisions, split, task=task, complete_only=complete_only)
    fig, ax = plt.subplots(figsize=(7, 6))
    for direction, subset in rows.groupby('desired_label'):
        ax.scatter(subset['corrections'], subset['new_errors'], alpha=0.55,
                   label=f'Correction toward class {int(direction)}')
    if not rows.empty:
        limit = max(1, rows[['corrections', 'new_errors']].to_numpy().max())
        ax.plot([0, limit], [0, limit], '--', color='gray', label='Net gain = 0')
        ax.set_xlim(-0.5, limit * 1.04)
        ax.set_ylim(-0.5, limit * 1.04)
    ax.set_xlabel('Previously wrong predictions corrected')
    ax.set_ylabel('New errors introduced')
    ax.set_title(f'Revision consequences ({split})')
    if not rows.empty:
        ax.legend()
    fig.tight_layout()
    return fig


def plot_gain_by_group(revisions, split='test', group='tree', complete_only=False):
    rows = select_rows(revisions, split, complete_only=complete_only)
    if group not in ('task', 'tree', 'grid', 'desired_label', 'nearest_distance'):
        raise ValueError('Unsupported grouping variable')
    fig, ax = plt.subplots(figsize=(8, 5))
    labels = []
    datasets = []
    for name, part in rows.groupby(group):
        labels.append(str(name))
        datasets.append(part['net_gain'].to_numpy())
    if datasets:
        ax.boxplot(datasets, showfliers=False)
        ax.set_xticks(np.arange(1, len(labels) + 1), labels)
    ax.axhline(0, linestyle='--', color='gray')
    ax.set_ylabel('Net gain = corrections − new errors')
    ax.set_xlabel(group.replace('_', ' '))
    ax.set_title(f'Distribution of revision gains ({split})')
    fig.tight_layout()
    return fig


def plot_tied_revisions(revisions, model_id, mistake_index, split='test'):
    rows = select_rows(revisions, split, model_id=model_id)
    rows = rows[rows['mistake_index'] == mistake_index].sort_values('candidate_index')
    if rows.empty:
        raise ValueError('No revisions found for that model/mistake/split')
    fig, ax = plt.subplots(figsize=(9, max(3, 0.32 * len(rows) + 1)))
    y = np.arange(len(rows))
    values = rows['net_gain'].to_numpy()
    colors = np.where(values > 0, '#2A8B6E', np.where(values < 0, '#C85B50', '#888888'))
    ax.barh(y, values, color=colors)
    ax.set_yticks(y, [f'Candidate {int(x)}' for x in rows['candidate_index']])
    ax.invert_yaxis()
    ax.axvline(0, color='black', linewidth=0.8)
    ax.set_xlabel('Net gain = corrections − new errors')
    ax.set_title(f'Tied minimum-distance revisions | mistake {mistake_index} | {split}')
    fig.tight_layout()
    return fig


def plot_success_heatmap(revisions, split='test', complete_only=False):
    def format_percent(value):
        if value == 0:
            return "0%"
        if abs(value * 100) < 0.01:
            return f"{value * 100:.2e}%"
        return f"{value:.2%}"
    rows = select_rows(revisions, split, complete_only=complete_only)
    fig, ax = plt.subplots(figsize=(max(6, len(rows['tree'].unique()) * 1.4), 5))
    if rows.empty:
        ax.text(0.5, 0.5, 'No results', ha='center', va='center')
        return fig
    rows = rows.assign(task_grid=(rows['task'] + ' / ' + rows['grid'].astype(str) + 'x'
                                  + rows['grid'].astype(str) + ' / t=' + rows['threshold'].astype(str)))
    pivot = rows.pivot_table(index='task_grid', columns='tree', values='net_gain',
                             aggfunc=lambda x: (x > 0).mean())
    matrix = np.ma.masked_invalid(pivot.to_numpy(dtype=float))
    plot = ax.imshow(matrix, cmap='viridis', vmin=0, vmax=1, aspect='auto')
    ax.set_xticks(np.arange(len(pivot.columns)), pivot.columns, rotation=35, ha='right')
    ax.set_yticks(np.arange(len(pivot.index)), pivot.index)
    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            if np.isfinite(pivot.iloc[i, j]):
                ax.text(j, i, format_percent(pivot.iloc[i, j]), ha='center', va='center',
                        color='white' if pivot.iloc[i, j] < 0.6 else 'black')
    fig.colorbar(plot, ax=ax, label='Fraction of revisions with positive net gain')
    ax.set_title(f'Beneficial revisions by configuration ({split})')
    fig.tight_layout()
    return fig


def plot_selection_comparison(revisions, split='test', complete_only=False):
    """Compare selection rules over mistakes, not over individual candidates."""
    table = per_mistake(revisions, split, complete_only)
    fig, ax = plt.subplots(figsize=(8, 5))
    if table.empty:
        ax.text(0.5, 0.5, 'No results', ha='center', va='center')
        return fig
    columns = ['first_gain', 'random_expected_gain', 'minimum_reach_gain', 'oracle_best_gain']
    names = ['First', 'Random (expected)', 'Min. reach', 'Oracle best']
    means = [table[c].mean() for c in columns]
    ax.bar(names, means)
    ax.axhline(0, color='gray', linestyle='--')
    ax.set_ylabel('Mean net gain per feedback mistake')
    ax.set_title(f'Candidate-selection opportunity ({split})')
    ax.tick_params(axis='x', rotation=20)
    fig.tight_layout()
    return fig


def plot_reach_vs_precision(revisions, split='test', complete_only=False):
    rows = select_rows(revisions, split, complete_only=complete_only)
    rows = rows.dropna(subset=['revision_precision', 'revision_reach'])
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(rows['revision_reach'], rows['revision_precision'], alpha=0.45)
    ax.axhline(0.5, color='gray', linestyle='--', label='No-net-gain boundary')
    ax.set_xlabel('Revision reach (fraction of predictions changed)')
    ax.set_ylabel('Revision precision (fraction of changes that fix an error)')
    ax.set_ylim(-0.02, 1.02)
    ax.set_title(f'Reach versus precision ({split})')
    ax.legend()
    fig.tight_layout()
    return fig
