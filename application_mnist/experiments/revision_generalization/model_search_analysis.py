

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def model_table(models):
    """Add an unambiguous tree label (including depth and minimum leaf size)."""
    rows = models.copy()
    depth = pd.to_numeric(rows['requested_depth'], errors='coerce')
    leaf = pd.to_numeric(rows['min_leaf'], errors='coerce')
    rows['tree_config'] = [
        f"{name} (depth={'unrestricted' if pd.isna(d) else str(int(d))}, leaf={int(l) if pd.notna(l) else '?'})"
        for name, d, l in zip(rows['tree'], depth, leaf)
    ]
    rows['task_grid'] = rows['task'].astype(str) + ' | ' + rows['grid'].astype(str) + 'x' + rows['grid'].astype(str)
    return rows


def model_summary(models, group='tree_config'):
    """Model statistics. Medians across settings/seeds should not be treated as paired comparisons."""
    rows = model_table(models)
    rows = rows[rows['status'] == 'ok']
    if rows.empty:
        return pd.DataFrame()
    return (rows.groupby(group, dropna=False)
            .agg(n_models=('model_id', 'size'),
                 val_acc_median=('val_accuracy', 'median'),
                 val_acc_min=('val_accuracy', 'min'),
                 val_acc_max=('val_accuracy', 'max'),
                 used_vars_median=('used_variables', 'median'),
                 leaves_median=('leaves', 'median'),
                 sdd_median=('sdd_elements', 'median'),
                 sdd_min=('sdd_elements', 'min'),
                 sdd_max=('sdd_elements', 'max'),
                 model_seconds_median=('seconds', 'median'))
            .reset_index())


def plot_tree_comparison(models, task):
    """For one task, compare tree configurations at each grid resolution."""
    rows = model_table(models)
    rows = rows[(rows['status'] == 'ok') & (rows['task'] == task)].copy()
    if rows.empty:
        raise ValueError(f'No successful models for task {task!r}')

    configs = list(dict.fromkeys(rows['tree_config']))
    panels = [('val_accuracy', 'Validation accuracy'),
              ('used_variables', 'Variables used'),
              ('leaves', 'Decision-tree leaves'),
              ('sdd_elements', 'SDD elements')]
    fig, axes = plt.subplots(2, 2, figsize=(max(12, len(configs) * 2.3), 9))
    for ax, (col, title) in zip(axes.flat, panels):
        for grid, part in rows.groupby('grid', sort=True):
            # Multiple seeds are summarized by their median within a configuration.
            values = part.groupby('tree_config')[col].median().reindex(configs)
            ax.plot(range(len(configs)), values, 'o-', label=f'{grid}x{grid}')
        ax.set_xticks(range(len(configs)), configs, rotation=35, ha='right')
        ax.set_title(title)
        ax.grid(axis='y', alpha=.25)
        if col == 'val_accuracy':
            ax.set_ylabel('Accuracy (fraction)')
        if col == 'sdd_elements' and rows[col].dropna().gt(0).all():
            ax.set_yscale('log')
        ax.legend()
    fig.suptitle(f'Decision-tree comparison - {task}')
    fig.tight_layout()
    return fig


def plot_model_tradeoffs(models):
    """All tasks: quality versus model complexity, colored by task and resolution."""
    rows = model_table(models)
    rows = rows[rows['status'] == 'ok']
    if rows.empty:
        raise ValueError('No successful models')
    panels = [('used_variables', 'Variables used'),
              ('leaves', 'Tree leaves'),
              ('sdd_elements', 'SDD elements')]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, (x, label) in zip(axes, panels):
        for (task, grid), part in rows.groupby(['task', 'grid'], sort=True):
            ax.scatter(part[x], part['val_accuracy'], alpha=.75,
                       label=f'{task} ({grid}x{grid})')
        ax.set_xlabel(label)
        ax.set_ylabel('Validation accuracy')
        ax.grid(alpha=.2)
        if x == 'sdd_elements' and rows[x].dropna().gt(0).all():
            ax.set_xscale('log')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=min(4, len(labels)), fontsize=8)
    fig.suptitle('Accuracy versus tree / symbolic complexity')
    fig.tight_layout(rect=[0, .10, 1, .95])
    return fig


def plot_model_heatmap(models, metric='val_accuracy'):
    """Compare the same tree configuration across tasks and grid resolutions."""
    allowed = {'val_accuracy', 'val_balanced_accuracy', 'test_accuracy',
               'used_variables', 'leaves', 'sdd_elements', 'seconds'}
    if metric not in allowed:
        raise ValueError(f'Choose a metric from {sorted(allowed)}')
    rows = model_table(models)
    rows = rows[rows['status'] == 'ok']
    if rows.empty:
        raise ValueError('No successful models')
    table = rows.pivot_table(index='task', columns=['grid', 'tree_config'],
                             values=metric, aggfunc='median', observed=True)
    values = table.to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(max(10, values.shape[1] * 1.4), max(3, values.shape[0] * .8 + 2)))
    plot_values = np.log10(np.maximum(values, 1)) if metric == 'sdd_elements' else values
    im = ax.imshow(np.ma.masked_invalid(plot_values), aspect='auto', cmap='viridis')
    ax.set_xticks(range(table.shape[1]),
                  [f'{g}x{g}\n{t}' for g, t in table.columns], rotation=50, ha='right')
    ax.set_yticks(range(table.shape[0]), table.index)
    ax.set_title(f'Model comparison: {metric} (median across repeated runs)')
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            if np.isfinite(values[i, j]):
                fmt = f'{values[i, j]:.3f}' if 'accuracy' in metric else f'{values[i, j]:.0f}'
                ax.text(j, i, fmt, ha='center', va='center', fontsize=8,
                        color='white' if plot_values[i, j] < np.nanmedian(plot_values) else 'black')
    cbar = fig.colorbar(im, ax=ax, shrink=.8)
    cbar.set_label('log10(elements)' if metric == 'sdd_elements' else metric)
    fig.tight_layout()
    return fig


def search_table(models, mistakes):
    """One row per attempted reason search, with the parent model's complexity."""
    rows = mistakes.copy()
    info = model_table(models)[['model_id', 'tree_config', 'requested_depth', 'min_leaf',
                                'actual_depth', 'leaves', 'used_variables', 'sdd_elements',
                                'val_accuracy']]
    # The runner stores task/grid/tree on both tables; merge only extra fields.
    rows = rows.merge(info, on='model_id', how='left', validate='many_to_one')
    rows = rows.rename(columns={'seconds': 'search_seconds'})
    rows['complete'] = rows['enumeration_complete'].fillna(False).astype(str).str.lower().eq('true')
    rows['search_ok'] = rows['status'].isin(['ok', 'no_candidates'])
    return rows


def search_time_summary(models, mistakes, group='tree_config'):
    """Search-time min, Q1, median, Q3, max, counts and completeness by group."""
    rows = search_table(models, mistakes)
    if rows.empty:
        return pd.DataFrame()
    summary = (rows.groupby(group, dropna=False)
               .agg(n_searches=('mistake_index', 'size'),
                    failures=('search_ok', lambda x: int((~x).sum())),
                    incomplete=('complete', lambda x: int((~x).sum())),
                    min_s=('search_seconds', 'min'),
                    q1_s=('search_seconds', lambda x: x.quantile(.25)),
                    median_s=('search_seconds', 'median'),
                    q3_s=('search_seconds', lambda x: x.quantile(.75)),
                    max_s=('search_seconds', 'max'),
                    median_distance=('nearest_distance', 'median'),
                    median_reasons=('reason_count', 'median'),
                    median_revisions=('distinct_revisions', 'median'))
               .reset_index())
    summary['iqr_s'] = summary['q3_s'] - summary['q1_s']
    return summary


def plot_search_times(models, mistakes, group='tree_config'):
    """Search-time distributions; whiskers are actual min and max, not 1.5 IQR."""
    rows = search_table(models, mistakes)
    rows = rows[rows['search_seconds'].notna()]
    groups = list(rows.groupby(group, dropna=False))
    if not groups:
        raise ValueError('No search times to plot')
    fig, ax = plt.subplots(figsize=(max(9, len(groups) * 1.5), 5.5))
    ax.boxplot([part['search_seconds'].to_numpy() for _, part in groups],
               whis=(0, 100), showfliers=False)
    ax.set_xticks(range(1, len(groups) + 1),
                  [f'{name}\n(n={len(part)})' for name, part in groups], rotation=30, ha='right')
    if rows['search_seconds'].gt(0).all():
        ax.set_yscale('log')
    ax.set_ylabel('Reason-search time (seconds; log scale if positive)')
    ax.set_title(f'Search runtime by {group}: min / IQR / median / max')
    ax.grid(axis='y', alpha=.25)
    fig.tight_layout()
    return fig


def plot_search_diagnostics(models, mistakes):
    """Which properties are associated with slow reason searches?"""
    rows = search_table(models, mistakes)
    if rows.empty:
        raise ValueError('No mistakes recorded')
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    columns = [('nearest_distance', 'Minimum disagreement'),
               ('reason_count', 'Discovered source reasons'),
               ('sdd_elements', 'SDD elements'),
               ('models_seen', 'Nearest satisfying models visited')]
    for ax, (column, title) in zip(axes.flat, columns):
        for complete, part in rows.groupby('complete'):
            part = part.dropna(subset=[column, 'search_seconds'])
            ax.scatter(part[column], part['search_seconds'], alpha=.65,
                       marker='o' if complete else 'x',
                       label='Complete' if complete else 'Incomplete / failed')
        ax.set_xlabel(title)
        ax.set_ylabel('Search time (s)')
        if rows['search_seconds'].dropna().gt(0).all():
            ax.set_yscale('log')
        if column == 'sdd_elements' and rows[column].dropna().gt(0).all():
            ax.set_xscale('log')
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    fig.suptitle('Reason-search runtime and search difficulty')
    fig.tight_layout()
    return fig


def inspect_model(models, mistakes, revisions, model_id, split='test'):
    """Return model details, its feedback mistakes, and candidates on one evaluation split."""
    chosen = model_table(models)
    chosen = chosen[chosen['model_id'] == model_id]
    if chosen.empty:
        raise ValueError(f'Model not found: {model_id}')

    rows = search_table(models, mistakes)
    rows = rows[rows['model_id'] == model_id].copy()
    candidates = revisions[(revisions['model_id'] == model_id) &
                           (revisions['evaluation_split'] == split)].copy()
    candidates = candidates.drop_duplicates(['mistake_index', 'candidate_index'])
    if not candidates.empty:
        counts = (candidates.assign(positive=candidates['net_gain'] > 0,
                                    safe=(candidates['corrections'] > 0) & (candidates['new_errors'] == 0))
                  .groupby('mistake_index')
                  .agg(n_candidates=('candidate_index', 'size'),
                       n_positive=('positive', 'sum'),
                       n_safe=('safe', 'sum'),
                       best_gain=('net_gain', 'max'),
                       worst_gain=('net_gain', 'min'))
                  .reset_index())
        best = (candidates.sort_values(['mistake_index', 'net_gain', 'new_errors', 'candidate_index'],
                                       ascending=[True, False, True, True])
                .drop_duplicates('mistake_index'))
        best = best[['mistake_index', 'candidate_index', 'corrections', 'new_errors']].rename(
            columns={'candidate_index': 'best_candidate',
                     'corrections': 'best_corrections', 'new_errors': 'best_new_errors'})
        rows = rows.merge(counts, on='mistake_index', how='left', validate='one_to_one')
        rows = rows.merge(best, on='mistake_index', how='left', validate='one_to_one')
    for col in ['n_candidates', 'n_positive', 'n_safe', 'best_gain', 'worst_gain',
                'best_candidate', 'best_corrections', 'best_new_errors']:
        if col not in rows:
            rows[col] = np.nan
    rows = rows.sort_values('search_seconds', ascending=False)
    return chosen, rows, candidates


def plot_model_diagnostics(model_info, model_mistakes, model_candidates, split='test'):
    """Four diagnostic plots for a single selected model."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle(f"{model_info.iloc[0]['model_id']} - reason search and revisions ({split})")
    # Search time by feedback mistake, ordered from slowest to fastest.
    ax = axes[0, 0]
    rows = model_mistakes.dropna(subset=['search_seconds']).sort_values('search_seconds', ascending=False)
    ax.bar(range(len(rows)), rows['search_seconds'])
    ax.set_xticks(range(len(rows)), rows['mistake_index'].astype(str), rotation=90)
    ax.set_xlabel('Feedback mistake index')
    ax.set_ylabel('Search time (s)')
    ax.set_title('Slowest mistakes first')

    ax = axes[0, 1]
    for complete, part in rows.groupby('complete'):
        ax.scatter(part['nearest_distance'], part['search_seconds'],
                   marker='o' if complete else 'x', alpha=.8,
                   label='Complete' if complete else 'Incomplete / failed')
    ax.set_xlabel('Minimum disagreement distance')
    ax.set_ylabel('Search time (s)')
    ax.set_title('Distance vs. time')
    if not rows.empty and rows['search_seconds'].gt(0).all():
        ax.set_yscale('log')
    ax.legend()

    ax = axes[1, 0]
    for name, part in [('Positive gain', model_candidates[model_candidates['net_gain'] > 0]),
                       ('Zero gain', model_candidates[model_candidates['net_gain'] == 0]),
                       ('Negative gain', model_candidates[model_candidates['net_gain'] < 0])]:
        if not part.empty:
            ax.scatter(part['corrections'], part['new_errors'], alpha=.5, label=f'{name} ({len(part)})')
    if not model_candidates.empty:
        lim = max(model_candidates[['corrections', 'new_errors']].max())
        ax.plot([0, lim], [0, lim], '--', color='gray', linewidth=1)
    ax.set_xlabel('Corrections')
    ax.set_ylabel('New errors')
    ax.set_title('All discovered candidate revisions')
    ax.legend()

    ax = axes[1, 1]
    if not model_candidates.empty:
        ordered = model_mistakes.sort_values('mistake_index').dropna(subset=['best_gain'])
        ax.vlines(ordered['mistake_index'], ordered['worst_gain'], ordered['best_gain'], alpha=.65)
        ax.scatter(ordered['mistake_index'], ordered['best_gain'], label='Best candidate')
        ax.scatter(ordered['mistake_index'], ordered['worst_gain'], marker='_', label='Worst candidate')
        ax.axhline(0, color='gray', linestyle='--')
        ax.set_xticks(ordered['mistake_index'])
        ax.tick_params(axis='x', labelrotation=90)
    ax.set_xlabel('Feedback mistake index')
    ax.set_ylabel('Net gain')
    ax.set_title('Spread among tied minimum-distance revisions')
    ax.legend()

    for ax in axes.flat:
        ax.grid(alpha=.18)
    fig.tight_layout()
    return fig


def resolution_comparison(models, lower=7, higher=14):
    """Matched resolution comparison: same task, tree settings, threshold, and seed."""
    rows = model_table(models)
    rows = rows[rows['status'].eq('ok') & rows['grid'].isin([lower, higher])]
    columns = ['val_accuracy', 'used_variables', 'sdd_elements']
    keys = ['task', 'tree_config', 'threshold', 'seed']
    wide = rows.pivot_table(index=keys, columns='grid', values=columns,
                            aggfunc='median', observed=True)
    required = [(metric, grid) for metric in columns for grid in (lower, higher)]
    if any(column not in wide.columns for column in required):
        return pd.DataFrame()
    wide = wide.dropna(subset=required)
    if wide.empty:
        return pd.DataFrame()
    result = wide[required].copy()
    result.columns = [f'{metric}_{grid}' for metric, grid in result.columns]
    result = result.reset_index()
    result['accuracy_difference'] = result[f'val_accuracy_{higher}'] - result[f'val_accuracy_{lower}']
    result['additional_variables'] = result[f'used_variables_{higher}'] - result[f'used_variables_{lower}']
    result['sdd_size_ratio'] = result[f'sdd_elements_{higher}'] / result[f'sdd_elements_{lower}'].replace(0, np.nan)
    return result


def plot_resolution_tradeoff(models, lower=7, higher=14):
    """Paired increase in validation accuracy against increase in SDD size."""
    rows = resolution_comparison(models, lower, higher)
    if rows.empty:
        raise ValueError('No matched models for both resolutions')
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for task, part in rows.groupby('task'):
        ax.scatter(100 * part['accuracy_difference'], part['sdd_size_ratio'],
                   alpha=.8, label=task)
    ax.axvline(0, color='gray', linestyle='--')
    ax.axhline(1, color='gray', linestyle=':')
    if rows['sdd_size_ratio'].dropna().gt(0).all():
        ax.set_yscale('log')
    ax.set_xlabel(f'Validation accuracy change ({higher}x{higher} minus {lower}x{lower}), percentage points')
    ax.set_ylabel(f'SDD size ratio ({higher}x{higher} / {lower}x{lower})')
    ax.set_title('Does higher image resolution justify its SDD cost?')
    ax.legend()
    ax.grid(alpha=.2)
    fig.tight_layout()
    return fig


def slowest_searches(models, mistakes, n=20):
    """Show the slowest searches across models, including failures and incomplete runs."""
    rows = search_table(models, mistakes)
    cols = ['model_id', 'task', 'grid', 'tree_config', 'mistake_index',
            'true_label', 'predicted_label', 'nearest_distance',
            'reason_count', 'distinct_revisions', 'models_seen',
            'sdd_elements', 'search_seconds', 'complete', 'status']
    return rows.sort_values('search_seconds', ascending=False)[cols].head(n)


def plot_accuracy_splits(models, task, grid, balanced=False):
    """Compare train / validation / test accuracy at a fixed task and resolution."""
    rows = model_table(models)
    rows = rows[(rows['status'] == 'ok') & (rows['task'] == task) & (rows['grid'] == grid)]
    if rows.empty:
        raise ValueError('No matching successful models')
    configs = list(dict.fromkeys(rows['tree_config']))
    fig, ax = plt.subplots(figsize=(max(9, 1.6 * len(configs)), 5))
    for split in ['train', 'val', 'test']:
        col = f"{split}_{'balanced_accuracy' if balanced else 'accuracy'}"
        means = rows.groupby('tree_config')[col].median().reindex(configs)
        ax.plot(range(len(configs)), means, 'o-', label=split)
    ax.set_xticks(range(len(configs)), configs, rotation=30, ha='right')
    ax.set_ylabel('Balanced accuracy' if balanced else 'Accuracy')
    ax.set_title(f'Model accuracy by tree settings - {task}, {grid}x{grid}')
    ax.grid(axis='y', alpha=.25)
    ax.legend()
    fig.tight_layout()
    return fig
