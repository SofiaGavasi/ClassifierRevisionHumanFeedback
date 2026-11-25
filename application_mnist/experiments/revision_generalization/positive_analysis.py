"""Postprocessing only: analyze beneficial revision outcomes from saved CSV data.

Uses one feedback mistake as the unit of analysis for model/task comparisons.
All candidate-level plots are labeled separately, since multiple candidates
from the same mistake are correlated.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def positive_cases(cases, max_errors=None):
    """One best positive-gain revision per feedback mistake."""
    rows = cases[cases['search_ok'] & (cases['best_net_gain'] > 0)].copy()
    if max_errors is not None:
        rows = rows[rows['best_new_errors'] <= max_errors].copy()
    rows['zero_new_errors'] = rows['best_new_errors'].eq(0)
    return rows


def positive_revisions(revisions, cases, split='test', max_errors=None):
    """Every discovered positive-gain candidate, not just the best per mistake."""
    rows = revisions[
        (revisions['evaluation_split'] == split) & (revisions['net_gain'] > 0)
    ].drop_duplicates(['model_id', 'mistake_index', 'candidate_index']).copy()
    if max_errors is not None:
        rows = rows[rows['new_errors'] <= max_errors].copy()
    info = cases[['model_id', 'mistake_index', 'tree_config', 'search_ok',
                  'enumeration_complete', 'n_candidates']].drop_duplicates()
    rows = rows.merge(info, on=['model_id', 'mistake_index'], how='inner', validate='many_to_one')
    rows = rows[rows['search_ok']].copy()
    rows['zero_new_errors'] = rows['new_errors'].eq(0)
    return rows


def positive_summary(cases, group='task'):
    """Group statistics; denominator counts searched mistakes, not candidates.

    Correction/error medians are conditional on a positive best revision.
    """
    valid = cases[cases['search_ok']]
    good = positive_cases(cases)
    if valid.empty:
        return pd.DataFrame()
    out = valid.groupby(group, dropna=False).agg(
        searched_mistakes=('mistake_index', 'size'),
        mistakes_with_positive=('any_positive', 'sum'),
        mistakes_with_safe_positive=('any_safe_positive', 'sum'),
    )
    if not good.empty:
        part = good.groupby(group, dropna=False).agg(
            median_corrections=('best_corrections', 'median'),
            median_new_errors=('best_new_errors', 'median'),
            median_net_gain=('best_net_gain', 'median'),
            zero_error_best=('zero_new_errors', 'sum'),
        )
        out = out.join(part, how='left')
    else:
        for col in ('median_corrections', 'median_new_errors', 'median_net_gain', 'zero_error_best'):
            out[col] = np.nan
    out['fraction_with_positive'] = out['mistakes_with_positive'] / out['searched_mistakes']
    out['fraction_with_safe_positive'] = out['mistakes_with_safe_positive'] / out['searched_mistakes']
    out['fraction_zero_error_among_positive_best'] = (
        out['zero_error_best'] / out['mistakes_with_positive'].replace(0, np.nan)
    )
    return out.reset_index()


def candidate_shares(revisions, cases, split='test'):
    """For each feedback mistake, fraction of discovered candidates with net gain > 0."""
    key = ['model_id', 'mistake_index']
    rows = revisions[revisions['evaluation_split'] == split].drop_duplicates(
        key + ['candidate_index']
    )
    if rows.empty:
        result = cases.copy()
        result['positive_count'] = 0
        result['positive_share'] = 0.0
        return result
    counts = rows.assign(is_positive=rows['net_gain'].gt(0)).groupby(key).agg(
        positive_count=('is_positive', 'sum'),
        candidate_count=('candidate_index', 'size'),
    ).reset_index()
    result = cases.merge(counts, on=key, how='left', validate='one_to_one')
    result['positive_count'] = result['positive_count'].fillna(0).astype(int)
    result['candidate_count'] = result['candidate_count'].fillna(0).astype(int)
    result['positive_share'] = (
        result['positive_count'] / result['candidate_count'].replace(0, np.nan)
    ).fillna(0)
    return result


def plot_positive_scatter(cases, color='task', max_errors=None):
    """Corrections versus new errors for beneficial *best* revisions."""
    rows = positive_cases(cases, max_errors)
    fig, ax = plt.subplots(figsize=(8, 6))
    if rows.empty:
        ax.text(.5, .5, 'No positive-gain revisions in this selection',
                transform=ax.transAxes, ha='center', va='center')
        return fig
    for name, part in rows.groupby(color, dropna=False):
        ax.scatter(part['best_corrections'], part['best_new_errors'],
                   alpha=.65, s=30, label=f'{name} (n={len(part)})')
    x_max = max(1, rows['best_corrections'].max()) * 1.05
    y_max = max(1, rows['best_new_errors'].max()) * 1.10
    if max_errors is not None:
        y_max = max_errors + 1
    ax.plot([0, max(x_max, y_max)], [0, max(x_max, y_max)], '--', color='gray',
            label='Zero net gain')
    ax.set_xlim(-.5, x_max)
    ax.set_ylim(-.5, y_max)
    ax.set_xlabel('Additional mistakes corrected')
    ax.set_ylabel('New errors introduced')
    ax.set_title('Best positive-gain revision per feedback mistake')
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def plot_positive_medians(cases, group='task'):
    """Typical corrections and new errors among best positive revisions only."""
    table = positive_summary(cases, group).dropna(subset=['median_corrections'])
    fig, ax = plt.subplots(figsize=(max(8, len(table) * 1.4), 5))
    if table.empty:
        ax.text(.5, .5, 'No positive-gain revisions', transform=ax.transAxes,
                ha='center', va='center')
        return fig
    positions = np.arange(len(table))
    ax.bar(positions - .2, table['median_corrections'], width=.4,
           label='Median corrections')
    ax.bar(positions + .2, table['median_new_errors'], width=.4,
           label='Median new errors')
    labels = [f'{label}\n(n={int(n)})' for label, n in zip(
        table[group], table['mistakes_with_positive'])]
    ax.set_xticks(positions, labels, rotation=30, ha='right')
    ax.set_ylabel('Predictions')
    ax.set_title('Best positive revisions: typical consequences')
    ax.legend()
    fig.tight_layout()
    return fig


def plot_error_bands(cases, group='task'):
    """Distribution of new errors within best positive-gain revisions."""
    rows = positive_cases(cases)
    fig, ax = plt.subplots(figsize=(max(8, rows[group].nunique() * 1.3), 5))
    if rows.empty:
        ax.text(.5, .5, 'No positive-gain revisions', transform=ax.transAxes,
                ha='center', va='center')
        return fig
    labels = ['0', '1–2', '3–5', '6–10', '11–25', '26+']
    rows['error_band'] = pd.cut(rows['best_new_errors'],
                                bins=[-.5, .5, 2.5, 5.5, 10.5, 25.5, np.inf], labels=labels)
    counts = pd.crosstab(rows[group], rows['error_band']).reindex(columns=labels, fill_value=0)
    proportions = counts.div(counts.sum(axis=1), axis=0).mul(100)
    bottom = np.zeros(len(counts))
    for label in labels:
        vals = proportions[label].to_numpy()
        ax.bar(np.arange(len(counts)), vals, bottom=bottom, label=label)
        bottom += vals
    ax.set_xticks(np.arange(len(counts)),
                  [f'{name}\n(n={int(n)})' for name, n in zip(counts.index, counts.sum(axis=1))],
                  rotation=30, ha='right')
    ax.set_ylim(0, 100)
    ax.set_ylabel('% of feedback mistakes with a positive best revision')
    ax.set_title('How many new errors do beneficial revisions introduce?')
    ax.legend(title='New errors', ncol=3, fontsize=8)
    fig.tight_layout()
    return fig


def plot_candidate_shares(shares, group='task'):
    """Does a mistake have just one positive candidate, or many?"""
    rows = shares[shares['search_ok'] & (shares['candidate_count'] > 0)]
    fig, ax = plt.subplots(figsize=(max(8, rows[group].nunique() * 1.4), 5))
    if rows.empty:
        ax.text(.5, .5, 'No candidate revisions', transform=ax.transAxes,
                ha='center', va='center')
        return fig
    groups = list(rows.groupby(group, dropna=False))
    ax.boxplot([100 * part['positive_share'] for _, part in groups], showfliers=True)
    ax.set_xticks(np.arange(1, len(groups) + 1),
                  [f'{name}\n(n={len(part)})' for name, part in groups])
    ax.set_ylim(-3, 103)
    ax.set_ylabel('% of discovered candidates with positive gain')
    ax.set_title('Beneficial candidate share per feedback mistake')
    ax.tick_params(axis='x', labelrotation=25)
    fig.tight_layout()
    return fig


def positive_iqr_table(cases, group="task", mode="best",
                       revisions=None, split="test"):

    if mode == "best":
        rows = positive_cases(cases)
        metrics = {
            "corrections": "best_corrections",
            "new_errors": "best_new_errors",
            "net_gain": "best_net_gain",
        }
    elif mode == "all":
        rows = positive_revisions(revisions, cases, split=split)
        metrics = {
            "corrections": "corrections",
            "new_errors": "new_errors",
            "net_gain": "net_gain",
        }
    else:
        raise ValueError("mode must be 'best' or 'all'")

    results = []

    for name, part in rows.groupby(group, dropna=False):
        result = {group: name, "n": len(part)}

        for label, column in metrics.items():
            values = part[column].dropna()

            result[f"{label}_min"] = values.min()
            result[f"{label}_q1"] = values.quantile(0.25)
            result[f"{label}_median"] = values.median()
            result[f"{label}_q3"] = values.quantile(0.75)
            result[f"{label}_max"] = values.max()
            result[f"{label}_iqr"] = (
                result[f"{label}_q3"] - result[f"{label}_q1"]
            )

        results.append(result)

    return pd.DataFrame(results)


def plot_positive_iqr(cases, group="task", mode="best",
                      revisions=None, split="test"):

    if mode == "best":
        rows = positive_cases(cases)
        metrics = {
            "Corrections": "best_corrections",
            "New errors": "best_new_errors",
            "Net gain": "best_net_gain",
        }
    elif mode == "all":
        rows = positive_revisions(revisions, cases, split=split)
        metrics = {
            "Corrections": "corrections",
            "New errors": "new_errors",
            "Net gain": "net_gain",
        }
    else:
        raise ValueError("mode must be 'best' or 'all'")

    if rows.empty:
        print("No positive revisions found.")
        return None

    groups = list(rows.groupby(group, dropna=False))

    labels = [
        f"{name}\n(n={len(part)})"
        for name, part in groups
    ]

    fig, axes = plt.subplots(
        1, 3,
        figsize=(max(15, len(groups) * 2.5), 5),
    )

    for ax, (title, column) in zip(axes, metrics.items()):

        values = [
            part[column].dropna().to_numpy()
            for _, part in groups
        ]

        ax.boxplot(
            values,
            whis=(0, 100),  # Whiskers show true min and max
            showfliers=False,
            widths=0.55,
        )

        ax.set_xticks(
            range(1, len(labels) + 1),
            labels,
            rotation=30,
            ha="right",
        )

        ax.set_title(title)
        ax.set_ylabel("Number of predictions")
        ax.grid(axis="y", alpha=0.25)

    description = (
        "Best positive revision per mistake"
        if mode == "best"
        else "All positive-gain candidate revisions"
    )

    fig.suptitle(
        f"{description} - grouped by {group}",
        fontsize=13,
    )

    fig.tight_layout()
    return fig