"""Analysis helpers: distinguish failures, abstentions, finite-pool and test results.

All metrics are session-level first; repeat seeds are averaged inside feedback cases
for paired comparisons. Model-cluster bootstrap is descriptive, not an IID test.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from .benchmark import DEFAULT_POLICY, read_results


def load_analysis(out):
    sessions=read_results(out); cases=read_results(out,'cases'); models=read_results(out,'models')
    if sessions.empty or 'status' not in sessions: raise ValueError('No completed benchmark sessions; inspect models/cases')
    valid=sessions[sessions.status.isin(['select','reject','abstain'])].copy()
    if valid.empty: raise ValueError('No successful sessions; inspect failures')
    valid['selected']=valid.status=='select'; valid['abstained']=valid.status=='abstain'; valid['rejected']=valid.status=='reject'
    valid['method']=valid['mode']+' / '+valid['acquisition']
    forced=valid.acquisition.isin(['random_candidate','smallest_reach','first_candidate'])
    valid.loc[forced,'method']=valid.loc[forced,'acquisition']
    valid['gain_pp']=100*valid.test_accuracy_change; valid['harm_pp']=100*valid.test_harm
    valid['pool_gain_pp']=100*valid.pool_accuracy_change; valid['oracle_gap_pp']=100*valid.test_oracle_gap
    valid['cap_gap_pp']=100*valid.test_cap_gap
    valid['test_oracle_available']=valid.test_feasible_candidates>0
    valid['pool_oracle_available']=valid.pool_feasible_candidates>0
    valid['test_no_discovered_benefit']=valid.test_full_feasible_candidates==0
    return valid,cases,models,sessions[sessions.status=='error']


def controlled_slice(frame, vary=(), **overrides):
    """Hold all policy settings fixed except named axes and seed; avoid mixing ablations."""
    defaults={**DEFAULT_POLICY,**overrides}
    result=frame.copy()
    for key,value in defaults.items():
        if key in ('seed',*vary): continue
        if value is None: result=result[result[key].isna()]
        else: result=result[result[key]==value]
    return result


def aggregate(frame, by):
    if frame.empty: return pd.DataFrame()
    by=list(by)
    metrics=['gain_pp','harm_pp','pool_gain_pp','query_count','selected','abstained','rejected','test_beneficial',
             'test_harmful','test_harm_violation','test_feasible','test_oracle_available','test_missed_opportunity',
             'pool_false_certificate','test_false_certificate','pool_false_rejection','test_false_rejection','oracle_gap_pp','cap_gap_pp','seconds']
    metrics=[m for m in metrics if m not in by]
    # Average replicate seeds for each feedback case, giving each case equal weight.
    averaged=frame.groupby(by+['case_id'],dropna=False)[metrics].mean().reset_index()
    summary=averaged.groupby(by,dropna=False)[metrics].mean().reset_index()
    count=averaged.groupby(by,dropna=False).size().rename('n_cases').reset_index()
    selected=frame[frame.selected].groupby(by,dropna=False).agg(conditional_beneficial=('test_beneficial','mean'),conditional_harmful=('test_harmful','mean'),conditional_feasible=('test_feasible','mean')).reset_index()
    certified=frame[frame.certified].groupby(by,dropna=False).agg(n_certified=('certified','size'),certificate_pool_failure=('pool_false_certificate','mean'),certificate_test_failure=('test_false_certificate','mean')).reset_index()
    return summary.merge(count,on=by).merge(selected,on=by,how='left').merge(certified,on=by,how='left')


def line_panel(frame, x, hue='method', metrics=('gain_pp','query_count','selected','test_harmful'), title=None):
    if frame.empty: print('No matching sessions'); return None
    summary=aggregate(frame,[x,hue]); fig,axes=plt.subplots(2,2,figsize=(13,8),constrained_layout=True)
    for ax,metric in zip(axes.flat,metrics):
        for name,group in summary.groupby(hue,dropna=False):
            group=group.sort_values(x); ax.plot(group[x].astype(str) if group[x].isna().any() else group[x],group[metric],marker='o',label=str(name))
        ax.set(xlabel=x,ylabel=metric.replace('_',' ')); ax.grid(alpha=.2)
        if metric in ('gain_pp','pool_gain_pp'): ax.axhline(0,color='black',lw=.8)
    axes.flat[0].legend(fontsize=8); fig.suptitle(title or f'Controlled comparison by {x}'); return fig


def category_panel(frame, category, hue='method', metric='gain_pp'):
    if frame.empty: print('No matching sessions'); return None
    summary=aggregate(frame,[category,hue]); pivot=summary.pivot(index=category,columns=hue,values=metric)
    ax=pivot.plot.bar(figsize=(max(10,len(pivot)*1.3),5),rot=25); ax.set_ylabel(metric.replace('_',' ')); ax.axhline(0,color='black',lw=.8); ax.legend(fontsize=8); ax.figure.tight_layout(); return ax.figure


def paired_difference(frame, method_a, method_b, metric='gain_pp', seed=7, draws=1000):
    """Call on a controlled slice. Pairs are identical model/feedback cases.
    Bootstrap models, retaining their within-model feedback cases together.
    """
    subset=frame[frame.method.isin([method_a,method_b])]
    if subset.empty:return {}
    pivot=subset.groupby(['model_id','case_id','method'])[metric].mean().unstack('method')
    if method_a not in pivot or method_b not in pivot:return {}
    pivot=pivot[[method_a,method_b]].dropna(); diff=pivot[method_a]-pivot[method_b]
    if diff.empty:return {}
    clusters=diff.groupby(level='model_id').agg(['sum','count']); rng=np.random.default_rng(seed)
    samples=[]
    if len(clusters)>1:
        for _ in range(draws):
            chosen=clusters.iloc[rng.integers(len(clusters),size=len(clusters))]; samples.append(chosen['sum'].sum()/chosen['count'].sum())
    return dict(method_a=method_a,method_b=method_b,metric=metric,paired_cases=len(diff),models=len(clusters),difference=diff.mean(),
                cluster_bootstrap_low=np.quantile(samples,.025) if samples else np.nan,cluster_bootstrap_high=np.quantile(samples,.975) if samples else np.nan)


def plot_trajectories(out,frame):
    traces=read_results(out,'traces')
    if traces.empty or frame.empty: print('No trajectories'); return None
    merged=traces.merge(frame[['session_id','method','case_id']],on='session_id')
    if merged.empty: return None
    fig,axes=plt.subplots(1,3,figsize=(15,4),constrained_layout=True)
    for method,g in merged.groupby('method'):
        agg=g.groupby('step').agg(width=('mean_gain_width','mean'),certified=('certified_count','mean'),active=('session_id','nunique'))
        for ax,col in zip(axes,['width','certified','active']):ax.plot(agg.index,agg[col],label=method)
    for ax,label in zip(axes,['Mean candidate gain width','Mean certified candidate count','Sessions observed at step']):ax.set(xlabel='Queries',ylabel=label);ax.grid(alpha=.2)
    axes[0].legend(fontsize=8); fig.suptitle('Observed trajectories (early stopping creates survivor bias)');return fig
