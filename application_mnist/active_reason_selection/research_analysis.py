"""Read-only research analysis for ARS benchmark v1. No model or policy execution.

Data are read from a single SQLite snapshot per run, including live WAL data.
The run-qualified keys avoid collisions between separate benchmark directories.
Comparative estimands use equal weight per feedback case after averaging seeds.
"""
from pathlib import Path
import json
import sqlite3
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

DEFAULT = dict(mode='simple', acquisition='ars', interval='hypergeom_budget',
               stopping='early', epsilon=.10, delta=.05, alpha=.65, smoothing=1.,
               min_queries=5, min_gain=0., budget=25, uncertainty='auto',
               eligibility='auto', candidate_cap=None, cap_strategy='random', cap_seed=12)
BASELINES = ['random_candidate','smallest_reach','first_candidate']
MODES = ['simple','confidence']
METHODS = ['ars','random_image','random_group','mass_uncertainty','certificate', *BASELINES]
COLORS = dict(zip(METHODS,['#176ca4','#9d8b63','#a969a0','#369b91','#df852f','#9a9a9a','#59616f','#b7b7b7']))
STATE_COLORS = {'finished':'#278b83','finished with failures':'#c69542','in progress':'#719ac0', 'not started':'#d6dbe0','model error':'#b95452','no mistakes':'#9aa5ae','unknown':'#bfbfbf'}
OUTCOMES = ['feasible','positive, infeasible','neutral edit','harmful edit','reject','abstain']
OUTCOME_COLORS = ['#288b80','#e5b35b','#a8b1ba','#ba5655','#617a98','#d9dce1']
METRICS = ['gain_pp','harm_pp','query_count','selected','test_feasible','test_harmful','test_harm_violation','certified','oracle_pp','full_oracle_pp','oracle_gap_pp','cap_gap_pp','pool_gain_pp','test_beneficial','test_missed_opportunity','pool_false_certificate','test_false_certificate','test_false_rejection','seconds','oracle_available','pool_oracle_available','caught_opportunity','unsafe_without_opportunity','useful_gain_pp','reference_feasible','unconstrained_oracle_pp', *['out_'+str(i) for i in range(len(OUTCOMES))]]
LABELS = {'gain_pp':'Net gain (pp)','harm_pp':'New errors (pp)','query_count':'Expert queries','selected':'Selected (%)','test_feasible':'Useful & feasible (%)','test_harmful':'Harmful edits (%)','test_harm_violation':'Harm violations (%)','oracle_pp':'Oracle gain (pp)','full_oracle_pp':'Full discovered oracle (pp)','oracle_gap_pp':'Signed oracle gap (pp)','cap_gap_pp':'Cap loss (pp)','pool_gain_pp':'Pool gain (pp)','certified':'Certified (%)','caught_opportunity':'Opportunity captured (%)','unsafe_without_opportunity':'Selected without feasible option (%)','useful_gain_pp':'Feasible gain (pp)','oracle_available':'Feasible option (%)'}
RATE = {'selected','test_feasible','test_harmful','test_harm_violation','certified','test_beneficial','oracle_available','pool_oracle_available','caught_opportunity','unsafe_without_opportunity','reference_feasible','test_missed_opportunity','pool_false_certificate','test_false_certificate','test_false_rejection', *['out_'+str(i) for i in range(len(OUTCOMES))]}

def category(condition, kind=None):
    c=str(condition).lower(); k=str(kind).lower()
    if c=='normal' or k=='normal': return 'Normal'
    if k=='shortcut' or any(s in c for s in ('shortcut','reversed','marker','random_cue','stable_cue','weak_cue','one_sided','decoupled')): return 'Shortcut'
    if k in ('translation','unseen_digits','domain_shift') or c.startswith(('shift','parity_','digit_missing','prior_','balanced_control','unseen')): return 'Domain shift / control'
    return 'Other / unknown'

def read_json(path):
    try: return json.loads(path.read_text(encoding='utf-8'))
    except (OSError,ValueError): return {}

def _rows(db, table):
    return [json.loads(r[0]) for r in db.execute(f'SELECT payload FROM {table}')]

def load_snapshot(outputs, runs=None):
    """All discovered runs if runs=None, otherwise exact relative run directories.
    Never create or modify databases. Model progress uses manifest and committed cases.
    """
    outputs=Path(outputs); paths=sorted(outputs.rglob('results.sqlite'))
    if runs is not None:
        wanted=set(runs); paths=[p for p in paths if p.parent.relative_to(outputs).as_posix() in wanted]
        missing=wanted-{p.parent.relative_to(outputs).as_posix() for p in paths}
        if missing: raise FileNotFoundError(f'No result database for: {sorted(missing)}')
    if not paths: raise FileNotFoundError(f'No results.sqlite below {outputs}')
    models=[]; cases=[]; sessions=[]; inventory=[]; warnings=[]
    for path in paths:
        run=path.parent.relative_to(outputs).as_posix(); suite=path.parent.parent.parent
        cfg=read_json(path.parent/'settings.json'); planned=cfg.get('models',{})
        if not isinstance(planned,dict): planned={}
        try:
            with sqlite3.connect(path.resolve().as_uri()+'?mode=ro', uri=True, timeout=30) as db:
                db.execute('BEGIN')
                tables={r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                if not {'models','cases','sessions'}<=tables:
                    warnings.append(f'{run}: database schema not yet initialized'); continue
                mm=_rows(db,'models'); cc=_rows(db,'cases'); ss=_rows(db,'sessions')
        except (sqlite3.Error,ValueError) as e:
            warnings.append(f'{run}: snapshot could not be read: {e}'); continue
        try:
            prepared=pd.read_csv(suite/'models.csv'); prepared=prepared[prepared.model_id.notna()]
            prepared=prepared.drop_duplicates('model_id').set_index('model_id').to_dict('index')
        except (OSError,ValueError,KeyError): prepared={}
        by_model={str(m['model_id']):m for m in mm}; all_ids=list(dict.fromkeys([*planned,*by_model,*[str(c['model_id']) for c in cc]]))
        if not planned: warnings.append(f'{run}: missing planned model manifest; unstarted models cannot be counted.')
        case_df=pd.DataFrame(cc); session_df=pd.DataFrame(ss)
        n_policy=len(cfg.get('policies',[])); bad_sessions={}
        for s in ss:
            if s.get('status')=='error': bad_sessions[str(s['model_id'])]=bad_sessions.get(str(s['model_id']),0)+1
        for mid in all_ids:
            m={**prepared.get(mid,{}),**by_model.get(mid,{})}; status=m.get('benchmark_status') if mid in by_model else None
            c=case_df[case_df.model_id.astype(str)==mid] if 'model_id' in case_df else pd.DataFrame()
            done=len(c); failed=int((c.get('case_status',pd.Series(dtype=str))!='ok').sum()); expected=m.get('sampled_mistakes') if mid in by_model else None
            expected=float(expected) if expected is not None and pd.notna(expected) else np.nan
            if status=='error': state='model error'
            elif status=='no_mistakes': state='no mistakes'
            elif status=='ok' and np.isfinite(expected) and done>=expected: state='finished with failures' if failed or bad_sessions.get(mid,0) else 'finished'
            elif status=='ok' or done: state='in progress'
            elif mid in planned: state='not started'
            else: state='unknown'
            m.update(run=run,model_id=mid,model_key=run+'::'+mid,progress=state,committed_cases=done,failed_cases=failed,expected_cases=expected,session_errors=bad_sessions.get(mid,0),asset_hash=planned.get(mid))
            models.append(m)
        for c in cc: cases.append({**c,'run':run,'case_key':run+'::'+str(c['case_id']),'model_key':run+'::'+str(c['model_id'])})
        for s in ss: sessions.append({**s,'run':run,'case_key':run+'::'+str(s['case_id']),'model_key':run+'::'+str(s['model_id'])})
        inventory.append(dict(run=run,planned_models=len(planned) if planned else np.nan,registered_models=len(mm),committed_cases=len(cc),sessions=len(ss),policy_configurations=n_policy,session_errors=sum(bad_sessions.values())))
    m=pd.DataFrame(models); c=pd.DataFrame(cases); s=pd.DataFrame(sessions); inv=pd.DataFrame(inventory)
    if m.empty:
        m=pd.DataFrame(columns=['run','model_key','model_id','progress','asset_hash','committed_cases','expected_cases','failed_cases','session_errors'])
    for col in ['task','condition','representation','grid','tree','data_seed','scenario_kind']:
        if col not in m: m[col]='unknown'
        if col in ('grid','data_seed'): m[col]=m[col].fillna('unknown')
        else: m[col]=m[col].fillna('unknown').astype(str)
    m['scenario']=[category(a,b) for a,b in zip(m.condition,m.scenario_kind)]
    m['cohort']=np.where((m.scenario=='Normal')&(m.representation=='pixels'),'Normal · pixels',np.where(m.scenario=='Normal','Normal · concepts/hybrid',m.scenario))
    for f in (c,s):
        if not f.empty:
            for col in ['task','condition','representation','grid','tree','data_seed','scenario','cohort']:
                v=f.model_key.map(m.set_index('model_key')[col]); f[col]=f[col].fillna(v) if col in f else v
    if not m.empty and m.asset_hash.notna().any():
        dup=m.dropna(subset=['asset_hash']).groupby('asset_hash').run.nunique(); n=int((dup>1).sum())
        if n: warnings.append(f'{n} identical model assets occur in multiple benchmark runs. Select one run or use nonoverlapping runs for pooled conclusions; repeated models are not independent.')
    return m,c,s,inv,warnings

def valid_sessions(s):
    if s.empty or 'status' not in s: return pd.DataFrame()
    d=s[s.status.isin(['select','reject','abstain'])].copy()
    if d.empty: return d
    # Do not silently fill missing policy values (except historical optional cap).
    for col in DEFAULT:
        if col not in d: raise ValueError(f'Unsupported session schema: missing {col}')
    for col,src in [('gain_pp','test_accuracy_change'),('harm_pp','test_harm'),('pool_gain_pp','pool_accuracy_change'),('oracle_pp','test_oracle_gain'),('full_oracle_pp','test_full_oracle_gain'),('oracle_gap_pp','test_oracle_gap'),('cap_gap_pp','test_cap_gap'),('unconstrained_oracle_pp','test_forced_oracle_gain')]: d[col]=100*pd.to_numeric(d[src],errors='coerce')
    d['selected']=d.status.eq('select'); d['oracle_available']=d.test_feasible_candidates.gt(0); d['pool_oracle_available']=d.pool_feasible_candidates.gt(0)
    d['caught_opportunity']=d.test_feasible.astype(float).where(d.oracle_available)
    d['unsafe_without_opportunity']=d.selected.astype(float).where(~d.oracle_available)
    d['useful_gain_pp']=d.gain_pp.where(d.test_feasible,0)
    # Fixed evaluation criterion for comparisons where the policy's own criterion changes.
    d['reference_feasible']=d.selected & d.gain_pp.gt(100*(DEFAULT['min_gain']+1e-12)) & d.harm_pp.le(100*(DEFAULT['epsilon']+1e-12))
    for k in ['certified','test_feasible','test_harmful','test_harm_violation','test_beneficial','test_missed_opportunity','pool_false_certificate','test_false_certificate','test_false_rejection']:
        d[k]=d[k].fillna(False).astype(bool)
    out=np.select([d.test_feasible,d.selected & d.gain_pp.gt(0),d.selected & d.gain_pp.eq(0),d.selected & d.gain_pp.lt(0),d.status.eq('reject')],[0,1,2,3,4],default=5)
    for i in range(len(OUTCOMES)): d['out_'+str(i)]=(out==i).astype(float)
    return d

def controlled(d,vary=(),**override):
    if d.empty: return d.copy()
    defaults={**DEFAULT,**override}; mask=np.ones(len(d),dtype=bool)
    for k,v in defaults.items():
        if k in vary: continue
        mask &= d[k].isna().to_numpy() if v is None else d[k].eq(v).fillna(False).to_numpy()
    return d.loc[mask].copy()

def choose_budget(d, requested=None, stopping='early'):
    main=controlled(d,('budget','mode','acquisition'),stopping=stopping)
    if main.empty: return None,[]
    main=main[main.acquisition.eq('ars') & main.budget.gt(0)]
    levels=sorted(int(v) for v in main.budget.unique())
    if not levels: return None,levels
    if requested is not None and requested not in levels: raise ValueError(f'Budget {requested} absent; use one of {levels} or None')
    return requested if requested is not None else min(levels,key=lambda x:(abs(x-25),x)),levels

def matched(d, treatment, levels=None):
    """Intersection of case × query-seed across all observed requested treatments.
    Missing policy cells cannot masquerade as zero. Each row is a policy outcome.
    """
    if d.empty: return d.copy()
    treatment=list(treatment); z=d.copy()
    z['_treatment']=list(map(tuple,z[treatment].astype(object).where(z[treatment].notna(),'uncapped').to_numpy()))
    if levels is not None: z=z[z._treatment.isin(levels)]
    n=len(set(z._treatment))
    if not n:return z
    keys=['case_key','seed']; counts=z.groupby(keys,dropna=False)['_treatment'].transform('nunique')
    return z[counts.eq(n)].drop(columns='_treatment')

def summarize(d, by):
    if d.empty: return pd.DataFrame()
    by=list(by); cols=[k for k in METRICS if k in d and k not in by]
    q=d.groupby(by+['case_key'],dropna=False)[cols].mean(numeric_only=True).reset_index()
    agg=q.groupby(by,dropna=False)[cols].mean().reset_index()
    agg=agg.merge(q.groupby(by,dropna=False).size().rename('n_cases').reset_index(),on=by)
    counts=d.groupby(by,dropna=False).agg(n_models=('model_key','nunique'),n_sessions=('case_key','size')).reset_index()
    return agg.merge(counts,on=by)

def main_grid(d, stopping='early'):
    a=controlled(d,('mode','acquisition','budget'),stopping=stopping)
    if a.empty:return a
    return a[a.budget.gt(0)&~a.acquisition.isin(BASELINES)]

def reference(d,budget,stopping='early',baselines=False):
    a=main_grid(d,stopping); a=a[a.budget.eq(budget)] if not a.empty else a
    if baselines and not a.empty:
        b=controlled(d,('acquisition',),budget=0,stopping='early'); b=b[b.acquisition.isin(BASELINES)] if not b.empty else b
        a=pd.concat([a,b],ignore_index=True)
    if not a.empty: a['method']=np.where(a.acquisition.isin(BASELINES),a.acquisition,a['mode']+' / '+a.acquisition)
    return a

def case_profile(d,c,epsilon=.10,min_gain=0.):
    """Full discovered-family oracle from any uncapped session with common thresholds.
    No dependence on query seed/strategy. Failed/unobserved cases stay separate.
    """
    if d.empty or c.empty: return pd.DataFrame()
    z=d[d.candidate_cap.isna() & d.epsilon.eq(epsilon)&d.min_gain.eq(min_gain)].copy()
    if z.empty:return pd.DataFrame()
    cols=['case_key','baseline_test_accuracy','full_oracle_pp','test_full_feasible_candidates','pool_full_feasible_candidates','unconstrained_oracle_pp']
    z=z[cols].drop_duplicates('case_key')
    p=c.merge(z,on='case_key',how='inner',validate='one_to_one')
    p['available']=p.test_full_feasible_candidates.gt(0)
    p['positive_exists']=p.unconstrained_oracle_pp.gt(0)
    p['oracle_state']=np.select([p.available,p.enumeration_complete.eq(True)],['Feasible discovered','Complete: no feasible'],default='Incomplete: none found')
    p['baseline_pp']=100*p.baseline_test_accuracy
    return p

def _style(ax,grid='y'):
    ax.spines[['top','right']].set_visible(False); ax.grid(axis=grid,alpha=.16); ax.set_axisbelow(True)

def _blank(ax,text='No matching results yet'):
    ax.text(.5,.5,text,ha='center',va='center',transform=ax.transAxes,color='#68727c',wrap=True); ax.set_axis_off()

def _scaled(metric,v): return v*100 if metric in RATE else v

def progress_plot(m):
    if m.empty:return None
    t=m.groupby(['cohort','progress']).size().unstack(fill_value=0).reindex(columns=list(STATE_COLORS),fill_value=0)
    fig,ax=plt.subplots(figsize=(12,max(3.2,len(t)*.65+1.4)),layout='constrained'); left=np.zeros(len(t))
    for k,col in STATE_COLORS.items():
        v=t[k].to_numpy(); ax.barh(t.index,v,left=left,color=col,label=k)
        for i,x in enumerate(v):
            if x: ax.text(left[i]+x/2,i,str(x),ha='center',va='center',fontsize=9,color='white' if k in ('finished','model error','in progress') else '#25292d')
        left+=v
    ax.invert_yaxis(); ax.set_xlabel('Planned / registered model runs'); ax.legend(ncol=3,loc='upper center',bbox_to_anchor=(.5,-.17),frameon=False,fontsize=9); _style(ax,'x'); return fig

def profile_table(p, by):
    if p.empty:return pd.DataFrame()
    t=p.groupby(list(by),dropna=False).agg(models=('model_key','nunique'),cases=('case_key','size'),baseline_pp=('baseline_pp','mean'),median_candidates=('n_candidates','median'),median_distance=('nearest_distance','median'),complete_pct=('enumeration_complete','mean'),positive_pct=('positive_exists','mean'),feasible_pct=('available','mean'),oracle_pp=('full_oracle_pp','mean'),median_search_s=('generation_seconds','median')).reset_index().assign(complete_pct=lambda x:100*x.complete_pct,positive_pct=lambda x:100*x.positive_pct,feasible_pct=lambda x:100*x.feasible_pct)
    base=p.drop_duplicates('model_key').groupby(list(by),dropna=False).baseline_pp.mean().rename('baseline_pp').reset_index()
    return t.drop(columns='baseline_pp').merge(base,on=list(by))

def normal_profile_plot(p,m):
    if p.empty:return None
    t=profile_table(p,['task','tree','grid']); t['label']=t.task.astype(str)+' · '+t.tree.astype(str)+' · '+t.grid.astype(str)+'×'+t.grid.astype(str)+' (n='+t.cases.astype(str)+')'
    t=t.sort_values(['task','grid','tree'],key=lambda x:x.astype(str)); metrics=[('baseline_pp','Baseline accuracy (%)'),('median_candidates','Median candidates'),('median_distance','Median disagreement'),('feasible_pct','Feasible opportunity (%)'),('oracle_pp','Oracle gain (pp)')]
    fig,axes=plt.subplots(1,len(metrics),figsize=(15,max(3.5,.37*len(t)+1.4)),sharey=True,layout='constrained')
    colors={task:plt.get_cmap('tab20')(i%20) for i,task in enumerate(t.task.unique())}; y=np.arange(len(t));
    for ax,(key,label) in zip(axes,metrics):
        v=t[key]; ax.barh(y,v,color=[colors[k] for k in t.task],alpha=.85); ax.set_title(label,fontsize=10); _style(ax,'x'); ax.bar_label(ax.containers[0],fmt='%.1f',fontsize=8,padding=2); ax.margins(x=.20)
    axes[0].set_yticks(y,t.label,fontsize=9); axes[0].invert_yaxis(); return fig

def opportunity_plot(p):
    if p.empty:return None
    fig,axes=plt.subplots(1,3,figsize=(15,4.5),layout='constrained');
    colors={'Feasible discovered':'#278b83','Complete: no feasible':'#a0a9b3','Incomplete: none found':'#d0a45b'}
    for state,g in p.groupby('oracle_state'):
        axes[0].scatter(g.baseline_pp,g.full_oracle_pp,s=25,alpha=.55,color=colors[state],label=state)
        axes[1].scatter(g.n_candidates,g.full_oracle_pp,s=25,alpha=.55,color=colors[state])
    axes[0].set(xlabel='Baseline test accuracy (%)',ylabel='Best feasible gain (pp)'); axes[1].set(xlabel='Discovered distinct candidates',ylabel='Best feasible gain (pp)',xscale='symlog')
    x=p.groupby(['desired','oracle_state']).size().unstack(fill_value=0).reindex(columns=list(colors),fill_value=0); left=np.zeros(len(x))
    for k,col in colors.items():
        v=x[k].to_numpy(); frac=100*v/x.sum(axis=1).to_numpy(); axes[2].barh([f'{i} (n={n})' for i,n in zip(x.index,x.sum(axis=1))],frac,left=left,color=col); left+=frac
    axes[2].set(xlabel='Feedback cases (%)',ylabel='Desired class',xlim=(0,100)); axes[0].legend(fontsize=8,frameon=False); [ _style(a) for a in axes]; return fig

def budget_plot(d,stopping='early'):
    a=main_grid(d,stopping)
    if a.empty:return None,pd.DataFrame()
    parts=[]
    for mode,g in a.groupby('mode'):
        h=matched(g,['acquisition','budget']); parts.append(h)
    a=pd.concat(parts,ignore_index=True); t=summarize(a,['mode','acquisition','budget'])
    if t.empty:return None,t
    metrics=['gain_pp','query_count','test_feasible','test_harmful','caught_opportunity']; fig,axes=plt.subplots(2,len(metrics),figsize=(17,6.6),layout='constrained',squeeze=False)
    for row,mode in enumerate(MODES):
        z=t[t['mode']==mode]
        for ax,metric in zip(axes[row],metrics):
            if z.empty: _blank(ax);continue
            for method,g in z.groupby('acquisition'):
                g=g.sort_values('budget'); ax.plot(g.budget,_scaled(metric,g[metric]),marker='o',ms=4,color=COLORS.get(method),label=method)
            if metric=='gain_pp':ax.axhline(0,color='#777',lw=.8)
            ax.set(title=LABELS[metric],xlabel='Budget' if row==1 else '',ylabel=mode.title() if metric==metrics[0] else ''); _style(ax); ax.set_xticks(sorted(z.budget.unique()))
    handles,labels=[],[]
    for ax in axes.flat:
        h,l=ax.get_legend_handles_labels()
        for x,y in zip(h,l):
            if y not in labels: handles.append(x);labels.append(y)
    if handles:
        if tuple(map(int,plt.matplotlib.__version__.split('.')[:2]))>=(3,7): fig.legend(handles,labels,ncol=len(labels),loc='outside upper center',frameon=False,fontsize=9)
        else: axes[0,0].legend(handles,labels,fontsize=7,frameon=False)
    return fig,t

def decision_plot(d,budget,stopping='early'):
    a=reference(d,budget,stopping,True)
    if a.empty:return None,pd.DataFrame()
    a=matched(a,['method']); t=summarize(a,['method'])
    if t.empty:return None,t
    order=[f'{m} / {a}' for m in MODES for a in METHODS if a not in BASELINES]+BASELINES
    t=t.set_index('method').reindex([k for k in order if k in set(t.method)]).reset_index()
    y=np.arange(len(t)); fig,axes=plt.subplots(1,3,figsize=(15,max(4,len(t)*.37+1.7)),sharey=True,layout='constrained',gridspec_kw={'width_ratios':[2.7,1.3,1]}); left=np.zeros(len(t))
    for i,(name,col) in enumerate(zip(OUTCOMES,OUTCOME_COLORS)):
        v=100*t['out_'+str(i)].to_numpy(); axes[0].barh(y,v,left=left,color=col,label=name);left+=v
    axes[0].set(xlabel='Decision outcomes (%)',xlim=(0,100)); axes[0].legend(ncol=3,fontsize=8,loc='upper center',bbox_to_anchor=(.5,-.16),frameon=False)
    axes[1].barh(y,t.gain_pp,color=np.where(t.gain_pp>=0,'#278b83','#b95452')); axes[1].scatter(t.oracle_pp,y,color='#262f38',marker='|',s=110,label='Feasible oracle'); axes[1].axvline(0,color='#777',lw=.8); axes[1].set_xlabel('Net gain (pp)');axes[1].legend(fontsize=8,frameon=False)
    axes[2].barh(y,t.query_count,color='#719ac0');axes[2].set_xlabel('Mean queries');axes[0].set_yticks(y,[f'{a}  (n={b})' for a,b in zip(t.method,t.n_cases)],fontsize=9);axes[0].invert_yaxis();[ _style(a,'x') for a in axes];return fig,t

def paired_table(d,budget,stopping='early',by=()):
    z=reference(d,budget,stopping); results=[]
    if z.empty:return pd.DataFrame()
    for mode in MODES:
        g=z[z['mode']==mode]
        for comp in ['random_image','random_group','mass_uncertainty','certificate']:
            sub=g[g.acquisition.isin(['ars',comp])];
            if sub.acquisition.nunique()!=2:continue
            keys=[*by,'case_key','model_key','seed']; metrics=['gain_pp','query_count','test_feasible','test_harmful']
            p=sub.pivot_table(index=keys,columns='acquisition',values=metrics,aggfunc='mean',dropna=True)
            if p.empty:continue
            delta=pd.DataFrame({k:p[k]['ars']-p[k][comp] for k in metrics}).dropna().reset_index()
            if delta.empty:continue
            delta=delta.groupby([*by,'case_key','model_key'],dropna=False)[metrics].mean().reset_index()
            gs=delta.groupby(list(by),dropna=False) if by else [((),delta)]
            for key,x in gs:
                vals=key if isinstance(key,tuple) else (key,); results.append(dict(zip(by,vals),mode=mode,baseline=comp,n_cases=len(x),n_models=x.model_key.nunique(),gain_delta_pp=x.gain_pp.mean(),query_delta=x.query_count.mean(),feasible_delta_pp=100*x.test_feasible.mean(),harmful_delta_pp=100*x.test_harmful.mean(),wins_pct=100*x.gain_pp.gt(1e-12).mean(),ties_pct=100*x.gain_pp.abs().le(1e-12).mean()))
    return pd.DataFrame(results)

def paired_plot(t):
    if t.empty:return None
    t=t.copy(); t['label']=t['mode']+' vs '+t.baseline+' (n='+t.n_cases.astype(str)+')'; y=np.arange(len(t)); fig,axes=plt.subplots(1,4,figsize=(13,max(3,.38*len(t)+1.2)),sharey=True,layout='constrained')
    for ax,k,title,positive in zip(axes,['gain_delta_pp','query_delta','feasible_delta_pp','harmful_delta_pp'],['Gain Δ (pp)','Queries Δ','Feasible Δ (pp)','Harmful Δ (pp)'],[True,False,True,False]):
        v=t[k]; ax.barh(y,v,color=np.where((v>=0)==positive,'#278b83','#b95452')); ax.axvline(0,color='#777',lw=.8); ax.set_title(title,fontsize=10); _style(ax,'x'); ax.margins(x=.15)
    axes[0].set_yticks(y,t.label,fontsize=9);axes[0].invert_yaxis();return fig

def parameter_table(d,budget,stopping='early'):
    """Pair each alternative with its default on identical case/seed.
    Includes multi-factor blocks (cap/strategy, interval/delta, min gain/queries,
    uncertainty/eligibility) without silently averaging settings.
    """
    blocks=[('alpha',),('epsilon',),('smoothing',),('min_gain','min_queries'),('candidate_cap','cap_strategy'),('interval','delta'),('uncertainty','eligibility')]
    rows=[]; metrics=['gain_pp','harm_pp','query_count','test_feasible','reference_feasible','test_harmful','selected','full_oracle_pp','cap_gap_pp','certified']
    for mode in MODES:
        base=controlled(d,(),mode=mode,budget=budget,stopping=stopping)
        if base.empty:continue
        for block in blocks:
            if mode=='simple' and block in [('interval','delta'),('uncertainty','eligibility')]:continue
            if mode=='confidence' and block==('smoothing',):continue
            x=controlled(d,block,mode=mode,budget=budget,stopping=stopping)
            if x.empty:continue
            for values,g in x.groupby(list(block),dropna=False):
                vals=values if isinstance(values,tuple) else (values,)
                if all((pd.isna(v) and DEFAULT[k] is None) or v==DEFAULT[k] for k,v in zip(block,vals)):continue
                if block==('candidate_cap','cap_strategy') and pd.isna(vals[0]):continue
                keys=['case_key','seed']; a=g.groupby(keys)[metrics].mean(); b=base.groupby(keys)[metrics].mean(); both=a.join(b,lsuffix='_alt',rsuffix='_base',how='inner')
                if both.empty:continue
                both=both.groupby(level='case_key').mean(); r=dict(mode=mode,block=' / '.join(block),setting=' · '.join(f'{k}={"all" if pd.isna(v) else v}' for k,v in zip(block,vals)),n_cases=len(both))
                for k in metrics:
                    scale=100 if k in RATE else 1; r[k]=scale*both[k+'_alt'].mean();r['delta_'+k]=scale*(both[k+'_alt']-both[k+'_base']).mean()
                rows.append(r)
    return pd.DataFrame(rows)

def parameter_heatmap(t,mode):
    if t.empty:return None
    z=t[t['mode']==mode].copy();
    if z.empty:return None
    metrics=['gain_pp','query_count','reference_feasible','test_harmful','harm_pp','cap_gap_pp','selected']; mat=z[['delta_'+k for k in metrics]].to_numpy(float); signed=mat*np.array([1,-1,1,-1,-1,-1,1]); signed[:,-1]=0 # selection alone has no preferred direction
    scale=np.nanmax(np.abs(signed),axis=0); scale=np.where(scale>0,scale,1); colors=signed/scale
    fig,ax=plt.subplots(figsize=(12,max(3.8,.29*len(z)+1.5)),layout='constrained'); ax.imshow(colors,aspect='auto',cmap='RdYlGn',vmin=-1,vmax=1)
    ax.set_xticks(range(len(metrics)),['Gain Δ (pp)','Queries Δ','Fixed feasible Δ (pp)','Harmful Δ (pp)','New errors Δ (pp)','Cap loss Δ (pp)','Selected Δ (pp)'],rotation=15,ha='right'); ax.set_yticks(range(len(z)),[f'{s}  [n={n}]' for s,n in zip(z.setting,z.n_cases)],fontsize=8)
    for i in range(len(z)):
        for j in range(len(metrics)):ax.text(j,i,f'{mat[i,j]:+.2f}',ha='center',va='center',fontsize=8,color='#202329')
    for i in range(1,len(z)):
        if z.block.iloc[i]!=z.block.iloc[i-1]:ax.axhline(i-.5,color='white',lw=2)
    ax.set_title(f'{mode.title()} — change from matched default policy'); return fig

def parameter_curves(d,stopping='early'):
    if d.empty:return None
    fig,axes=plt.subplots(2,3,figsize=(14,7),layout='constrained'); found=False
    for row,mode in enumerate(MODES):
        for j,axis in enumerate(['alpha','epsilon','min_queries']):
            x=controlled(d,(axis,'budget'),mode=mode,stopping=stopping); x=x[x.budget.gt(0)]
            # Keep only budgets with at least two levels, match all levels within budget.
            parts=[matched(g,[axis]) for _,g in x.groupby('budget') if g[axis].nunique()>1]
            t=summarize(pd.concat(parts,ignore_index=True),['budget',axis]) if parts else pd.DataFrame(); ax=axes[row,j]
            if t.empty:_blank(ax);continue
            found=True
            for b,g in t.groupby('budget'):
                g=g.sort_values(axis); ax.plot(g[axis],g.gain_pp,marker='o',ms=4,label=f'B={b} · n={int(g.n_cases.min())}')
            ax.axhline(0,color='#777',lw=.8); ax.set(title=f'{mode} · {axis}',xlabel=axis,ylabel='Test net gain (pp)');_style(ax);ax.legend(fontsize=8,frameon=False)
    if not found:plt.close(fig);return None
    return fig

def special_summary(d,p,budget,stopping='early'):
    a=reference(d,budget,stopping); a=a[a.acquisition.eq('ars')] if not a.empty else a
    if a.empty:return pd.DataFrame()
    # Compare ranking modes on identical feedback cases/seed within each displayed stratum.
    parts=[matched(g,['mode']) for _,g in a.groupby(['condition','representation'],dropna=False)]
    a=pd.concat(parts,ignore_index=True) if parts else a
    t=summarize(a,['condition','representation','mode','scenario'])
    if t.empty:return t
    return t

def special_plot(t):
    if t.empty:return None
    t=t.copy();t['label']=t.condition+' · '+t.representation; order=t[['scenario','label']].drop_duplicates().sort_values(['scenario','label']).label.tolist(); y=np.arange(len(order)); metrics=['oracle_available','gain_pp','test_feasible','test_harmful','query_count']; fig,axes=plt.subplots(1,5,figsize=(16,max(4,.36*len(order)+1.5)),sharey=True,layout='constrained')
    for ax,k in zip(axes,metrics):
        for mode,offset,col in [('simple',-.15,'#367ca7'),('confidence',.15,'#df852f')]:
            g=t[t['mode']==mode].set_index('label').reindex(order); v=_scaled(k,g[k]); ax.barh(y+offset,v,height=.26,color=col,label=mode)
        ax.set_title(LABELS[k],fontsize=10);_style(ax,'x');
        if k=='gain_pp':ax.axvline(0,color='#777',lw=.8)
    counts=t.groupby('label').n_cases.min();axes[0].set_yticks(y,[f'{x}  (n≥{int(counts[x])})' for x in order],fontsize=8);axes[0].invert_yaxis();axes[-1].legend(frameon=False,fontsize=8);return fig

def matched_model_contrasts(d,budget,stopping='early'):
    """Configuration-matched model contrasts, NOT matched feedback instances.
    Compare condition against normal within representation; compare representation
    against pixels within condition. Data seed/task/grid/tree fixed, run fixed.
    """
    a=reference(d,budget,stopping); a=a[a.acquisition.eq('ars')] if not a.empty else a
    if a.empty:return pd.DataFrame()
    metrics=['gain_pp','oracle_pp','test_feasible','test_harmful','query_count','baseline_test_accuracy']
    keys=['run','task','grid','tree','data_seed','mode','condition','representation','model_key']
    x=a.groupby(keys+['case_key'],dropna=False)[metrics].mean().reset_index().groupby(keys,dropna=False)[metrics].mean().reset_index()
    rows=[]
    for axis,baseline,other in [('condition','normal','representation'),('representation','pixels','condition')]:
        match=['run','task','grid','tree','data_seed','mode',other]
        # Ambiguous multiple models in a configuration are excluded, not averaged.
        z=x[~x.duplicated(match+[axis],keep=False)]
        b=z[z[axis].eq(baseline)].drop(columns=[axis,'model_key'])
        for level,g in z[~z[axis].eq(baseline)].groupby(axis):
            q=g.merge(b,on=match,suffixes=('_alt','_base'),validate='many_to_one')
            for (mode,context),r in q.groupby(['mode',other]):
                row=dict(contrast=axis,level=level,context=context,mode=mode,model_pairs=len(r))
                for k in metrics: row['delta_'+k]=(r[k+'_alt']-r[k+'_base']).mean()*(100 if k in RATE or k=='baseline_test_accuracy' else 1)
                rows.append(row)
    return pd.DataFrame(rows)

def certificate_summary(d,budget,stopping='early'):
    a=reference(d,budget,stopping); a=a[(a['mode']=='confidence')&(a.acquisition=='ars')] if not a.empty else a
    if a.empty:return None,pd.DataFrame()
    a=a.copy(); a['cert_test_feasible']=a.test_feasible.astype(float).where(a.certified); a['cert_pool_failure']=a.pool_false_certificate.astype(float).where(a.certified); a['cert_test_failure']=a.test_false_certificate.astype(float).where(a.certified)
    cols=['certified','cert_test_feasible','cert_pool_failure','cert_test_failure']; x=a.groupby(['cohort','case_key'])[cols].mean().reset_index(); t=x.groupby('cohort')[cols].mean().mul(100).reset_index(); count=a.groupby('cohort').agg(cases=('case_key','nunique'),certified_sessions=('certified','sum')).reset_index();t=t.merge(count,on='cohort')
    fig,axes=plt.subplots(1,2,figsize=(13,4.4),layout='constrained'); cert=a[a.certified];
    if cert.empty:_blank(axes[0],'No certified revisions at this budget')
    else:
        for cohort,g in cert.groupby('cohort'):axes[0].scatter(g.pool_gain_pp,g.gain_pp,s=26,alpha=.45,label=cohort)
        lo=min(0,cert.pool_gain_pp.min(),cert.gain_pp.min()); hi=max(.01,cert.pool_gain_pp.max(),cert.gain_pp.max());axes[0].plot([lo,hi],[lo,hi],ls='--',color='#777',lw=.9);axes[0].axhline(0,color='#777',lw=.8);axes[0].set(xlabel='Actual pool gain (pp)',ylabel='Actual held-out test gain (pp)');axes[0].legend(fontsize=8,frameon=False);_style(axes[0])
    y=np.arange(len(t));axes[1].barh(y-.16,t.cert_pool_failure,height=.3,label='Pool',color='#367ca7');axes[1].barh(y+.16,t.cert_test_failure,height=.3,label='Test',color='#df852f');axes[1].set_yticks(y,[f'{x} (cert={int(n)})' for x,n in zip(t.cohort,t.certified_sessions)],fontsize=8);axes[1].set(xlim=(0,100),xlabel='Failure among certified cases (%)');axes[1].legend(frameon=False);_style(axes[1],'x');return fig,t

def normal_performance_plot(d,budget,stopping='early'):
    a=reference(d,budget,stopping)
    if a.empty:return None,pd.DataFrame()
    a=a[a.acquisition.isin(['ars','random_image'])].copy()
    if a.empty:return None,pd.DataFrame()
    a['label']=a.task.astype(str)+' · '+a.tree.astype(str)+' · '+a.grid.astype(str)+'×'+a.grid.astype(str)
    parts=[matched(g,['mode','acquisition']) for _,g in a.groupby('label')]
    a=pd.concat(parts,ignore_index=True) if parts else a
    t=summarize(a,['label','mode','acquisition']);
    if t.empty:return None,t
    order=sorted(t.label.unique()); y=np.arange(len(order)); metrics=['gain_pp','test_feasible','test_harmful','query_count']; fig,axes=plt.subplots(1,4,figsize=(14,max(3.5,.58*len(order)+1.4)),sharey=True,layout='constrained')
    styles=[('simple','ars',-.24,'#367ca7','o'),('simple','random_image',-.08,'#367ca7','x'),('confidence','ars',.08,'#df852f','o'),('confidence','random_image',.24,'#df852f','x')]
    for ax,k in zip(axes,metrics):
        for mode,acq,offset,col,marker in styles:
            g=t[(t['mode']==mode)&(t.acquisition==acq)].set_index('label').reindex(order)
            if g[k].notna().any():ax.scatter(_scaled(k,g[k]),y+offset,color=col,marker=marker,s=32,label=f'{mode} / {acq}',alpha=.9)
        ax.set_title(LABELS[k],fontsize=10);_style(ax,'x')
        if k=='gain_pp':ax.axvline(0,color='#777',lw=.8)
    counts=t.groupby('label').n_cases.min();axes[0].set_yticks(y,[f'{x}  (n≥{int(counts[x])})' for x in order],fontsize=8);axes[0].invert_yaxis();axes[-1].legend(frameon=False,fontsize=8,loc='upper center',bbox_to_anchor=(.5,-.15));return fig,t


def special_parameter_transfer(d,budget,stopping='early'):
    """Selected, interpretable ablations by exclusive cohort, not tuned winners."""
    if d.empty:return None,pd.DataFrame()
    chosen={'alpha=0.0','alpha=1.0','epsilon=0.01','epsilon=0.05','smoothing=0.25','smoothing=5.0',
            'interval=legacy_hoeffding · delta=0.05','interval=hypergeom · delta=0.05',
            'interval=hypergeom_budget · delta=0.01','interval=hypergeom_budget · delta=0.1',
            'candidate_cap=5.0 · cap_strategy=smallest_reach','candidate_cap=5 · cap_strategy=smallest_reach'}
    parts=[]
    for cohort,g in d.groupby('cohort'):
        t=parameter_table(g,budget,stopping)
        if not t.empty:parts.append(t[t.setting.isin(chosen)].assign(cohort=cohort))
    if not parts:return None,pd.DataFrame()
    t=pd.concat(parts,ignore_index=True)
    if t.empty or t.cohort.nunique()<2:return None,t
    t['label']=t['mode']+' · '+t.setting; metrics=['delta_gain_pp','delta_query_count','delta_test_harmful']; names=['Net gain Δ (pp)','Queries Δ','Harmful edits Δ (pp)']; fig,axes=plt.subplots(1,3,figsize=(15,max(4,.37*t.label.nunique()+1.8)),sharey=True,layout='constrained')
    labels=sorted(t.label.unique()); cohorts=sorted(t.cohort.unique());
    for j,(ax,k,name) in enumerate(zip(axes,metrics,names)):
        z=t.pivot(index='label',columns='cohort',values=k).reindex(index=labels,columns=cohorts); a=z.to_numpy(float); finite=a[np.isfinite(a)];lim=max(np.max(np.abs(finite)) if finite.size else 0,1e-8);cmap=plt.get_cmap('RdYlGn').copy();cmap.set_bad('#eeeeee'); ax.imshow(a*(1 if j==0 else -1),aspect='auto',cmap=cmap,vmin=-lim,vmax=lim)
        ax.set_xticks(range(len(cohorts)),cohorts,rotation=35,ha='right',fontsize=8);ax.set_title(name,fontsize=10);ax.set_yticks(range(len(labels)),labels,fontsize=8)
        for i in range(len(labels)):
            for k2 in range(len(cohorts)):
                if np.isfinite(a[i,k2]):ax.text(k2,i,f'{a[i,k2]:+.2f}',ha='center',va='center',fontsize=8)
    return fig,t


def cohort_profile_plot(t):
    if t.empty or not (t.cohort!='Normal · pixels').any():return None
    t=t.copy().sort_values(['cohort','representation']); t['label']=t.cohort+' · '+t.representation; y=np.arange(len(t)); fig,axes=plt.subplots(1,4,figsize=(14,max(3.8,.47*len(t)+1.4)),sharey=True,layout='constrained')
    axes[0].barh(y,t.baseline_pp,color='#719ac0'); axes[0].set_title('Baseline accuracy (%)',fontsize=10)
    axes[1].barh(y,t.median_candidates,color='#719ac0'); axes[1].set_title('Median candidates',fontsize=10)
    axes[2].barh(y,t.positive_pct,color='#c5d4dc',label='Positive gain');axes[2].barh(y,t.feasible_pct,color='#278b83',label='Harm-feasible'); axes[2].set_title('Opportunity rate (%)',fontsize=10);axes[2].set_xlim(0,100);axes[2].legend(frameon=False,fontsize=8,loc='upper center',bbox_to_anchor=(.5,-.14))
    axes[3].barh(y,t.oracle_pp,color='#278b83');axes[3].set_title('Mean feasible oracle (pp)',fontsize=10)
    axes[0].set_yticks(y,[f'{a} (n={b})' for a,b in zip(t.label,t.cases)],fontsize=9);axes[0].invert_yaxis()
    for ax in axes:_style(ax,'x')
    return fig


def complexity_plot(d,budget,stopping='early'):
    """Does acquisition difficulty depend on the size of the candidate/group family?"""
    a=reference(d,budget,stopping)
    if a.empty or 'groups' not in a:return None,pd.DataFrame()
    a=a[a.acquisition.eq('ars')].copy(); a=a[pd.to_numeric(a.groups,errors='coerce').notna()]
    if a.empty:return None,pd.DataFrame()
    a['groups']=pd.to_numeric(a.groups); a['n_considered']=pd.to_numeric(a.n_considered) if 'n_considered' in a else pd.to_numeric(a.n_candidates)
    a=matched(a,['mode']); parts=[]
    if a.empty:return None,pd.DataFrame()
    fig,axes=plt.subplots(2,2,figsize=(11,6.6),layout='constrained'); bins=[0,1,4,9,19,np.inf]; names=['1','2–4','5–9','10–19','20+']
    for row,(variable,label) in enumerate([('n_considered','Candidates'),('groups','Affected membership groups')]):
        x=a.copy(); x['size_bin']=pd.cut(x[variable],bins=bins,labels=names,include_lowest=False).astype(object);x=x[x.size_bin.notna()];t=summarize(x,['mode','size_bin'])
        if t.empty:
            for ax in axes[row]:_blank(ax)
            continue
        parts.append(t.assign(variable=variable))
        for ax,metric in zip(axes[row],['query_count','caught_opportunity']):
            for mode,col in [('simple','#367ca7'),('confidence','#df852f')]:
                g=t[t['mode']==mode].set_index('size_bin').reindex(names); ax.plot(range(len(names)),_scaled(metric,g[metric]),marker='o',label=mode,color=col)
            counts=t.groupby('size_bin').n_cases.min();ax.set_xticks(range(len(names)),[f'{b}\n(n={int(counts.get(b,0))})' for b in names]);ax.set(title=LABELS[metric],xlabel=label);_style(ax)
    if not parts:plt.close(fig);return None,pd.DataFrame()
    axes[0,0].legend(frameon=False,fontsize=9);return fig,pd.concat(parts,ignore_index=True)
