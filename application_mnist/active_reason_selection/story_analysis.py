"""Compact, matched ARS research figures. Reads only committed benchmark results."""
from contextlib import closing
import json
import sqlite3
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from . import query_analysis as qa

COLORS={'ars':'#24678d','certificate':"#078900",'random_image':'#b77a38','random_group':'#8262a5','mass_uncertainty':'#727d87','simple':'#24678d','confidence':"#078900"}
KEYS=['case_key','seed']

def matched(d, plan, vary, reference=None, restrict=None):
    """Use exactly the recorded planned combinations at the fixed reference.
    Match case × query seed over *all* planned levels in the comparison.
    No outcomes used to choose context; no implicit pooling across runs.
    """
    if d.empty: return d.copy(),[]
    ref={k:qa._val(v) for k,v in {**qa.DEFAULT,**(reference or {})}.items()}
    vary=list(vary); context={k:v for k,v in ref.items() if k not in vary}
    restrict=restrict or {}
    def subset(z):
        x=qa._same(qa._normalized(z),context)
        for k,vals in restrict.items():
            x=x[x[k].isin([qa._val(v) for v in vals])]
        return x
    x=subset(d); p=subset(plan if not plan.empty else d)
    levels=list(p[vary].drop_duplicates().itertuples(index=False,name=None))
    if not levels or x.empty: return x.iloc[:0],levels
    expected=set(levels)
    x=x[x[vary].apply(tuple,axis=1).isin(expected)].copy()
    if x.duplicated(KEYS+vary).any(): raise ValueError('Duplicate policy sessions; select one benchmark at a time.')
    x=x[x.groupby(KEYS,dropna=False)[vary[0]].transform('size').eq(len(expected))].copy()
    return x,levels

def scored(d,gain=0.,harm=.10):
    z=d.copy(); z['selected']=z.status.eq('select')
    known=z.test_accuracy_change.notna()&z.test_harm.notna()
    z['good']=np.where(~z.selected,0.,np.where(known,(z.test_accuracy_change.gt(gain+1e-12)&z.test_harm.le(harm+1e-12)).astype(float),np.nan))
    return z

def summary(d,by,gain=0.,harm=.10):
    if d.empty:return pd.DataFrame()
    z=scored(d,gain,harm); rows=[]
    for key,g in z.groupby(by,sort=False,dropna=False):
        key=key if isinstance(key,tuple) else (key,)
        q=g.query_count[g.selected]
        rows.append(dict(zip(by,key),n=len(g),cases=g.case_key.nunique(),models=g.model_key.nunique(),selected_pct=100*g.selected.mean(),
                         feasible_pct=100*g.good.mean() if g.good.notna().all() else np.nan,
                         queries_all=g.query_count.mean(),queries_selected=q.median(),
                         reject_pct=100*g.status.eq('reject').mean(),abstain_pct=100*g.status.eq('abstain').mean(),
                         gain_pp=100*g.test_accuracy_change.mean()))
    return pd.DataFrame(rows)

def label(v):return qa._label(v).replace('mass–unc.','mass–uncertainty').replace('random img','random image')
def _axes(nr,nc,w=4.4,h=3.0):return plt.subplots(nr,nc,figsize=(w*nc,h*nr),squeeze=False,layout='constrained')
def _empty(ax,msg='No matched data'):ax.text(.5,.5,msg,transform=ax.transAxes,ha='center',va='center',color='#777');ax.set_axis_off()
def _legend(ax):
    handles,labels=ax.get_legend_handles_labels()
    if handles:ax.legend(frameon=False,fontsize=8)
def _panels(z,cohort):return list(z[cohort].drop_duplicates()) if not z.empty else []

def budget_figure(z,cohort='condition',gain=0.,harm=.10):
    """Budget sweep. Independent sessions at different budgets, not prefixes."""
    t=summary(z,[cohort,'mode','budget'],gain,harm)
    if t.empty:return None,t
    cats=_panels(t,cohort); fig,axs=_axes(2,len(cats))
    for j,c in enumerate(cats):
        s=t[t[cohort].eq(c)]; a,b=axs[:,j]; n=s.cases.max(); a.set_title(f'{c} · {n} cases')
        for mode,g in s.groupby('mode'):
            g=g.sort_values('budget'); color=COLORS.get(mode)
            a.plot(g.budget,g.selected_pct,'o-',color=color,label=f'{mode}: selected')
            a.plot(g.budget,g.feasible_pct,'s--',color=color,alpha=.8,label=f'{mode}: test-feasible')
            b.plot(g.budget,g.queries_all,'o-',color=color,label=f'{mode}: all outcomes')
            b.plot(g.budget,g.queries_selected,'s--',color=color,label=f'{mode}: selected only')
        a.set(ylabel='Sessions (%)',ylim=(-3,103),xlabel='Allowed budget'); b.set(ylabel='Actual requests',xlabel='Allowed budget',ylim=(0,None));_legend(a);_legend(b)
    fig.suptitle('Budget, selection and actual expert effort');return fig,t

def acquisition_figure(z,cohort='condition',gain=0.,harm=.10):
    """Fixed configured budget per panel, all terminal outcomes in denominator."""
    if z.empty:return None,pd.DataFrame()
    z=scored(z,gain,harm);cats=_panels(z,cohort);modes=list(z['mode'].unique());fig,axs=_axes(len(modes),len(cats),4.6,3.4)
    for i,mode in enumerate(modes):
        for j,c in enumerate(cats):
            a=axs[i,j];s=z[z['mode'].eq(mode)&z[cohort].eq(c)]
            if s.empty:_empty(a);continue
            for name,g in s.groupby('acquisition'):
                q=np.arange(int(g.budget.max())+1); col=COLORS.get(name)
                sel=g.query_count[g.selected].to_numpy(); f=g.query_count[g.good.eq(1)].to_numpy()
                a.step(q,[100*(sel<=k).sum()/len(g) for k in q],where='post',color=col,label=label(name))
                if g.good.notna().all():a.step(q,[100*(f<=k).sum()/len(g) for k in q],where='post',color=col,linestyle='--',alpha=.8)
            a.set(title=f'{c} · {mode} · n={s.case_key.nunique()}',xlabel='Queries',ylabel='Cumulative sessions (%)',ylim=(-3,103));_legend(a)
    fig.suptitle('Acquisition: selection (solid) and test-feasible selection (dashed)');return fig,summary(z,[cohort,'mode','acquisition'],gain,harm)

def candidates(path,case_keys,run,gain=0.,harm=.10):
    """Full discovered candidate family, common criterion on each split.
    Unknown/missing outcomes stay unknown. Does not read images or labels."""
    wanted={k.split('::')[-1]:k for k in case_keys}; rows=[]
    with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True,timeout=30)) as db:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='candidates'").fetchone():return pd.DataFrame(columns=['case_key','pool_available','test_available'])
        for cid,payload in db.execute('SELECT case_id,payload FROM candidates'):
            if cid not in wanted:continue
            cs=json.loads(payload);row={'case_key':wanted[cid]}
            for split in ['pool','test']:
                valid=[]
                for c in cs:
                    r=c.get(split,{})
                    if r.get('accuracy_change') is None or r.get('reach') is None:continue
                    g=float(r['accuracy_change']);h=(float(r['reach'])-g)/2
                    if g>gain+1e-12 and h<=harm+1e-12:valid.append(g)
                known=all(c.get(split,{}).get('accuracy_change') is not None and c.get(split,{}).get('reach') is not None for c in cs)
                row[split+'_available']=float(bool(valid)) if known else np.nan
                row[split+'_oracle_pp']=100*max([0.]+valid) if known else np.nan
            rows.append(row)
    return pd.DataFrame(rows,columns=['case_key','pool_available','test_available','pool_oracle_pp','test_oracle_pp'])

def diagnosis_figure(z,oracle,cohort='condition',gain=0.,harm=.10):
    if z.empty or oracle.empty:return None,pd.DataFrame(),pd.DataFrame()
    s=scored(z,gain,harm).merge(oracle,on='case_key',how='left',validate='many_to_one'); rows=[]
    cats=['No feasible candidate; no selection','Feasible candidate; no selection','Selected, not feasible','Selected and feasible','Unknown']
    colors=['#b9bec5','#e3b364','#bd6460','#278b78','#777777']
    for split in ['pool','test']:
        available=s[split+'_available']; known=s[split+'_accuracy_change'].notna()&s[split+'_harm'].notna()
        good=s[split+'_accuracy_change'].gt(gain+1e-12)&s[split+'_harm'].le(harm+1e-12)
        status=np.select([s.selected&known&good,s.selected&known&~good,~s.selected&available.eq(1),~s.selected&available.eq(0)],[cats[3],cats[2],cats[1],cats[0]],default=cats[4])
        tmp=s.assign(category=status)
        for (c,m),g in tmp.groupby([cohort,'mode']):
            rows.append({cohort:c,'mode':m,'split':split,'n':len(g),**{k:100*g.category.eq(k).mean() for k in cats}})
    t=pd.DataFrame(rows);fig,axs=_axes(1,2,6,3.7)
    for a,split in zip(axs[0],['pool','test']):
        g=t[t.split.eq(split)];left=np.zeros(len(g)); y=np.arange(len(g));
        for k,col in zip(cats,colors):
            v=g[k].to_numpy();a.barh(y,v,left=left,color=col,label=k);left+=v
        a.set(yticks=y,yticklabels=[f'{r[cohort]} · {r["mode"]} (n={r["n"]})' for _,r in g.iterrows()],xlim=(0,100),xlabel='Sessions (%)',title=split.title()+' retrospective outcome');a.invert_yaxis()
    axs[0,1].legend(fontsize=8,frameon=False,loc='upper left',bbox_to_anchor=(0,-.20),ncol=2)
    fig.suptitle('Why do sessions fail to yield a useful revision?');return fig,t,s

def model_figure(z,oracle,cohort='condition',gain=0.,harm=.10):
    if z.empty:return None,pd.DataFrame()
    s=scored(z,gain,harm).merge(oracle,on='case_key',how='left',validate='many_to_one') if not oracle.empty else scored(z,gain,harm).assign(test_available=np.nan)
    rows=[]
    for (mid,mode),g in s.groupby(['model_key','mode']):
        r=g.iloc[0]; a=g.test_available; eligible=a.eq(1)
        rows.append(dict(model_key=mid,mode=mode,**{k:r[k] for k in [cohort,'representation','grid','tree'] if k in r},n=len(g),selection_pct=100*g.selected.mean(),feasible_pct=100*g.good.mean() if g.good.notna().all() else np.nan,available_pct=100*a.mean() if a.notna().all() else np.nan,capture_pct=100*g.loc[eligible,'good'].mean() if eligible.any() and g.loc[eligible,'good'].notna().all() else np.nan,queries=g.query_count.mean(),median_candidates=g.n_considered.median() if 'n_considered' in g else np.nan,median_groups=g.groups.median() if 'groups' in g else np.nan))
    t=pd.DataFrame(rows);cats=_panels(t,cohort);modes=list(t['mode'].unique())
    nmax=max(t.groupby([cohort,'mode']).size());fig,axs=_axes(len(modes),len(cats),5.8,max(3.2,.30*nmax+1.6))
    for i,mode in enumerate(modes):
        for j,c in enumerate(cats):
            a=axs[i,j];h=t[t[cohort].eq(c)&t['mode'].eq(mode)].copy()
            if h.empty:_empty(a);continue
            h=h.sort_values(['representation','grid','tree'],key=lambda x:x.astype(str));y=np.arange(len(h))
            names=[f'{r.representation} · {r.grid} · {r.tree} (n={r.n})' for r in h.itertuples()]
            if len(set(names))<len(names):names=[f'{name} · {key.split("::")[-1][:6]}' for name,key in zip(names,h.model_key)]
            for k,(_,r) in enumerate(h.iterrows()):
                if pd.notna(r.available_pct) and pd.notna(r.feasible_pct):a.plot([r.feasible_pct,r.available_pct],[k,k],color='#aab4bd',lw=2,zorder=1)
            a.scatter(h.available_pct,y,facecolors='none',edgecolors='#566675',s=50,label='Feasible candidate exists',zorder=3)
            a.scatter(h.feasible_pct,y,color=COLORS.get(mode),s=32,label='Feasible selection',zorder=4)
            a.set(yticks=y,yticklabels=names,xlim=(-4,104),xlabel='Cases / sessions (%)',title=f'{c} · {mode}');a.invert_yaxis();a.tick_params(axis='y',labelsize=8);a.grid(axis='x',alpha=.2);_legend(a)
    fig.suptitle('Model-level opportunity and recovery');return fig,t


def sensitivity_figure(d,plan,reference,cohort='condition',factors=('alpha','epsilon','min_queries','interval'),gain=0.,harm=.10,modes=('simple','confidence')):
    """Paired changes relative to the reference, one factor at a time.
    For all outcomes, query cost includes abstention/rejection. Feasible metric
    uses common test criterion even when policy epsilon or minimum gain changes.
    """
    if d.empty:return None,pd.DataFrame()
    ref={**qa.DEFAULT,**reference};rows=[]
    for factor in factors:
        for mode in modes:
            z,lev=matched(d,plan,[factor],ref,{'mode':[mode]})
            if z.empty or len(lev)<2:continue
            base=qa._val(ref[factor]);z=scored(z,gain,harm)
            if base not in z[factor].unique():continue
            keys=KEYS
            for c,g in z.groupby(cohort):
                b=g[g[factor].eq(base)].set_index(keys)
                for v,h in g.groupby(factor):
                    if v==base:continue
                    h=h.set_index(keys).reindex(b.index)
                    q=(h.query_count-b.query_count); good=(h.good-b.good); sel=h.selected.astype(float)-b.selected.astype(float)
                    rows.append({cohort:c,'mode':mode,'factor':factor,'level':label(v),'reference':label(base),'n':len(b),'delta_queries':q.mean(),'delta_feasible_pp':100*good.mean() if good.notna().all() else np.nan,'delta_selection_pp':100*sel.mean()})
    t=pd.DataFrame(rows)
    if t.empty:return None,t
    cats=_panels(t,cohort)
    # Align parameter labels once per cohort rather than annotating overlapping scatter points.
    order=[]
    for f in factors:
        for v in t.loc[t.factor.eq(f),'level'].unique():order.append((f,v))
    fig,axs=_axes(len(cats),2,6.1,max(3.2,.30*len(order)+1.4))
    y=np.arange(len(order)); labels=[f'{qa.LABELS.get(f,f)} = {v}' for f,v in order]
    for i,c in enumerate(cats):
        s=t[t[cohort].eq(c)];
        for j,(metric,title) in enumerate([('delta_queries','Δ mean actual requests (less is better)'),('delta_feasible_pp','Δ test-feasible selection (pp; more is better)')]):
            a=axs[i,j];a.axvline(0,color='#888',lw=.8);a.set_yticks(y,labels if j==0 else ['']*len(y));a.invert_yaxis();a.set(title=f'{c} · {title}',xlabel='Difference from reference');a.grid(axis='x',alpha=.15);a.tick_params(axis='y',labelsize=8)
            for mi,mode in enumerate(modes):
                g=s[s['mode'].eq(mode)].set_index(['factor','level']); vals=[g[metric].get(key,np.nan) for key in order]
                a.scatter(vals,y+(-.12 if mi==0 else .12),color=COLORS.get(mode),s=28,label=mode,zorder=3)
            for k in range(1,len(order)):
                if order[k][0]!=order[k-1][0]:a.axhline(k-.5,color='#bbb',lw=.7)
            _legend(a)
    fig.suptitle('Paired parameter effects relative to the reference policy');return fig,t
