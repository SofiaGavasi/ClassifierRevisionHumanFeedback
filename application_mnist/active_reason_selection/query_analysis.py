"""Read-only query-to-selection analysis for ars_benchmark_v1.

Uses the recorded policy settings, terminal outcomes and actual requests. All
factor comparisons hold other policy settings fixed and use matched case/seed
pairs within each model configuration. No classifier, labels or PySDD required.
"""
from pathlib import Path
import json
import sqlite3
from collections import Counter
from contextlib import closing
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

DEFAULT = dict(acquisition='ars', stopping='early', interval='hypergeom_budget',
               epsilon=.10, delta=.05, alpha=.65, smoothing=1., min_queries=5,
               min_gain=0., budget=25, uncertainty='auto', eligibility='auto',
               candidate_cap=None, cap_strategy='random', cap_seed=12)
BASELINES = {'random_candidate', 'smallest_reach', 'first_candidate'}
TERMINAL = {'select','reject','abstain'}
MODEL_COLUMNS = ['task','condition','representation','grid','tree','data_seed',
                 'requested_depth','min_leaf','actual_depth','leaves','n_features',
                 'train_accuracy','train_cue_flip_rate','available_mistakes','sampled_mistakes',
                 'benchmark_status','message']
SESSION_COLUMNS = ['session_id','policy_id','model_id','case_id','feedback_index',
                   'desired','n_candidates','n_considered','groups','enumeration_complete',
                   'status','query_count','candidate_id','certified','test_accuracy_change',
                   'test_harm','test_feasible','pool_accuracy_change','pool_harm',
                   'test_oracle_gain','test_feasible_candidates','baseline_test_accuracy',
                   'reason','message','mode','seed',*DEFAULT]
BLOCKS = {
    'Query strategy': ['budget','acquisition','stopping'],
    'Acquisition and estimates': ['alpha','smoothing','uncertainty','eligibility'],
    'Acceptance constraints': ['epsilon','min_queries','min_gain'],
    'Confidence bounds': ['interval','delta'],
    'Candidate restriction': ['candidate_cap','cap_strategy'],
}
GROUP_FIELDS = ['task','condition','representation','grid','tree']
MISSING = '<missing>'
UNCAPPED = '<uncapped>'
LABELS = {'budget':'Budget', 'acquisition':'Acquisition', 'stopping':'Stopping',
          'alpha':'α', 'epsilon':'ε', 'smoothing':'Smoothing', 'min_queries':'Min. queries',
          'min_gain':'Min. gain', 'interval':'Interval', 'delta':'δ',
          'uncertainty':'Uncertainty', 'eligibility':'Eligibility',
          'candidate_cap':'Cap', 'cap_strategy':'Cap strategy'}
SHORT = {'mass_uncertainty':'mass–unc.', 'random_image':'random img',
         'random_group':'random group','hypergeom_budget':'hypergeom B',
         'legacy_hoeffding':'legacy Hoeff.', 'hoeffding':'Hoeffding',
         'hypergeom':'hypergeom', 'smallest_reach':'smallest reach',
         'legacy_ars':'legacy ARS', UNCAPPED:'unlimited'}


def _json(path):
    try: return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError,ValueError): return {}


def discover(outputs):
    root=Path(outputs)
    rows=[dict(run=p.parent.relative_to(root).as_posix(), path=str(p.resolve()),
               modified=pd.Timestamp(p.stat().st_mtime, unit='s'))
          for p in root.rglob('results.sqlite') if p.is_file()]
    return pd.DataFrame(rows,columns=['run','path','modified']).sort_values('modified',ascending=False).reset_index(drop=True)


def _project(db, table, columns=None):
    for key,payload in db.execute(f'SELECT {"case_id" if table=="candidates" else "id"},payload FROM {table}'):
        row=json.loads(payload)
        if columns is not None: row={k:row[k] for k in columns if k in row}
        yield key,row


def load(outputs, runs=None):
    """None = newest discovered run; 'all', a relative run path, absolute run
    directory, results.sqlite path, or a list of these are also accepted.
    Each database is read in one short, consistent, read-only transaction.
    """
    root=Path(outputs).resolve(); found=discover(root)
    if runs is None:
        if found.empty: raise FileNotFoundError(f'No results.sqlite below {root}')
        paths=[Path(found.iloc[0].path)]
    elif isinstance(runs,str) and runs=='all': paths=[Path(p) for p in found.path]
    else:
        paths=[]
        for item in ([runs] if isinstance(runs,(str,Path)) else runs):
            p=Path(item); p=p if p.is_absolute() else root/p
            if p.name!='results.sqlite': p=p/'results.sqlite'
            if not p.is_file(): raise FileNotFoundError(p)
            if p.resolve() not in paths: paths.append(p.resolve())
    if not paths: raise FileNotFoundError('No selected benchmark databases')
    model_rows=[]; case_rows=[]; session_frames=[]; policy_rows=[]; inventory=[]; warnings=[]; run_paths={}
    for path in paths:
        try: run=path.parent.relative_to(root).as_posix()
        except ValueError: run=str(path.parent)
        run_paths[run]=path
        cfg=_json(path.parent/'settings.json'); planned=cfg.get('models',{})
        if not isinstance(planned,dict): planned={}
        for p in cfg.get('policies',[]): policy_rows.append(dict(p,run=run))
        # Prefer the relocated suite alongside the run, not the original absolute path.
        suite=path.parent.parent.parent
        try:
            prep=pd.read_csv(suite/'models.csv',dtype={'model_id':str})
            prep=prep[prep.model_id.notna()].drop_duplicates('model_id').set_index('model_id').to_dict('index')
        except (OSError,ValueError,KeyError): prep={}
        try:
            with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True,timeout=30)) as db:
                db.execute('BEGIN')
                tables={r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                if not {'models','cases','sessions'}<=tables:
                    warnings.append(f'{run}: schema not yet initialized'); continue
                mm={str(k):v for k,v in _project(db,'models')}
                cc=[dict(v,case_id=str(k)) for k,v in _project(db,'cases')]
                # Avoid keeping every candidate's verbose nested session metadata.
                ss=pd.DataFrame.from_records(dict(v,session_id=str(k)) for k,v in _project(db,'sessions',SESSION_COLUMNS))
        except (sqlite3.Error,ValueError) as e:
            warnings.append(f'{run}: {e}'); continue
        done=Counter(str(c['model_id']) for c in cc); failed=Counter(str(c['model_id']) for c in cc if c.get('case_status')!='ok')
        errors=Counter(ss.loc[ss.status.eq('error'),'model_id'].astype(str)) if not ss.empty else Counter()
        ids=list(dict.fromkeys([*map(str,planned),*mm,*done]))
        if not planned: warnings.append(f'{run}: manifest missing planned model IDs; not-started models cannot be counted.')
        for mid in ids:
            m={**prep.get(mid,{}),**mm.get(mid,{})}; expected=mm.get(mid,{}).get('sampled_mistakes',np.nan); status=mm.get(mid,{}).get('benchmark_status')
            if status=='error': progress='model error'
            elif status=='no_mistakes': progress='no mistakes'
            elif status=='ok' and pd.notna(expected) and done[mid]>=float(expected): progress='finished with failures' if failed[mid] or errors[mid] else 'finished'
            elif status=='ok' or done[mid]: progress='in progress'
            else: progress='not started' if mid in planned else 'unknown'
            model_rows.append({**{k:m.get(k) for k in MODEL_COLUMNS},'run':run,'model_id':mid,'model_key':run+'::'+mid,
                               'progress':progress,'sampled_mistakes':expected,'benchmark_status':status,'committed_cases':done[mid],'failed_cases':failed[mid],
                               'session_errors':errors[mid],'asset_hash':planned.get(mid)})
        for c in cc: case_rows.append(dict(c,run=run,case_key=run+'::'+str(c['case_id']),model_key=run+'::'+str(c['model_id'])))
        if not ss.empty:
            ss['run']=run; ss['case_key']=run+'::'+ss.case_id.astype(str); ss['model_key']=run+'::'+ss.model_id.astype(str)
            session_frames.append(ss)
        inventory.append(dict(run=run,planned_models=len(planned) if planned else np.nan,registered_models=len(mm),committed_cases=len(cc),sessions=len(ss),policy_configurations=len(cfg.get('policies',[])),session_errors=sum(errors.values())))
    m=pd.DataFrame(model_rows); c=pd.DataFrame(case_rows); s=pd.concat(session_frames,ignore_index=True) if session_frames else pd.DataFrame()
    if m.empty: m=pd.DataFrame(columns=['run','model_key','model_id','progress','committed_cases','failed_cases','session_errors','asset_hash',*MODEL_COLUMNS])
    for k in GROUP_FIELDS+['data_seed']:
        m[k]=m[k].fillna('unknown')
    for f in (c,s):
        if not f.empty:
            for k in GROUP_FIELDS+['data_seed']:
                v=f.model_key.map(m.set_index('model_key')[k]); f[k]=f[k].fillna(v) if k in f else v
    if not m.empty and m.asset_hash.notna().any():
        repeated=m.dropna(subset=['asset_hash']).groupby('asset_hash').run.nunique().gt(1).sum()
        if repeated: warnings.append(f'{repeated} model assets recur across runs. Keep runs separate or avoid duplicate experiments when pooling.')
    p=pd.DataFrame(policy_rows)
    return dict(models=m,cases=c,sessions=s,policies=p,inventory=pd.DataFrame(inventory),warnings=warnings,paths=run_paths)


def valid_sessions(s):
    if s.empty: return s.copy()
    d=s[s.status.isin(TERMINAL)].copy()
    if d.empty: return d
    required={'mode','acquisition','budget','query_count','seed','case_key','model_key',*DEFAULT}
    # Old schemas with missing values must not silently become default policies.
    missing=required-set(d.columns)
    if missing: raise ValueError(f'Unsupported session schema, missing: {sorted(missing)}')
    d=d[~d.acquisition.isin(BASELINES) & pd.to_numeric(d.budget,errors='coerce').gt(0)].copy()
    d['query_count']=pd.to_numeric(d.query_count,errors='coerce')
    bad=d.query_count.isna()|d.query_count.lt(0)|d.query_count.gt(pd.to_numeric(d.budget,errors='coerce'))
    if bad.any(): raise ValueError(f'{int(bad.sum())} invalid recorded query counts')
    d['selected']=d.status.eq('select')
    d['query_if_selected']=d.query_count.where(d.selected)
    for k in ('test_accuracy_change','test_harm','pool_accuracy_change','pool_harm'):
        if k not in d: d[k]=np.nan
        d[k]=pd.to_numeric(d[k],errors='coerce')
    return d


def filter_models(m, filters=None):
    d=m.copy()
    for key,values in (filters or {}).items():
        if key not in d: raise ValueError(f'Unknown model filter: {key}')
        values=values if isinstance(values,(list,tuple,set)) else [values]
        d=d[d[key].astype(str).isin(map(str,values))]
    return d


def _normalized(d):
    d=d.copy()
    for k in ['mode',*DEFAULT]:
        if k not in d: d[k]=MISSING
        d[k]=d[k].astype(object).where(d[k].notna(),UNCAPPED if k=='candidate_cap' else MISSING)
    return d


def _val(v): return UNCAPPED if v is None else v


def _sort(values):
    return sorted(values,key=lambda v:(0,float(v)) if isinstance(v,(int,float,np.number)) else (1,str(v)))


def _label(v):
    if v in SHORT: return SHORT[v]
    return f'{v:g}' if isinstance(v,(float,np.floating)) else str(v)


def _same(d,context):
    mask=np.ones(len(d),dtype=bool)
    for k,v in context.items(): mask &= d[k].eq(v).fillna(False).to_numpy(dtype=bool)
    return d.loc[mask]


def factor_context(policies, factor, mode, reference=None, overrides=None, allow_fallback=True):
    """Choose one context from available/planned settings, not from outcomes.
    Return fixed settings and all observed factor levels. Prefer reference; if
    not present, closest context with >=2 levels, explicitly reported.
    """
    ref={k:_val(v) for k,v in {**DEFAULT,**(reference or {})}.items()}
    if factor=='cap_strategy' and ref['candidate_cap']==UNCAPPED: ref['candidate_cap']=10
    ref.update({k:_val(v) for k,v in (overrides or {}).items()})
    p=_normalized(policies)
    p=p[p['mode'].eq(mode)&~p.acquisition.isin(BASELINES)&pd.to_numeric(p.budget,errors='coerce').gt(0)]
    p=p[~p[list(DEFAULT)].eq(MISSING).any(axis=1)]
    if factor=='cap_strategy': p=p[p.candidate_cap.ne(UNCAPPED)]
    fixed=[k for k in DEFAULT if k!=factor]
    if p.empty: return None
    p=p[[*fixed,factor]].drop_duplicates()
    choices=[]
    for keys,g in p.groupby(fixed,sort=False,dropna=False):
        levels=_sort(g[factor].unique())
        if len(levels)<2: continue
        context=dict(zip(fixed,keys)); diffs=[k for k in fixed if context[k]!=ref[k]]
        # Prefer default/reference settings. Especially avoid silently replacing
        # early stopping or acquisition when analysing other parameters.
        weights={'stopping':30,'acquisition':20,'budget':4,'candidate_cap':5,'cap_strategy':3,'interval':2}
        cost=sum(weights.get(k,1) for k in diffs)
        distance=abs(float(context.get('budget',ref['budget']))-float(ref['budget'])) if isinstance(ref['budget'],(int,float)) else 0
        choices.append((cost,distance,-len(levels),str(context),context,levels,diffs))
    if not choices: return None
    best=min(choices,key=lambda a:a[:4]); _,_,_,_,context,levels,diffs=best
    if diffs and not allow_fallback: return None
    return dict(factor=factor,mode=mode,context=context,levels=levels,differences=diffs,reference=ref)


def metrics(g, min_test_gain=0., max_test_harm=.10):
    sel=g[g.status.eq('select')]; q=sel.query_count
    known=sel.test_accuracy_change.notna()&sel.test_harm.notna()
    feasible=(sel.test_accuracy_change.gt(min_test_gain+1e-12)&sel.test_harm.le(max_test_harm+1e-12))
    # Do not silently interpret absent evaluation fields as zero.
    return dict(n_sessions=len(g),n_cases=g.case_key.nunique(),n_models=g.model_key.nunique(),
                n_selected=len(sel),selection_pct=100*len(sel)/len(g),
                reject_pct=100*g.status.eq('reject').mean(),abstain_pct=100*g.status.eq('abstain').mean(),
                median_queries_selected=q.median(),q25_selected=q.quantile(.25),q75_selected=q.quantile(.75),
                mean_queries_all=g.query_count.mean(),median_queries_all=g.query_count.median(),
                mean_gain_pp=100*g.test_accuracy_change.mean(),
                feasible_selection_pct=100*feasible.sum()/len(g) if known.all() else np.nan,
                harmful_selection_pct=100*sel.test_accuracy_change.lt(0).sum()/len(g) if sel.test_accuracy_change.notna().all() else np.nan)


def compare(d, policies, factors, group_by=GROUP_FIELDS, modes=('simple','confidence'),
            reference=None, context_overrides=None, allow_fallback=True,
            min_test_gain=0., max_test_harm=.10):
    """Strict matched comparisons: identical case × seed pairs at all levels.
    Model configurations are rows, never mixed unless the caller removes axes.
    """
    if d.empty: return pd.DataFrame(),[]
    x=_normalized(d); p=policies if not policies.empty else x
    out=[]; specs=[]; group_by=list(group_by)
    for mode in modes:
        for factor in factors:
            spec=factor_context(p,factor,mode,reference,(context_overrides or {}).get(factor),allow_fallback)
            if spec is None: continue
            specs.append(spec)
            z=_same(x[x['mode'].eq(mode)],spec['context']); z=z[z[factor].isin(spec['levels'])]
            if z.empty: continue
            keys=['case_key','seed']; lev=spec['levels']
            if z.duplicated(keys+[factor]).any():
                raise ValueError(f'Duplicate policy results for {mode}/{factor}; check run-qualified IDs and settings.')
            gs=z.groupby(group_by,dropna=False,sort=False) if group_by else [((),z)]
            for key,g in gs:
                key=key if isinstance(key,tuple) else (key,)
                n_before=g[keys].drop_duplicates().shape[0]
                count=g.groupby(keys,dropna=False)[factor].transform('nunique')
                matched=g[count.eq(len(lev))]
                if matched.empty: continue
                for value,h in matched.groupby(factor,sort=False,dropna=False):
                    out.append(dict(zip(group_by,key),mode=mode,factor=factor,level=value,
                                    available_pairs=n_before,**metrics(h,min_test_gain,max_test_harm)))
    return pd.DataFrame(out),specs


def context_table(specs):
    return pd.DataFrame([dict(mode=s['mode'],parameter=s['factor'],levels=', '.join(map(_label,s['levels'])),
                              budget=s['context'].get('budget','varied'),acquisition=s['context'].get('acquisition','varied'),
                              stopping=s['context'].get('stopping','varied'),
                              cap=_label(s['context'].get('candidate_cap','varied')),
                              changed_context=', '.join(f'{k}={_label(s["context"][k])}' for k in s['differences']) or 'reference',
                              fixed_settings=', '.join(f'{k}={_label(v)}' for k,v in s['context'].items())) for s in specs])


def _config_label(row,fields):
    parts=[]
    for k in fields:
        v=row[k]
        if k=='grid': v=f'{v:g}×{v:g}' if isinstance(v,(int,float,np.number)) else str(v)
        parts.append(str(v))
    return ' · '.join(parts)


def matrix_plot(table,specs,group_by=GROUP_FIELDS,title='',show_n=True,max_rows=30):
    """One combined panel: color = median selection queries; cell annotation
    = selection rate and matched denominator. Blank = no matched data.
    Paginate long suites to keep text readable.
    """
    if table.empty:return []
    fields=list(group_by)+['mode']; t=table.copy()
    t['row_label']=t.apply(lambda r:_config_label(r,fields),axis=1)
    # Union of actual displayed levels across modes, with distinct factor columns.
    factors=list(dict.fromkeys(s['factor'] for s in specs))
    columns=[(f,v) for f in factors for v in _sort({v for s in specs if s['factor']==f for v in s['levels']})]
    def row_order(values):
        ranks={'representation':['pixels','concepts','hybrid'],'tree':['shallow','medium','deep','pruned'],
               'mode':['simple','confidence'],'condition':['normal']}
        if values.name=='grid': return pd.to_numeric(values,errors='coerce').fillna(np.inf)
        order=ranks.get(values.name,[])
        return values.map(lambda v:f'{order.index(v):02}' if v in order else '99'+str(v))
    rows=t[fields+['row_label']].drop_duplicates().sort_values(fields,key=row_order).row_label.tolist()
    lookup={(r.row_label,r.factor,r.level):r for r in t.itertuples(index=False)}
    max_q=max(1,float(t.median_queries_selected.max())) if t.median_queries_selected.notna().any() else 1
    cmap=plt.get_cmap('Blues'); norm=Normalize(0,max_q); figs=[]
    for start in range(0,len(rows),max_rows):
        rr=rows[start:start+max_rows]; fig,ax=plt.subplots(figsize=(max(11,5+.84*len(columns)),max(3.2,2.2+.39*len(rr))),layout='constrained')
        for i,row in enumerate(rr):
            for j,(f,v) in enumerate(columns):
                r=lookup.get((row,f,v))
                if r is None: color='#f3f4f6'; label=''; text='#4b5563'
                elif not r.n_selected: color='#e5e7eb'; label=f'—\n0%'+(f' · n{r.n_sessions}' if show_n else ''); text='#475569'
                else:
                    q=r.median_queries_selected; color=cmap(.12+.78*norm(q)); label=f'{q:g}\n{r.selection_pct:.0f}%'+(f' · n{r.n_sessions}' if show_n else ''); text='white' if norm(q)>.68 else '#10263a'
                ax.add_patch(plt.Rectangle((j-.5,i-.5),1,1,facecolor=color,edgecolor='white',linewidth=1))
                ax.text(j,i,label,ha='center',va='center',fontsize=8,color=text,linespacing=1.35)
        ax.set(xlim=(-.5,len(columns)-.5),ylim=(len(rr)-.5,-.5)); ax.set_yticks(range(len(rr)),rr,fontsize=8)
        ax.set_xticks(range(len(columns)),[_label(v) for _,v in columns],rotation=35,ha='right',fontsize=8); ax.xaxis.tick_top(); ax.tick_params(length=0,pad=4)
        for l in ax.get_xticklabels(): l.set_rotation_mode('anchor'); l.set_va('bottom'); l.set_ha('left')
        for f in factors:
            inds=[j for j,(ff,_) in enumerate(columns) if ff==f]
            if not inds: continue
            ax.annotate(LABELS.get(f,f),xy=(np.mean(inds),1),xycoords=ax.get_xaxis_transform(),xytext=(0,64),textcoords='offset points',ha='center',va='bottom',fontsize=10,fontweight='medium',annotation_clip=False)
            if inds[0]: ax.axvline(inds[0]-.5,color='#8491a0',lw=1.2)
        for spine in ax.spines.values():spine.set_visible(False)
        ax.set_title(title+ (f' ({start+1}–{start+len(rr)} of {len(rows)})' if len(rows)>max_rows else ''),fontsize=12,pad=90)
        ax.set_xlabel('Cell: median queries among selections / selection rate · matched sessions. Darker: more queries. Grey: no selection. Blank: no matched data.',fontsize=9,labelpad=10)
        figs.append(fig)
    return figs


def selection_curve(d, by, min_test_gain=0.,max_test_harm=.10):
    """Empirical fraction selected by t, including nonselections in denominator."""
    if d.empty:return pd.DataFrame()
    rows=[]; by=list(by)
    for key,g in d.groupby(by,sort=False,dropna=False):
        key=key if isinstance(key,tuple) else (key,)
        max_t=int(g.budget.max()); observed=g.loc[g.selected,'query_count'].to_numpy()
        for t in range(max_t+1):
            rows.append(dict(zip(by,key),queries=t,selected_pct=100*(observed<=t).sum()/len(g),n_sessions=len(g)))
    return pd.DataFrame(rows)


def drilldown(d,policies,mode='simple',factor='acquisition',reference=None,context_overrides=None,
              allow_fallback=True,min_test_gain=0.,max_test_harm=.10):
    """Single-model / run focus, matched across one chosen factor. If only one
    policy exists, show its actual settings and outcomes rather than invent levels."""
    if d.empty:return d,pd.DataFrame(),None
    spec=factor_context(policies if not policies.empty else d,factor,mode,reference,context_overrides,allow_fallback)
    x=_normalized(d[d['mode'].eq(mode)])
    if x.empty:return x,pd.DataFrame(),None
    if spec:
        z=_same(x,spec['context']); z=z[z[factor].isin(spec['levels'])]
        if not z.empty:
            if z.duplicated(['case_key','seed',factor]).any():raise ValueError('Duplicate session settings in drilldown')
            z=z[z.groupby(['case_key','seed'],dropna=False)[factor].transform('nunique').eq(len(spec['levels']))].copy()
        if z.empty:return z,pd.DataFrame(),spec
    else:
        # No comparable factor sweep: choose nearest actual policy, not pool policies.
        ref={k:_val(v) for k,v in {**DEFAULT,**(reference or {})}.items()}
        configs=x[list(DEFAULT)].drop_duplicates().to_dict('records')
        chosen=min(configs,key=lambda c:(sum(c[k]!=ref[k] for k in DEFAULT),str(c)))
        z=_same(x,chosen).copy(); spec=dict(factor=factor,mode=mode,context={k:v for k,v in chosen.items() if k!=factor},levels=[chosen[factor]],differences=[k for k,v in chosen.items() if k!=factor and v!=ref[k]],reference=ref)
    z['variant']=z[factor].map(_label)
    t=pd.DataFrame([dict(variant=k,**metrics(g,min_test_gain,max_test_harm)) for k,g in z.groupby('variant',sort=False)])
    return z,t,spec


def drilldown_plot(z,t,factor):
    if z.empty:return None
    order=[_label(v) for v in _sort(z[factor].unique())]; t=t.set_index('variant').loc[order]
    colors=plt.get_cmap('tab10'); fig,axes=plt.subplots(1,3,figsize=(14,max(3.8,.47*len(order)+2)),layout='constrained',gridspec_kw={'width_ratios':[1.5,1.2,1.3]})
    for i,name in enumerate(order):
        g=z[z.variant.eq(name)]; q=g.loc[g.selected,'query_count'].to_numpy(); time=np.arange(int(g.budget.max())+1)
        axes[0].step(time,[100*(q<=v).sum()/len(g) for v in time],where='post',label=name,color=colors(i%10),lw=1.7)
        if len(q):
            axes[1].plot([np.quantile(q,.25),np.quantile(q,.75)],[i,i],color=colors(i%10),lw=5,solid_capstyle='round',alpha=.6)
            axes[1].scatter(np.median(q),i,color=colors(i%10),edgecolors='white',s=55,zorder=3)
            axes[1].scatter(q,np.full(len(q),i)+np.linspace(-.11,.11,len(q)),color=colors(i%10),s=9,alpha=.4)
        else: axes[1].text(.03,i,'No selection',transform=axes[1].get_yaxis_transform(),va='center',fontsize=8,color='#667085')
    axes[0].set(xlabel='Queries issued',ylabel='Sessions selected by this point (%)',ylim=(0,103)); axes[0].legend(fontsize=8,frameon=False)
    y=np.arange(len(order)); left=np.zeros(len(order))
    for k,col,label in [('selection_pct','#277f78','Select'),('reject_pct','#718299','Reject'),('abstain_pct','#c9ced6','Abstain')]:
        v=t[k].to_numpy(); axes[2].barh(y,v,left=left,color=col,label=label)
        for j,n in enumerate(v):
            if n>=12:axes[2].text(left[j]+n/2,j,f'{n:.0f}%',ha='center',va='center',fontsize=8,color='white' if k!='abstain_pct' else '#26313b')
        left+=v
    axes[1].set_yticks(y,[f'{a} (n={int(t.loc[a,"n_selected"])})' for a in order],fontsize=8); axes[1].invert_yaxis(); axes[1].set(xlabel='Queries among selections',xlim=(0,max(1,z.budget.max())*1.04))
    axes[2].set_yticks(y,order,fontsize=8); axes[2].invert_yaxis(); axes[2].set(xlabel='Terminal outcomes (%)',xlim=(0,100)); axes[2].legend(ncol=3,fontsize=8,frameon=False,loc='upper center',bbox_to_anchor=(.5,-.16))
    for ax in axes: ax.spines[['top','right']].set_visible(False); ax.grid(axis='x',alpha=.15); ax.set_axisbelow(True)
    return fig


def read_trace(path,session_id):
    with closing(sqlite3.connect(Path(path).resolve().as_uri()+'?mode=ro',uri=True,timeout=30)) as db:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='traces'").fetchone(): return pd.DataFrame(),pd.DataFrame()
        row=db.execute('SELECT payload FROM traces WHERE session_id=?',(str(session_id),)).fetchone()
    if row is None:return pd.DataFrame(),pd.DataFrame()
    data=json.loads(row[0]); return pd.DataFrame(data.get('trajectory',[])),pd.DataFrame(data.get('queries',[]))
