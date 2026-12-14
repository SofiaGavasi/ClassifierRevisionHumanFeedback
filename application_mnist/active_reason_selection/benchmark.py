"""Phase 2: paired ARS benchmark over a prepared suite, with resumable results.

Only feedback-reservoir labels are used to choose mistakes. Candidate generation
and cap selection are label-free given that feedback. Query labels enter the
policy one at a time; retrospective pool/test outcomes are computed afterwards.
"""
from itertools import product
import json, sqlite3, time
from pathlib import Path
import numpy as np
import pandas as pd
from application_mnist.experiments.ars_suite import stable_id, load_asset, file_hash, write_json
from .selection import ActiveReasonSelection, changed_mask, evaluate_on_labels
from .candidates import CandidateGenerator
from .integration import RevisedPredictor

DEFAULT_POLICY=dict(mode='simple',acquisition='ars',interval='hypergeom_budget',stopping='early',
                    epsilon=.10,delta=.05,alpha=.65,smoothing=1.,min_queries=5,min_gain=0.,budget=25,
                    uncertainty='auto',eligibility='auto',candidate_cap=None,cap_strategy='random',cap_seed=12,seed=10)


def policy_grid(base=None, axes=None):
    """Explicit Cartesian grid; callers can restrict axes to control total sessions."""
    base={**DEFAULT_POLICY,**(base or {})}; axes=axes or {}
    if set(axes)-set(base): raise ValueError(f'Unknown axes: {set(axes)-set(base)}')
    return [{**base,**dict(zip(axes,values))} for values in product(*axes.values())]


def detailed_policies(seeds=(10,21,41), profile='detailed'):
    """Matched acquisition/ranking/budget main grid + controlled one-factor ablations.
    `full` additionally crosses alpha, epsilon, delta, bounds and caps in blocks.
    Avoids meaningless simple-mode delta sweeps and combinatorial duplicates.
    """
    if profile not in ('smoke','detailed','full'): raise ValueError('Unknown profile')
    policies=[]
    def add(block, **axes):
        base={**DEFAULT_POLICY,**block}
        policies.extend(policy_grid(base,{'seed':list(seeds),**axes}))
    budgets=[5,10,25,50,100] if profile!='smoke' else [5,15]
    for mode in ('simple','confidence'):
        add({'mode':mode}, acquisition=['ars','random_image','random_group','mass_uncertainty']+(['certificate'] if mode=='confidence' else []),budget=budgets,stopping=['early','fixed'] if profile!='smoke' else ['early'])
        if profile=='smoke': continue
        add({'mode':mode},alpha=[0.,.25,.5,.65,.75,1.],budget=[10,25,50])
        add({'mode':mode},epsilon=[0.,.01,.025,.05,.10,.20,1.],budget=[10,25,50])
        add({'mode':mode},candidate_cap=[1,5,10,20,50,None],budget=[25,50],cap_strategy=['random','smallest_reach'])
        add({'mode':mode},min_gain=[0.,.0025,.01,.025],min_queries=[0,5,10],budget=[25,50])
        if mode=='simple': add({'mode':mode},smoothing=[.25,.5,1.,2.,5.],budget=[10,25,50])
        else:
            add({'mode':mode},interval=['legacy_hoeffding','hoeffding','hypergeom','hypergeom_budget'],delta=[.01,.05,.10],budget=[10,25,50,100])
            add({'mode':mode},uncertainty=['width','posterior'],eligibility=['all','viable'],budget=[25,50])
        if profile=='full':
            add({'mode':mode},alpha=[0.,.5,1.],epsilon=[.01,.05,.10,.20],budget=[10,25,50,100],candidate_cap=[5,20,None])
    for seed in seeds:
        for method in ('random_candidate','smallest_reach','first_candidate'):
            policies.append({**DEFAULT_POLICY,'acquisition':method,'budget':0,'seed':seed})
    unique={stable_id(p):p for p in policies}
    return list(unique.values())


def cap_candidates(candidates,X,pred,desired,cap,strategy,seed):
    if cap is not None and (not isinstance(cap,int) or cap<1): raise ValueError('cap must be positive or None')
    if strategy not in ('random','smallest_reach','discovery'): raise ValueError('Unknown cap strategy')
    if cap is None or cap>=len(candidates): return list(candidates)
    if strategy=='random':
        ix=sorted(np.random.default_rng(seed).choice(len(candidates),cap,replace=False)); return [candidates[i] for i in ix]
    if strategy=='smallest_reach':
        return sorted(candidates,key=lambda c:(int(changed_mask(X,pred,desired,c['reason']).sum()),c['id']))[:cap]
    return candidates[:cap]


def simulate(X,pred,labels,candidates,desired,policy,original_indices=None):
    """One simulation; labels are not passed into ActiveReasonSelection."""
    options={**DEFAULT_POLICY,**policy}; method=options['acquisition']; started=time.perf_counter()
    if method in ('random_candidate','smallest_reach','first_candidate'):
        if method=='random_candidate': chosen=candidates[int(np.random.default_rng(options['seed']).integers(len(candidates)))];
        elif method=='smallest_reach': chosen=min(candidates,key=lambda c:(changed_mask(X,pred,desired,c['reason']).sum(),-len(c['reason']),c['id']))
        else: chosen=candidates[0]
        return dict(status='select',candidate_id=chosen['id'],reason='Forced zero-label baseline',query_count=0,certified=False,
                    groups=None,confidence_conflict=False,seconds=time.perf_counter()-started),[],[]
    for key in ('candidate_cap','cap_strategy','cap_seed'): options.pop(key)
    a=ActiveReasonSelection(X,pred,candidates,desired,pool_indices=original_indices,keep_history=False,**options)
    traces=[]
    def snapshot():
        t=a.ranking(); decision=a.decide(); best=t.iloc[0]
        feasible=t[(t.estimated_gain>a.min_gain)&(t.estimated_harm<=a.epsilon)]
        cert=t[t.certified]
        traces.append(dict(step=len(a.history),status=decision['status'],best_estimated_gain=float(best.estimated_gain),
                           max_lower_gain=float(t.lower_gain.max()),max_upper_gain=float(t.upper_gain.max()),
                           estimated_feasible=int(len(feasible)),certified_count=int(len(cert)),ruled_out_count=int(t.ruled_out.sum()),
                           mean_gain_width=float((t.upper_gain-t.lower_gain).mean()),mean_harm_width=float((t.upper_harm-t.lower_harm).mean()),
                           estimated_best_id=int(best.candidate_id),decision_id=decision['candidate_id']))
    snapshot()
    while (q:=a.next_query()) is not None:
        a.answer(int(labels[q['pool_row']]))
        snapshot()
    decision=a.decide(final=True); ranking=a.ranking(); chosen=ranking[ranking.candidate_id==decision['candidate_id']]
    selected=chosen.iloc[0].to_dict() if len(chosen) else {}
    return dict(**decision,query_count=len(a.history),certified=bool(selected.get('certified',False) and a.mode=='confidence'),
                groups=len(a.active_groups),confidence_conflict=a.confidence_conflict,seconds=time.perf_counter()-started,
                **{f'selected_{k}':v for k,v in selected.items() if k not in ('candidate_id','certified')}), traces,a.transcript()


def _outcomes(X,y,pred,desired,candidates):
    return {c['id']:evaluate_on_labels(X,y,pred,desired,c['reason']) for c in candidates}


def _oracle(outcomes,epsilon,min_gain,ids):
    available=[outcomes[i] for i in ids]
    # Fractions computed against the complete respective split, not changed rows.
    eligible=[r for r in available if r['accuracy_change']>min_gain+1e-12 and (r['reach']-r['accuracy_change'])/2<=epsilon+1e-12]
    return max([0.]+[r['accuracy_change'] for r in eligible]),len(eligible),max([r['accuracy_change'] for r in available],default=None)


def evaluate_session(result,policy,capped,full,pool_outcomes,test_outcomes,pool_n,test_n,baseline_accuracy):
    selected=result['candidate_id']; applied=result['status']=='select'
    row=dict(baseline_test_accuracy=baseline_accuracy)
    ids=[c['id'] for c in capped]; full_ids=[c['id'] for c in full]
    for name,outcomes,n in [('pool',pool_outcomes,pool_n),('test',test_outcomes,test_n)]:
        actual=outcomes[selected] if applied else dict(corrections=0,new_errors=0,changed=0,net_gain=0,accuracy_change=0.,reach=0.)
        row.update({f'{name}_{k}':v for k,v in actual.items()})
        harm=actual['new_errors']/n
        best,count,forced=_oracle(outcomes,policy['epsilon'],policy['min_gain'],ids)
        best_full,full_count,_=_oracle(outcomes,policy['epsilon'],policy['min_gain'],full_ids)
        feasible=actual['accuracy_change']>policy['min_gain']+1e-12 and harm<=policy['epsilon']+1e-12
        row.update({f'{name}_harm':harm,f'{name}_beneficial':bool(applied and actual['net_gain']>0),
                    f'{name}_harmful':bool(applied and actual['net_gain']<0),f'{name}_feasible':bool(applied and feasible),
                    f'{name}_harm_violation':bool(applied and harm>policy['epsilon']+1e-12),
                    f'{name}_oracle_gain':best,f'{name}_full_oracle_gain':best_full,f'{name}_forced_oracle_gain':forced,
                    f'{name}_feasible_candidates':count,f'{name}_full_feasible_candidates':full_count,
                    f'{name}_oracle_gap':best-actual['accuracy_change'],f'{name}_cap_gap':best_full-best,
                    f'{name}_missed_opportunity':bool(not applied and count>0),
                    f'{name}_false_certificate':bool(result['certified'] and not feasible),
                    f'{name}_false_rejection':bool(result['status']=='reject' and count>0)})
    row['revised_test_accuracy']=baseline_accuracy+row['test_accuracy_change']
    return row


def _connect(path):
    db=sqlite3.connect(path); db.execute('PRAGMA journal_mode=WAL')
    db.executescript('''CREATE TABLE IF NOT EXISTS cases (id TEXT PRIMARY KEY, payload TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS sessions (id TEXT PRIMARY KEY, case_id TEXT NOT NULL, payload TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS traces (session_id TEXT PRIMARY KEY, payload TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS candidates (case_id TEXT PRIMARY KEY, payload TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS models (id TEXT PRIMARY KEY, payload TEXT NOT NULL);''')
    return db


def _json(value):
    def convert(x):
        if isinstance(x,np.generic): return x.item()
        raise TypeError(type(x).__name__)
    return json.dumps(value,default=convert,allow_nan=False)


def run_benchmark(suite,out,*,policies,search=None,mistakes_per_model=12,feedback_seed=42,
                  model_ids=None,require_complete=False,store_traces=True):
    """Resume identical configurations; never silently mix configurations or assets.

    Errors and zero-mistake cases are retained separately from valid sessions.
    A failure is not counted as statistical abstention. Each feedback case is
    committed atomically, and all policies for that case share the same family.
    """
    suite,out=Path(suite),Path(out); out.mkdir(parents=True,exist_ok=True)
    model_table=pd.read_csv(suite/'models.csv'); model_table=model_table[model_table.status=='ok']
    if model_ids is not None: model_table=model_table[model_table.model_id.isin(model_ids)]
    if model_table.empty: raise ValueError('No matching prepared models')
    if mistakes_per_model<1 or not policies: raise ValueError('Need positive mistakes_per_model and policies')
    policies=list({stable_id({**DEFAULT_POLICY,**p}):{**DEFAULT_POLICY,**p} for p in policies}.values())
    search=dict(search or {})
    if search.get('backend','sdd') == 'sdd':
        try: import pysdd
        except ImportError as exc: raise ImportError('Install PySDD via pip install -e .; or explicitly select the bounded reference backend for smoke tests.') from exc
    config=dict(schema='ars_benchmark_v1',suite=str(suite.resolve()),suite_settings_sha256=file_hash(suite/'settings.json'),
                models={str(i):file_hash(suite/'assets'/str(i)/'manifest.json') for i in model_table.model_id},
                policies=policies,search=search,mistakes_per_model=mistakes_per_model,feedback_seed=feedback_seed,
                require_complete=require_complete,store_traces=store_traces)
    config=json.loads(json.dumps(config)); manifest=out/'settings.json'
    if manifest.exists() and json.loads(manifest.read_text())!=config: raise ValueError('Benchmark configuration differs; use a new output directory')
    write_json(manifest,config)
    db=_connect(out/'results.sqlite')
    try:
        for mid in model_table.model_id:
            mid=str(mid); started=time.perf_counter()
            try:
                data,model,meta=load_asset(suite,mid)
                pred=model.predict(data['val_features']).astype(np.uint8)
                reservoir=data['ars_feedback_indices']; query=data['ars_query_indices']
                mistakes=reservoir[pred[reservoir]!=data['val_labels'][reservoir]]
                # Random sample of mistakes, not ranked by candidate count or outcomes.
                selected=np.random.default_rng(feedback_seed).permutation(mistakes)[:mistakes_per_model]
                model_info=dict(**meta,available_mistakes=len(mistakes),sampled_mistakes=len(selected),benchmark_status='ok' if len(selected) else 'no_mistakes')
                db.execute('INSERT OR REPLACE INTO models VALUES (?,?)',(mid,_json(model_info))); db.commit()
                if not len(selected): continue
                if all(db.execute('SELECT 1 FROM cases WHERE id=?',(stable_id([mid,int(i)]),)).fetchone() for i in selected): continue
                generator=CandidateGenerator(model,data['feature_names'],**search)
                # Exact DNF matches model on all three observed feature splits; no labels consulted.
                from application_mnist.decision_tree.boolean_formula import tree_to_dnf,assert_equivalent
                dnf=tree_to_dnf(model,data['feature_names'])
                for split in ('train','val','test'): assert_equivalent(model,dnf,data[f'{split}_features'])
            except Exception as exc:
                db.execute('INSERT OR REPLACE INTO models VALUES (?,?)',(mid,_json(dict(model_id=mid,benchmark_status='error',message=repr(exc))))); db.commit(); print(mid,repr(exc),flush=True); continue
            X=data['val_features'][query]; pool_pred=pred[query]; oracle=data['val_labels'][query]
            for i in selected:
                i=int(i); case_id=stable_id([mid,i])
                if db.execute('SELECT 1 FROM cases WHERE id=?',(case_id,)).fetchone(): continue
                x=data['val_features'][i]; desired=int(data['val_labels'][i]); start=time.perf_counter()
                case=dict(case_id=case_id,model_id=mid,feedback_index=i,source_index=int(data['val_source_indices'][i]),desired=desired,
                          task=meta['task'],condition=meta['condition'],representation=meta['representation'],grid=meta['grid'],tree=meta['tree'],
                          data_seed=meta['data_seed'],pool_size=len(X))
                try:
                    full,info=generator.generate(x,desired); case.update(info,n_candidates=len(full),generation_seconds=time.perf_counter()-start)
                    if not full or (require_complete and not info['enumeration_complete']):
                        case['case_status']='no_candidates' if not full else 'incomplete_excluded'
                        with db: db.execute('INSERT INTO cases VALUES (?,?)',(case_id,_json(case)))
                        continue
                    pending=[]
                    for p in policies:
                        pid=stable_id(p); sid=stable_id([case_id,pid]); capped=cap_candidates(full,X,pool_pred,desired,p['candidate_cap'],p['cap_strategy'],p['cap_seed'])
                        try:
                            result,trace,transcript=simulate(X,pool_pred,oracle,capped,desired,p,query)
                            if result['status']=='select':
                                chosen=next(c for c in capped if c['id']==result['candidate_id'])
                                assert RevisedPredictor(model,desired,chosen['reason']).predict(x[None,:])[0]==desired
                            pending.append((sid,pid,p,capped,result,trace,transcript))
                        except Exception as exc:
                            pending.append((sid,pid,p,capped,dict(status='error',message=repr(exc)),[],[]))
                    # No policy calls after this point: reveal held-out evaluation labels.
                    testX,testY=data['test_features'],data['test_labels']; testpred=model.predict(testX)
                    pool_out=_outcomes(X,oracle,pool_pred,desired,full); test_out=_outcomes(testX,testY,testpred,desired,full)
                    baseline=float(np.mean(testpred==testY)); case['case_status']='ok'
                    with db:
                        db.execute('INSERT INTO cases VALUES (?,?)',(case_id,_json(case)))
                        db.execute('INSERT INTO candidates VALUES (?,?)',(case_id,_json([dict(**c,pool=pool_out[c['id']],test=test_out[c['id']]) for c in full])))
                        for sid,pid,p,capped,result,trace,transcript in pending:
                            row=dict(case,session_id=sid,policy_id=pid,**p,n_considered=len(capped),candidate_ids=[c['id'] for c in capped],
                                     family_complete=info['enumeration_complete'] and len(capped)==len(full),candidate_truncated=len(capped)<len(full))
                            row.update(result)
                            if result['status']!='error': row.update(evaluate_session(result,p,capped,full,pool_out,test_out,len(X),len(testX),baseline))
                            db.execute('INSERT INTO sessions VALUES (?,?,?)',(sid,case_id,_json(row)))
                            if store_traces: db.execute('INSERT INTO traces VALUES (?,?)',(sid,_json(dict(trajectory=trace,queries=transcript))))
                except Exception as exc:
                    case.update(case_status='error',message=repr(exc));
                    with db: db.execute('INSERT OR REPLACE INTO cases VALUES (?,?)',(case_id,_json(case)))
                print(f'{mid} feedback {i}: {case.get("case_status")} ({case.get("n_candidates",0)} candidates)',flush=True)
            print(f'Model {mid}: {time.perf_counter()-started:.1f}s',flush=True)
    finally: db.close()
    return out/'results.sqlite'


def read_results(out,table='sessions'):
    if table not in ('sessions','cases','models','candidates','traces'): raise ValueError('Unknown table')
    path=Path(out)/'results.sqlite'
    if not path.is_file(): raise FileNotFoundError(f'No benchmark database: {path}')
    with sqlite3.connect(path) as db:
        rows=db.execute(f'SELECT * FROM {table}').fetchall()
    if table in ('sessions','cases','models'): return pd.DataFrame([json.loads(r[-1]) for r in rows])
    if table=='candidates': return pd.DataFrame([dict(case_id=r[0],**c) for r in rows for c in json.loads(r[-1])])
    return pd.DataFrame([dict(session_id=r[0],**t) for r in rows for t in json.loads(r[-1])['trajectory']])
