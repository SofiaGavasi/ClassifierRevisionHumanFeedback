"""Local ARS workbench. Uses the experiment pipeline, not a second revision algorithm.

A session is immutable in configuration. Back/forward on the client revisits recorded
frames; advancing the live frontier is guarded by its step number. Only the simulator
reads query labels, one at a time. Test labels are evaluated only after a terminal decision.
"""
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path
from threading import RLock
from uuid import uuid4
import json
import re
import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field
from typing import Literal

from application_mnist.active_reason_selection.selection import ActiveReasonSelection, evaluate_on_labels, finite_interval
from application_mnist.active_reason_selection.candidates import CandidateGenerator
from application_mnist.active_reason_selection.benchmark import cap_candidates
from application_mnist.active_reason_selection.integration import export_selected_revision
from application_mnist.active_reason_selection.loading import _load_original_tree, _same_metric
from application_mnist.data.pipeline import BinaryTask
from application_mnist.experiments.ars_suite import default_conditions, prepare_suite, load_asset, stable_id
from application_mnist.experiments import run_groups
from . import notebook_models

router = APIRouter(prefix='/api/ars')


def backend():
    # Deferred import: app includes this router, and tests override its OUTPUTS.
    from . import app
    return app


def clean(value):
    if isinstance(value, np.generic): return clean(value.item())
    if isinstance(value, np.ndarray): return clean(value.tolist())
    if isinstance(value, float) and not np.isfinite(value): return None
    if isinstance(value, dict): return {str(k): clean(v) for k,v in value.items()}
    if isinstance(value, (tuple,list)): return [clean(v) for v in value]
    return value


def folder(run):
    root = backend().OUTPUTS.resolve()
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', run):
        raise HTTPException(400, 'Invalid run name')
    p = (root/run).resolve()
    if p.parent != root or not p.is_dir(): raise HTTPException(404, 'Unknown run')
    return p


def is_prepared(p):
    try: return json.loads((p/'settings.json').read_text()).get('schema') == 'ars_suite_v1' and (p/'models.csv').is_file()
    except (OSError,ValueError): return False


def rows(run):
    p=folder(run)
    if is_prepared(p): return run_groups.read_rows(p,'models.csv')
    if run_groups.is_group(p): return run_groups.group_rows(p,'models.csv')
    if all((p/f).is_file() for f in run_groups.FILES): return run_groups.read_rows(p,'models.csv')
    raise HTTPException(404,'Not a saved experiment suite')


@router.get('/catalog')
def catalog():
    # Explicit catalog refresh also refreshes model assets; active sessions retain their own objects.
    load_model.cache_clear()
    root=backend().OUTPUTS
    runs=[]
    for p in sorted(root.iterdir()) if root.is_dir() else []:
        if not p.is_dir() or p.is_symlink(): continue
        try:
            if is_prepared(p) or (run_groups.is_group(p) and run_groups.members(p)) or all((p/f).is_file() for f in run_groups.FILES):
                count=sum(r.get('status')=='ok' for r in rows(p.name))
                if count: runs.append(dict(name=p.name,prepared=is_prepared(p),models=count))
        except (ValueError,OSError,HTTPException): continue
    runs.extend(dict(name=name,prepared=False,models=1) for name in notebook_models.bundles(backend().ROOT) if name not in {r['name'] for r in runs})
    return {'runs':runs,'conditions':default_conditions()}


@router.get('/models')
def models(run: str):
    bundle=notebook_models.bundles(backend().ROOT).get(run)
    if bundle is not None:
        info=json.loads((bundle/'model_info.json').read_text(encoding='utf-8'))
        return clean({'models':[dict(id='saved_tree',task=info['task'],grid=info['encoding']['grid_size'],tree=f"depth {info['settings'].get('max_depth')}",representation=info.get('representation',{}).get('mode','pixels'),condition='notebook model',trainAccuracy=(info.get('train_metrics') or {}).get('accuracy'))]})
    p=folder(run)
    result=[]
    for r in rows(run):
        if r.get('status')!='ok': continue
        member,_=run_groups.resolve_model(p,r['model_id'])
        cfg=json.loads((member/'settings.json').read_text())
        result.append(dict(id=r['model_id'],task=r.get('task'),grid=int(r['grid']),tree=r.get('tree'),
                           representation=r.get('representation') or cfg.get('representation','pixels'),
                           condition=r.get('condition') or r.get('member_run') or cfg.get('scenario','normal'),
                           trainAccuracy=float(r['train_accuracy']) if r.get('train_accuracy') else None))
    return clean({'models':result})


@lru_cache(maxsize=6)
def load_model(root, run, model_id):
    bundle=notebook_models.bundles(backend().ROOT).get(run)
    if bundle is not None:
        if model_id!='saved_tree': raise HTTPException(404,'Unknown notebook model')
        tree,data,_=notebook_models.load_bundle(backend().ROOT,bundle,verify_test=False)
        origin='Saved notebook model + dataset'
        feedback,pool=legacy_partition(data)
        return model_with_mistakes(data,tree,origin,feedback,pool)
    p=folder(run)
    row=next((r for r in rows(run) if r['model_id']==model_id and r['status']=='ok'),None)
    if row is None: raise HTTPException(404,'Unknown model')
    if is_prepared(p):
        data,tree,_=load_asset(p,model_id)
        origin='Verified saved assets'
        feedback=np.asarray(data['ars_feedback_indices'],dtype=int)
        pool=np.asarray(data['ars_query_indices'],dtype=int)
        if (len(np.unique(np.r_[feedback,pool])) != len(feedback)+len(pool) or
            np.any(np.r_[feedback,pool]<0) or np.any(np.r_[feedback,pool]>=len(data['val_labels']))):
            raise ValueError('Invalid saved feedback/query partition')
    else:
        member,original=run_groups.resolve_model(p,model_id)
        cfg=json.loads((member/'settings.json').read_text())
        # Same reconstruction as the ARS notebook (including balance settings).
        data,tree,origin=_load_original_tree(member,cfg,{**row,'model_id':original},backend().ROOT)
        for metric, actual in [('train_accuracy',np.mean(tree.predict(data['train_features'])==data['train_labels'])),('val_accuracy',np.mean(tree.predict(data['val_features'])==data['val_labels'])),('actual_depth',tree.get_depth()),('leaves',tree.get_n_leaves())]:
            if row.get(metric) not in ('',None): _same_metric(float(row[metric]),actual,metric,original)
        # Split *before* inspecting mistakes. Legacy runs have no dedicated reservoir.
        feedback,pool=legacy_partition(data)
    return model_with_mistakes(data,tree,origin,feedback,pool)


def legacy_partition(data):
    order=np.random.default_rng(901).permutation(len(data['val_labels']))
    n=max(1,min(len(order)-1,round(.25*len(order))))
    return np.sort(order[:n]),np.sort(order[n:])


def model_with_mistakes(data,tree,origin,feedback,pool):
    if not len(pool): raise ValueError('No disjoint query pool available')
    pred=tree.predict(data['val_features']).astype(int)
    mistakes=feedback[pred[feedback]!=data['val_labels'][feedback]]
    return data,tree,origin,feedback,pool,pred,mistakes


def get_model(run,mid):
    return load_model(str(backend().OUTPUTS.resolve()),run,mid)


def image(data,i): return backend().pixels(data['val_images'][i])
def names(data): return [backend().label_name(data,c) for c in (0,1)]


@router.get('/mistakes')
def mistakes(run:str,model_id:str,offset:int=Query(0,ge=0),limit:int=Query(24,ge=1,le=96)):
    try:
        data,tree,origin,feedback,pool,pred,wrong=get_model(run,model_id)
        def item(i): return dict(index=int(i),pixels=image(data,i),booleanPixels=backend().boolean_grid(data,'val',i),actual=int(data['val_labels'][i]),predicted=int(pred[i]))
        return {'total':len(wrong),'offset':offset,'items':[item(i) for i in wrong[offset:offset+limit]],
                'poolSize':len(pool),'feedbackSize':len(feedback),'labels':names(data),'origin':origin,
                'grid':int(data['metadata']['feature_spec']['grid_size']),'representation':backend().representation(data),
                'accuracy':float(np.mean(pred[feedback]==data['val_labels'][feedback])) if len(feedback) else None}
    except HTTPException: raise
    except Exception as e: raise HTTPException(400,str(e)) from e


class Search(BaseModel):
    backend: Literal['sdd','reference']='sdd'
    max_models:int=Field(48,ge=1,le=1000)
    max_reasons:int=Field(100,ge=1,le=1000)
    max_queries_per_model:int=Field(1000,ge=1,le=20000)
    max_sdd_elements:int=Field(150000,ge=1,le=1000000)
    reference_support:int=Field(14,ge=1,le=18)
    candidate_cap:int|None=Field(None,ge=1,le=1000)
    cap_strategy:Literal['random','smallest_reach','discovery']='random'
    require_complete:bool=False

class Policy(BaseModel):
    mode:Literal['simple','confidence']='simple'
    acquisition:Literal['ars','legacy_ars','random_image','random_group','mass_uncertainty','certificate']='ars'
    epsilon:float=Field(.1,ge=0,le=1)
    delta:float=Field(.05,gt=0,lt=1)
    alpha:float=Field(.65,ge=0,le=1)
    smoothing:float=Field(1,gt=0,le=100)
    min_queries:int=Field(5,ge=0,le=500)
    min_gain:float=Field(0,ge=0,le=1)
    budget:int=Field(25,ge=0,le=500)
    seed:int=Field(41,ge=0,le=2**32-1)
    interval:Literal['hypergeom_budget','hypergeom','hoeffding','legacy_hoeffding']='hypergeom_budget'
    stopping:Literal['early','fixed']='early'
    uncertainty:Literal['auto','posterior','width']='auto'
    eligibility:Literal['auto','all','viable']='auto'

class Start(BaseModel):
    run:str
    model_id:str
    mistake_index:int=Field(ge=0)
    search:Search=Field(default_factory=Search)
    policy:Policy=Field(default_factory=Policy)
    expert:Literal['simulated','human']='simulated'

class Advance(BaseModel):
    step:int=Field(ge=0)
    label:Literal[0,1,'unsure']|None=None


class Session:
    def __init__(self, request):
        self.request=request; self.lock=RLock(); self.step=0; self.last=None
        self.data,self.tree,self.origin,_,self.pool,pred,wrong=get_model(request.run,request.model_id)
        i=request.mistake_index
        if i not in wrong: raise ValueError('Select a misclassified feedback-reservoir image')
        self.desired=int(self.data['val_labels'][i]); self.pred=pred
        x=self.data['val_features'][i]
        opts=request.search.model_dump(); cap=opts.pop('candidate_cap'); strategy=opts.pop('cap_strategy'); require=opts.pop('require_complete')
        gen=CandidateGenerator(self.tree,self.data['feature_names'],**opts)
        candidates,self.info=gen.generate(x,self.desired)
        self.info['discovered']=len(candidates)
        if not candidates or (require and not self.info['enumeration_complete']): raise ValueError(f'No eligible candidates: {self.info}')
        X=self.data['val_features'][self.pool]
        self.candidates=cap_candidates(candidates,X,pred[self.pool],self.desired,cap,strategy,request.policy.seed)
        self.info['considered']=len(self.candidates); self.info['family_complete']=self.info['enumeration_complete'] and len(candidates)==len(self.candidates)
        self.ars=ActiveReasonSelection(X,pred[self.pool],self.candidates,self.desired,pool_indices=self.pool,keep_history=False,**request.policy.model_dump())
        self.phase='reasons'; self.event=None

    def metadata(self):
        b=backend(); d=self.data; i=self.request.mistake_index; defs=b.feature_definitions(d)
        cs=[dict(id=c['id'],source=b.describe_term(c['source_reason'],d,defs),kept=b.describe_term(c['reason'],d,defs),removed=b.describe_term(c['removed_literals'],d,defs),sourceCount=c.get('source_count',1),fallback=c.get('fallback',False)) for c in self.candidates]
        return clean(dict(config=self.request.model_dump(),info=self.info,candidates=cs,labels=names(d),poolSize=len(self.pool),
            feedback=dict(index=i,pixels=image(d,i),features=d['val_features'][i],booleanPixels=b.boolean_grid(d,'val',i),
            grid=d['metadata']['feature_spec']['grid_size'],threshold=d['metadata']['feature_spec']['threshold'],representation=b.representation(d),definitions=defs,actual=self.desired,predicted=int(self.pred[i]))))

    def frame(self):
        a=self.ars; decision=a.decide(); scores={g['id']:score for score,g in a._query_scores()} if decision['status']=='continue' else {}
        table=a.ranking(); use_viable=a.eligibility=='viable' or (a.eligibility=='auto' and (a.mode=='confidence' or a.acquisition=='legacy_ars'))
        eligible=set(table.loc[~table.ruled_out,'candidate_id']) if use_viable else set(a.ids)
        eligible=eligible or set(a.ids); k=len(eligible)
        groups=[]
        for g in a.active_groups:
            n=a._sample_count(g); members=[a.ids[j] for j in g['members']]; m=len(eligible.intersection(members)); p=a._posterior(g); lo,hi=a._interval(g)
            u=(hi-lo) if a.acquisition!='legacy_ars' and (a.uncertainty=='width' or (a.uncertainty=='auto' and a.mode=='confidence')) else np.sqrt(p*(1-p)/(n+1))
            groups.append(dict(id=g['id'],size=len(g['indices']),mass=g['weight'],members=members,yes=g['yes'],no=g['no'],unsure=g['unsure'],p=p,lower=lo,upper=hi,uncertainty=u,disagreement=4*m*(k-m)/(k*k),relevance=m/k,score=scores.get(g['id'])))
        q=a.pending if self.phase=='query' else self.event if self.phase=='update' else None
        query=None
        if q is not None:
            query={**q,'pixels':image(self.data,q['original_index']), 'booleanPixels':backend().boolean_grid(self.data,'val',q['original_index'])}
        return clean(dict(step=self.step,phase=self.phase,queries=len(a.history),unsure=sum(g['unsure'] for g in a.active_groups),ranking=table.to_dict('records'),groups=groups,query=query,decision=decision if self.phase=='decision' else None,confidenceConflict=a.confidence_conflict))

    def advance(self,req):
        with self.lock:
            if req.step != self.step: raise HTTPException(409,'Session frontier changed; restart or reload session')
            if self.phase=='decision': raise HTTPException(409,'Session has ended')
            if self.phase=='query':
                if self.request.expert=='human' and req.label is None: raise ValueError('Choose an expert label')
                if self.request.expert=='simulated' and req.label is not None: raise ValueError('Simulator supplies the label')
                label=int(self.data['val_labels'][self.ars.pending['original_index']]) if self.request.expert=='simulated' else req.label
                event=self.ars.answer(label); self.event={k:v for k,v in event.items() if k not in ('before','after')}; self.phase='update'
            else:
                if req.label is not None: raise ValueError('No pending query')
                if self.phase=='reasons': self.phase='groups'
                elif self.ars.decide()['status']!='continue': self.phase='decision'
                else:
                    if self.ars.next_query() is None: raise RuntimeError('No query available')
                    self.phase='query'
            self.step+=1; self.last=self.frame(); return self.last

    def evaluate(self):
        with self.lock:
            if self.phase!='decision': raise HTTPException(409,'Finish session before evaluating held-out labels')
            result=self.ars.decide()
            chosen=result['candidate_id']
            candidate=next((c for c in self.candidates if c['id']==chosen),None) if result['status']=='select' else None

            def split_metrics(split):
                X=self.data[f'{split}_features']; y=self.data[f'{split}_labels']
                pred=self.pred if split=='val' else self.tree.predict(X)
                baseline=float(np.mean(pred==y)) if len(y) else None
                metrics=evaluate_on_labels(X,y,pred,self.desired,candidate['reason']) if candidate is not None else None
                revised=baseline+(metrics['accuracy_change'] if metrics else 0) if baseline is not None else None
                return dict(size=len(y),baseline=baseline,revised=revised,selected=metrics)

            # Full validation, not only the query pool or feedback reservoir.
            validation=split_metrics('val'); test=split_metrics('test')
            # Keep the original test-only response fields for older clients.
            return clean(dict(validation=validation,test=test,testSize=test['size'],baseline=test['baseline'],revised=test['revised'],selected=test['selected']))


sessions=OrderedDict(); sessions_lock=RLock()


def session(sid):
    with sessions_lock:
        if sid not in sessions: raise HTTPException(404,'Session expired; start again')
        sessions.move_to_end(sid); return sessions[sid]

@router.post('/sessions')
def start(req:Start):
    try:
        if req.policy.min_queries>req.policy.budget: raise ValueError('Minimum queries cannot exceed budget')
        s=Session(req); sid=uuid4().hex; meta=s.metadata(); frame=s.frame()
        with sessions_lock:
            sessions[sid]=s
            while len(sessions)>8: sessions.popitem(last=False)
        return dict(id=sid,meta=meta,frame=frame)
    except HTTPException: raise
    except Exception as e: raise HTTPException(400,f'{type(e).__name__}: {e}') from e

@router.post('/sessions/{sid}/next')
def advance(sid:str,req:Advance):
    try: return session(sid).advance(req)
    except HTTPException: raise
    except Exception as e: raise HTTPException(400,str(e)) from e

@router.get('/sessions/{sid}/current')
def current(sid:str):
    s=session(sid)
    with s.lock: return s.frame()

@router.post('/sessions/{sid}/evaluate')
def evaluate(sid:str): return session(sid).evaluate()

@router.get('/sessions/{sid}/export')
def export(sid:str):
    import tempfile
    s=session(sid)
    with s.lock:
        decision=s.ars.decide()
        if s.phase!='decision' or decision['status']!='select': raise HTTPException(409,'No selected revision')
        example=dict(candidates=s.candidates,model=s.tree,data=s.data,feedback_y=s.desired,run_dir=Path(s.request.run),model_id=s.request.model_id,feedback_split='val',feedback_index=s.request.mistake_index,enumeration_complete=s.info['enumeration_complete'],family_complete=s.info['family_complete'])
        with tempfile.TemporaryDirectory() as tmp:
            path=export_selected_revision(example,decision['candidate_id'],Path(tmp)/'revision.json'); payload=json.loads(path.read_text())
        payload['ars_session']=dict(config=s.request.model_dump(),decision=decision,transcript=s.ars.transcript())
        return clean(payload)


class Preview(BaseModel):
    size:int=Field(100,ge=1,le=100000)
    groups:int=Field(10,ge=1,le=100000)
    proportion:float=Field(.8,ge=0,le=1)
    budget:int=Field(25,ge=0,le=500)
    delta:float=Field(.05,gt=0,lt=1)
    interval:Literal['hypergeom_budget','hypergeom','hoeffding','legacy_hoeffding']='hypergeom_budget'

@router.post('/preview')
def preview(req:Preview):
    # Hypothetical prefix estimates, not actual observed data or a nested sequence.
    end=min(req.size,req.budget); points=[]
    for n in sorted(set(np.linspace(0,end,min(41,end+1),dtype=int))):
        n=int(n); y=round(n*req.proportion)
        lo,hi=finite_interval(req.size,n,y,req.groups,req.delta,req.budget,req.interval)
        points.append(dict(n=n,p=y/n if n else .5,lower=lo,upper=hi))
    return {'points':points}


class Train(BaseModel):
    task:Literal['pair','digit','parity']='pair'
    positive_digit:int=Field(3,ge=0,le=9)
    negative_digit:int=Field(8,ge=0,le=9)
    positive_parity:Literal['odd','even']='odd'
    digits:list[int]|None=None
    grid:Literal[4,7,14,28]=7
    threshold:float=Field(.2,ge=0,le=1)
    representation:Literal['pixels','concepts','hybrid']='pixels'
    condition:str='normal'
    condition_overrides:dict=Field(default_factory=dict)
    max_depth:int|None=Field(5,ge=1,le=30)
    min_samples_leaf:int=Field(5,ge=1,le=1000)
    ccp_alpha:float=Field(0,ge=0,le=1)
    criterion:Literal['gini','entropy']='gini'
    seed:int=Field(10,ge=0,le=2**32-1000)
    train_limit:int=Field(3000,ge=100,le=60000)
    test_limit:int=Field(800,ge=20,le=10000)
    val_fraction:float=Field(.3,gt=0,lt=1)
    feedback_fraction:float=Field(.25,gt=0,lt=1)
    max_patterns:int=Field(16,ge=1,le=100)
    min_literals:int=Field(3,ge=1,le=30)
    max_literals:int=Field(7,ge=1,le=30)
    max_candidates:int=Field(12000,ge=1,le=100000)
    beam_width:int=Field(250,ge=1,le=3000)
    min_support:float=Field(.12,gt=0,le=1)
    concept_overrides:dict=Field(default_factory=dict)

train_lock=RLock()

@router.post('/train')
def train(req:Train):
    return train_into(req, backend().OUTPUTS)

def train_into(req:Train, output):
    """Train into an explicitly chosen private or persistent output root."""
    try:
        task=BinaryTask(kind=req.task,positive_digit=req.positive_digit if req.task!='parity' else None,negative_digit=req.negative_digit if req.task=='pair' else None,positive_parity=req.positive_parity,digits=tuple(req.digits) if req.digits is not None else None)
        condition=next((c for c in default_conditions() if c['name']==req.condition),None)
        if condition is None: raise ValueError('Unknown condition')
        if {'name','kind','task_kinds'}.intersection(req.condition_overrides): raise ValueError('Cannot override condition identity')
        condition={**condition,**req.condition_overrides}
        if condition.get('task_kinds') and req.task not in condition['task_kinds']: raise ValueError('Condition not applicable to task')
        if req.min_literals>req.max_literals: raise ValueError('Minimum literals exceed maximum')
        if condition['kind']=='shortcut' and req.grid not in (7,14): raise ValueError('Shortcut conditions require grid 7 or 14')
        if 'grid_size' in req.concept_overrides: raise ValueError('Concept grid must match model grid')
        cfg=req.model_dump(); concept={**{k:cfg[k] for k in ('max_patterns','min_literals','max_literals','max_candidates','beam_width','min_support')},**req.concept_overrides}; name='ars_frontend_'+stable_id(cfg)
        with train_lock:
            out=output/name
            table=prepare_suite(backend().raw_mnist(),out,tasks=[task],grids=[req.grid],scenarios=[condition],representations=[req.representation],trees=[dict(name='custom',max_depth=req.max_depth,min_samples_leaf=req.min_samples_leaf,ccp_alpha=req.ccp_alpha,criterion=req.criterion,seed=req.seed)],seeds=[req.seed],threshold=req.threshold,train_limit=req.train_limit,test_limit=req.test_limit,val_fraction=req.val_fraction,feedback_fraction=req.feedback_fraction,concept_settings=concept)
            ok=table[table.status=='ok']
            if ok.empty: raise ValueError('; '.join(table.message.astype(str)))
        return {'run':name,'model_id':str(ok.iloc[0].model_id)}
    except HTTPException: raise
    except Exception as e: raise HTTPException(400,f'{type(e).__name__}: {e}') from e
