import { useEffect, useState } from 'react';
import { TrainModel } from './ArsPage';
import { arsApi, type Condition } from './ars-api';
import './revision-training.css';

type Dictionary = {path:string; name:string; count:number; task:string; grid:number; threshold:number; method:string};
type Source = {path:string; task:string; condition:string; grid:number; threshold:number; train:number; validation:number; test:number};
export type Result = {run:string; model_id:string};
export async function revisionTrainingRequest<T>(route:string, body?:unknown):Promise<T> {
  const res = await fetch('/api/revision-training/'+route, body===undefined?undefined:{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
  if (!res.ok) {
    let detail:unknown = `HTTP ${res.status}`;
    try {detail=(await res.json()).detail??detail;} catch { /* use status */ }
    throw new Error(typeof detail==='string'?detail:JSON.stringify(detail));
  }
  return res.json();
}
const defaults = {representation:'concepts',max_depth:5 as number|null,min_samples_leaf:5,ccp_alpha:0,criterion:'gini',seed:10,feedback_fraction:.25};

export default function RevisionTraining({onTrained,onClose}:{onTrained:(v:Result)=>Promise<void>;onClose:()=>void}) {
  const [mode,setMode]=useState<'new'|'dictionary'>('dictionary');
  const [conditions,setConditions]=useState<Condition[]>([]),[dictionaries,setDictionaries]=useState<Dictionary[]>([]);
  const [dictionary,setDictionary]=useState(''),[sources,setSources]=useState<Source[]>([]),[dataset,setDataset]=useState('');
  const [form,setForm]=useState(defaults),[loading,setLoading]=useState(false),[finding,setFinding]=useState(false),[busy,setBusy]=useState(false),[error,setError]=useState(''),[refresh,setRefresh]=useState(0);
  const chosen=dictionaries.find(d=>d.path===dictionary),source=sources.find(s=>s.path===dataset);
  const put=<K extends keyof typeof form>(k:K,v:(typeof form)[K])=>setForm(f=>({...f,[k]:v}));
  useEffect(()=>{
    let active=true;setLoading(true);setError('');
    Promise.all([arsApi.catalog(),revisionTrainingRequest<{dictionaries:Dictionary[]}>('dictionaries')]).then(([catalog,dicts])=>{
      if(!active)return;setConditions(catalog.conditions);setDictionaries(dicts.dictionaries);
      setDictionary(d=>dicts.dictionaries.some(v=>v.path===d)?d:dicts.dictionaries[0]?.path??'');
      if(!dicts.dictionaries.length)setMode('new');
    }).catch(e=>{if(active)setError(e.message)}).finally(()=>{if(active)setLoading(false)});
    return()=>{active=false};
  },[refresh]);
  useEffect(()=>{
    let active=true;setSources([]);setDataset('');setFinding(false);
    if(!dictionary||mode!=='dictionary')return;
    setFinding(true);setError('');
    revisionTrainingRequest<{sources:Source[]}>('sources',{dictionary}).then(v=>{
      if(!active)return;setSources(v.sources);setDataset(v.sources[0]?.path??'');
    }).catch(e=>{if(active)setError(e.message)}).finally(()=>{if(active)setFinding(false)});
    return()=>{active=false};
  },[dictionary,mode,refresh]);
  async function train(work:()=>Promise<Result>){
    setBusy(true);setError('');try{await onTrained(await work());}catch(e){setError((e as Error).message)}finally{setBusy(false)}
  }
  return <section className="panel revision-training">
    <div className="ars-panel-heading"><h2>Train a classifier for revision</h2><div className="row"><button type="button" className="ghost" onClick={()=>setRefresh(r=>r+1)} disabled={busy||loading}>Refresh dictionaries</button><button type="button" className="ghost" onClick={onClose} disabled={busy}>Close</button></div></div>
    <div className="ars-tabs rev-train-tabs" role="group" aria-label="Training source"><button type="button" className={mode==='new'?'':'ghost'} disabled={busy} onClick={()=>{setMode('new');setError('')}}>New dataset</button><button type="button" className={mode==='dictionary'?'':'ghost'} disabled={busy} onClick={()=>{setMode('dictionary');setError('')}}>Existing dictionary</button></div>
    {loading?<p className="muted" role="status">Loading training options...</p>:mode==='new'?<TrainModel conditions={conditions} busy={busy} submitLabel="Train preview" onTrain={body=>void train(()=>revisionTrainingRequest<Result>('preview-new',body))}/>:<form onSubmit={e=>{e.preventDefault();if(source&&!busy&&!finding)void train(()=>revisionTrainingRequest<Result>('preview-dictionary',{...form,dictionary,dataset}));}}>
      <fieldset disabled={busy}>
        <label className="ars-field">Concept dictionary<select value={dictionary} onChange={e=>setDictionary(e.target.value)} required>{!dictionaries.length&&<option value="">No saved dictionaries</option>}{dictionaries.map(d=><option key={d.path} value={d.path}>{d.name} · {d.task} · {d.grid}×{d.grid} · {d.count} concepts</option>)}</select></label>
        {chosen&&<div className="rev-train-details"><span>{chosen.count} concepts</span><span>{chosen.method}</span><span>{chosen.grid}×{chosen.grid}, threshold {chosen.threshold}</span><small title={chosen.path}>{chosen.path}</small></div>}
        {!dictionaries.length&&<p className="muted">Save or discover a dictionary in <a href="/concepts">Concepts</a>, then refresh.</p>}
        {finding?<p className="muted" role="status">Finding compatible saved datasets...</p>:chosen&&<><label className="ars-field">Matching dataset<select value={dataset} onChange={e=>setDataset(e.target.value)} required disabled={!sources.length}>{!sources.length&&<option value="">No matching dataset</option>}{sources.map(s=><option key={s.path} value={s.path}>{s.condition} · {s.task} · {s.path}</option>)}</select></label>{!sources.length&&<p className="notice">The original training split for this dictionary is not available. Save its matching dataset in the Concepts workbench or restore the prepared NPZ file.</p>}{source&&<div className="rev-train-details"><span>{source.condition}</span><span>Train {source.train}</span><span>Validation {source.validation}</span><span>Test {source.test}</span></div>}</>}
       
        <div className="ars-form-grid">
          <label className="ars-field">Representation<select value={form.representation} onChange={e=>put('representation',e.target.value)}><option value="concepts">Concepts only</option><option value="hybrid">Pixels + concepts</option></select></label>
          <label className="ars-field">Max tree depth<input type="number" min="1" max="30" placeholder="Unlimited" value={form.max_depth??''} onChange={e=>put('max_depth',e.target.value===''?null:+e.target.value)}/></label>
          <label className="ars-field">Min leaf size<input type="number" min="1" max="1000" required value={form.min_samples_leaf} onChange={e=>put('min_samples_leaf',+e.target.value)}/></label>
          <label className="ars-field">Pruning α<input type="number" min="0" max="1" step="any" required value={form.ccp_alpha} onChange={e=>put('ccp_alpha',+e.target.value)}/></label>
          <label className="ars-field">Criterion<select value={form.criterion} onChange={e=>put('criterion',e.target.value)}><option value="gini">Gini</option><option value="entropy">Entropy</option></select></label>
          <label className="ars-field">Tree / feedback seed<input type="number" min="0" max="4294966296" required value={form.seed} onChange={e=>put('seed',+e.target.value)}/></label>
          <label className="ars-field">Feedback fraction of validation<input type="number" min="0.01" max="0.99" step="any" required value={form.feedback_fraction} onChange={e=>put('feedback_fraction',+e.target.value)}/></label>
        </div>
        <button type="submit" disabled={busy||finding||!source}>Train preview</button>
      </fieldset>
    </form>}
    {busy&&<p className="muted" role="status">Training classifier preview...</p>}
    {error&&<p className="err" role="alert">{error}</p>}
  </section>;
}
