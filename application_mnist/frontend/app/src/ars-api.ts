import type { FeatureDefinition, Literal } from './types';

export type Run = {name:string; prepared:boolean; models:number};
export type Condition = {name:string; kind:string; task_kinds?:string[]; [key:string]:unknown};
export type Model = {id:string; task:string; grid:number; tree:string; representation:string; condition:string; trainAccuracy:number|null};
export type ExpertLabel = 0|1|'unsure';
export type Mistake = {index:number; pixels:number[]; booleanPixels:number[]; actual:number; predicted:number};
export type Mistakes = {total:number; offset:number; items:Mistake[]; poolSize:number; feedbackSize:number; labels:string[]; origin:string; grid:number; representation:string; accuracy:number|null};
export type Policy = {mode:string; acquisition:string; epsilon:number; delta:number; alpha:number; smoothing:number; min_queries:number; min_gain:number; budget:number; seed:number; interval:string; stopping:string; uncertainty:string; eligibility:string};
export type Search = {backend:string; max_models:number; max_reasons:number; max_queries_per_model:number; max_sdd_elements:number; reference_support:number; candidate_cap:number|null; cap_strategy:string; require_complete:boolean};
export const defaultPolicy:Policy = {mode:'simple',acquisition:'ars',epsilon:.1,delta:.05,alpha:.65,smoothing:1,min_queries:5,min_gain:0,budget:25,seed:10,interval:'hypergeom_budget',stopping:'early',uncertainty:'auto',eligibility:'auto'};
export const defaultSearch:Search = {backend:'sdd',max_models:48,max_reasons:100,max_queries_per_model:1000,max_sdd_elements:150000,reference_support:14,candidate_cap:null,cap_strategy:'random',require_complete:false};
export type Config = {run:string; model_id:string; mistake_index:number; policy:Policy; search:Search; expert:'simulated'|'human'};
export type Candidate = {id:number; source:Literal[]; kept:Literal[]; removed:Literal[]; sourceCount:number; fallback:boolean};
export type Feedback = Mistake & {features:number[]; booleanPixels:number[]; grid:number; threshold:number; representation:string; definitions:FeatureDefinition[]};
export type Meta = {config:Config; info:{enumeration_complete:boolean; family_complete:boolean; nearest_distance:number|null; nearest_models_seen:number; message:string; discovered:number; considered:number; source_count:number}; candidates:Candidate[]; labels:string[]; poolSize:number; feedback:Feedback};
export type Rank = {candidate_id:number; literal_count:number; reach:number; estimated_gain:number; estimated_harm:number; lower_gain:number; upper_gain:number; lower_harm:number; upper_harm:number; certified:boolean; ruled_out:boolean};
export type Group = {id:number; size:number; mass:number; members:number[]; yes:number; no:number; unsure:number; p:number; lower:number; upper:number; uncertainty:number; disagreement:number; relevance:number; score:number|null};
export type Query = {pool_row:number; original_index:number; group_id:number; group_mass:number; affected_ids:number[]; old_prediction:number; query_score:number; pixels:number[]; booleanPixels:number[]; user_label?:ExpertLabel; beneficial_if_changed?:boolean|null};
export type Frame = {step:number; phase:'reasons'|'groups'|'query'|'update'|'decision'; queries:number; unsure:number; ranking:Rank[]; groups:Group[]; query:Query|null; decision:{status:string; candidate_id:number|null; reason:string}|null; confidenceConflict:boolean};
export type EvaluationSplit = {size:number; baseline:number|null; revised:number|null; selected:{corrections:number; new_errors:number; changed:number; net_gain:number; accuracy_change:number|null; reach:number|null}|null};
export type Evaluation = {validation:EvaluationSplit; test:EvaluationSplit};
export type PreviewPoint = {n:number; p:number; lower:number; upper:number};

async function request<T>(route:string, body?:unknown, params?:Record<string,string|number>):Promise<T> {
  const query=new URLSearchParams(Object.entries(params??{}).map(([k,v])=>[k,String(v)]));
  const res=await fetch('/api/ars/'+route+(query.size?'?'+query.toString():''),body===undefined?undefined:{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
  if(!res.ok){let detail:unknown=`HTTP ${res.status}`;try{detail=(await res.json()).detail??detail;}catch{/* status */}throw new Error(typeof detail==='string'?detail:JSON.stringify(detail));}
  return res.json();
}
export const arsApi={
  catalog:()=>request<{runs:Run[];conditions:Condition[]}>('catalog'),
  models:(run:string)=>request<{models:Model[]}>('models',undefined,{run}),
  mistakes:(run:string,model_id:string,offset:number,limit:number)=>request<Mistakes>('mistakes',undefined,{run,model_id,offset,limit}),
  start:(cfg:Config)=>request<{id:string;meta:Meta;frame:Frame}>('sessions',cfg),
  next:(id:string,step:number,label?:ExpertLabel)=>request<Frame>(`sessions/${id}/next`,{step,...(label===undefined?{}:{label})}),
  evaluate:(id:string)=>request<Evaluation>(`sessions/${id}/evaluate`,{}),
  export:(id:string)=>request<Record<string,unknown>>(`sessions/${id}/export`),
  preview:(body:unknown)=>request<{points:PreviewPoint[]}>('preview',body),
  train:(body:unknown)=>request<{run:string;model_id:string}>('train',body),
};
