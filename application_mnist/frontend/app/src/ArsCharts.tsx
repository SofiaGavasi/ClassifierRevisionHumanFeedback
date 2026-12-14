import { useEffect, useState } from 'react';
import { arsApi, type ExpertLabel, type Frame, type Group, type Policy, type PreviewPoint, type Rank } from './ars-api';

export const pct=(v:number)=>`${(100*v).toFixed(1)}%`;
export const pp=(v:number)=>`${v>0?'+':''}${(100*v).toFixed(2)} pp`;
const W=360,H=164,L=42,R=12,T=12,B=30;
const palette=['#4f89e8','#e6a14a','#1ba38c','#aa7bd4','#da7185','#7793a9'];
const sx=(v:number,min=0,max=1)=>L+(W-L-R)*(v-min)/(max-min||1);
const sy=(v:number,min=0,max=1)=>H-B-(H-B-T)*(v-min)/(max-min||1);
const path=(a:[number,number][])=>a.map(([x,y],i)=>`${i?'L':'M'}${x.toFixed(2)},${y===0?'0':Math.abs(y)<.01?y.toExponential(1):y.toFixed(2)}`).join(' ');
function Axes({lo=0,hi=1,xmax=1,xlabel,percent=true}:{lo?:number;hi?:number;xmax?:number;xlabel:string;percent?:boolean}){return <>
  {[0,.25,.5,.75,1].map(f=>{const y=lo+f*(hi-lo);return <g key={f}><line x1={L} x2={W-R} y1={sy(y,lo,hi)} y2={sy(y,lo,hi)} stroke="currentColor" opacity={y===0?.36:.12}/><text x={L-5} y={sy(y,lo,hi)+3} textAnchor="end">{percent?`${Math.round(y*100)}%`:y===0?'0':Math.abs(y)<.01?y.toExponential(1):y.toFixed(2)}</text></g>;})}
  {[0,.5,1].map(f=><text key={f} x={sx(f)} y={H-15} textAnchor="middle">{Number((f*xmax).toFixed(2))}</text>)}<text x={(L+W-R)/2} y={H-2} textAnchor="middle">{xlabel}</text></>}
export function AlphaChart({policy,groups}:{policy:Policy;groups?:Group[]}){
  const selected=(groups??[]).filter(g=>g.score!==null).sort((a,b)=> (b.score??0)-(a.score??0)).slice(0,5);
  const score=(g:Group,a:number)=>g.mass*g.uncertainty*(a*g.disagreement+(1-a)*g.relevance || (policy.acquisition==='legacy_ars'?0:1e-6*g.relevance));
  const max=Math.max(.000001,...selected.flatMap(g=>[score(g,0),score(g,1)]));
  return <div className="ars-chart"><div className="ars-chart-head"><strong>Disagreement weight α</strong><small>{selected.length?'Current group stats · score preview':'Acquisition factor'}</small></div><svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Effect of alpha on acquisition scores">
    <Axes xlabel={selected.length?'α':'Fraction of candidates affected'} hi={selected.length?max:1} percent={false}/>
    {selected.length?selected.map((g,i)=><g key={g.id}><path d={path([[sx(0),sy(score(g,0),0,max)],[sx(1),sy(score(g,1),0,max)]])} stroke={palette[i]} fill="none" strokeWidth="2"/><circle cx={sx(policy.alpha)} cy={sy(score(g,policy.alpha),0,max)} r="3" fill={palette[i]}/></g>):<><path d={path(Array.from({length:51},(_,i)=>{const x=i/50;return [sx(x),sy(4*x*(1-x))]}))} stroke={palette[0]} strokeDasharray="4 3" fill="none"/><path d={`M${sx(0)} ${sy(0)} L${sx(1)} ${sy(1)}`} stroke={palette[1]} strokeDasharray="4 3"/><path d={path(Array.from({length:51},(_,i)=>{const x=i/50;return [sx(x),sy(policy.alpha*4*x*(1-x)+(1-policy.alpha)*x)]}))} stroke={palette[2]} strokeWidth="2.5" fill="none"/></>}
    {selected.length>0&&<line x1={sx(policy.alpha)} x2={sx(policy.alpha)} y1={T} y2={H-B} stroke="currentColor" opacity=".4" strokeDasharray="3 3"/>}</svg>
    <div className="ars-legend">{selected.length?selected.map((g,i)=><span key={g.id}><i style={{background:palette[i]}}/>G{g.id}</span>):[['Disagreement',palette[0]],['Relevance',palette[1]],['Combined',palette[2]]].map(([label,color])=><span key={label}><i style={{background:color}}/>{label}</span>)}</div></div>;
}
export function BoundsPreview({policy,group,groups}:{policy:Policy;group?:Group;groups:number}){
  const [points,setPoints]=useState<PreviewPoint[]>([]),[error,setError]=useState(''),[rate,setRate]=useState(.8);
  const size=group?.size??100;
  useEffect(()=>{let active=true;setPoints([]);setError('');const t=setTimeout(()=>{arsApi.preview({size,groups:Math.max(1,groups),proportion:rate,budget:policy.budget,delta:policy.delta,interval:policy.interval}).then(r=>{if(active)setPoints(r.points)}).catch(e=>{if(active)setError(e.message)});},220);return()=>{active=false;clearTimeout(t)};},[size,groups,rate,policy.budget,policy.delta,policy.interval]);
  const max=Math.max(1,Math.min(size,policy.budget));
  return <div className="ars-chart"><div className="ars-chart-head"><strong>Confidence preview</strong><small>{size} images · {Math.max(1,groups)} groups · hypothetical labels</small></div><svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Hypothetical group confidence interval">
    <Axes xmax={max} xlabel="Queries in one group"/>{points.length>0&&<><path d={path([...points.map(p=>[sx(p.n,0,max),sy(p.upper)] as [number,number]),...points.slice().reverse().map(p=>[sx(p.n,0,max),sy(p.lower)] as [number,number])])+' Z'} fill={palette[0]} opacity=".18"/><path d={path(points.map(p=>[sx(p.n,0,max),sy(p.lower)]))} stroke={palette[0]} fill="none" strokeWidth="2"/><path d={path(points.map(p=>[sx(p.n,0,max),sy(p.upper)]))} stroke={palette[0]} fill="none" strokeWidth="2"/></>}<line x1={L} x2={W-R} y1={sy(.5)} y2={sy(.5)} stroke={palette[1]} strokeDasharray="4 3"/></svg><label className="ars-inline">Favorable labels <input type="range" min="0" max="1" step=".05" value={rate} onChange={e=>setRate(+e.target.value)}/><b>{pct(rate)}</b></label>{error&&<small className="err">{error}</small>}</div>;
}
export function Tradeoff({rows,policy,focus,onFocus}:{rows:Rank[];policy:Policy;focus:number|null;onFocus:(id:number)=>void}){
  const xmax=Math.max(.01,policy.epsilon,...rows.map(r=>r.upper_harm));const ymin=Math.min(-.01,...rows.map(r=>r.lower_gain)),ymax=Math.max(.01,policy.min_gain,...rows.map(r=>r.upper_gain));
  const X=(x:number)=>sx(x,0,xmax),Y=(y:number)=>sy(y,ymin,ymax);
  return <div className="ars-chart"><div className="ars-chart-head"><strong>Gain / harm</strong><small>Shaded: feasible thresholds · points: estimates</small></div><svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Candidate gain versus harm">
    <rect x={X(0)} y={Y(ymax)} width={X(policy.epsilon)-X(0)} height={Y(policy.min_gain)-Y(ymax)} fill="#1ba38c" opacity=".12"/>{[ymin,0,ymax].map((v,i)=><g key={i}><line x1={L} x2={W-R} y1={Y(v)} y2={Y(v)} stroke="currentColor" opacity=".18"/><text x={L-5} y={Y(v)+3} textAnchor="end">{(v*100).toFixed(1)}%</text></g>)}<line x1={X(policy.epsilon)} x2={X(policy.epsilon)} y1={T} y2={H-B} stroke={palette[1]} strokeDasharray="3 3"/>
    {rows.map(r=><g key={r.candidate_id} onClick={()=>onFocus(r.candidate_id)} style={{cursor:'pointer'}} role="button" tabIndex={0} aria-label={`Candidate ${r.candidate_id}`} onKeyDown={e=>{if(e.key==='Enter'||e.key===' ')onFocus(r.candidate_id)}}>{r.candidate_id===focus&&<><line x1={X(r.lower_harm)} x2={X(r.upper_harm)} y1={Y(r.estimated_gain)} y2={Y(r.estimated_gain)} stroke="currentColor"/><line x1={X(r.estimated_harm)} x2={X(r.estimated_harm)} y1={Y(r.lower_gain)} y2={Y(r.upper_gain)} stroke="currentColor"/></>}<circle cx={X(r.estimated_harm)} cy={Y(r.estimated_gain)} r={focus===r.candidate_id?5:3.3} fill={r.certified?'#1ba38c':r.ruled_out?'#da7185':palette[0]} stroke={focus===r.candidate_id?'currentColor':'none'}/><title>{`R${r.candidate_id+1}: ${pp(r.estimated_gain)}, harm ${pct(r.estimated_harm)}`}</title></g>)}<text x={L} y={H-15}>0%</text><text x={W-R} y={H-15} textAnchor="end">{pct(xmax)}</text><text x={W/2} y={H-2} textAnchor="middle">Harm</text></svg></div>;
}
// Use integer ticks and a step line: a rank changes only after a response.
function integerTicks(first:number,last:number,limit=6){
  if(last-first+1<=limit)return Array.from({length:last-first+1},(_,i)=>first+i);
  return [...new Set(Array.from({length:limit},(_,i)=>Math.round(first+(last-first)*i/(limit-1))))];
}
export function History({frames,focus,policy,onFocus}:{frames:Frame[];focus:number|null;policy:Policy;onFocus:(id:number)=>void}){
  const [metric,setMetric]=useState<'gain'|'harm'|'rank'>('gain');
  const snapshots=frames.filter(f=>f.phase==='reasons'||f.phase==='update');
  type Point={n:number;r:Rank;rank:number;answer:ExpertLabel|undefined};
  const byId=new Map<number,Point[]>();
  for(const f of snapshots)f.ranking.forEach((r,i)=>{
    const points=byId.get(r.candidate_id)??[];
    points.push({n:f.queries,r,rank:i+1,answer:f.query?.user_label});
    byId.set(r.candidate_id,points);
  });
  const series=Array.from(byId,([id,points])=>({id,points}));
  const selected=focus===null?undefined:byId.get(focus);
  const latest=selected?.[selected.length-1], total=series.length;
  const lastQuery=snapshots[snapshots.length-1]?.queries??0,max=Math.max(1,lastQuery);
  const lower=metric==='gain'?'lower_gain':'lower_harm',upper=metric==='gain'?'upper_gain':'upper_harm',estimate=metric==='gain'?'estimated_gain':'estimated_harm';
  const threshold=metric==='gain'?policy.min_gain:policy.epsilon;
  // Use the entire candidate family's bounds so selecting another curve never rescales the axes.
  const lo=Math.min(metric==='gain'?-.01:0,threshold,...series.map(s=>Math.min(...s.points.map(p=>p.r[lower]))));
  const hi=Math.max(.01,threshold,...series.map(s=>Math.max(...s.points.map(p=>p.r[upper]))));
  const xy=(p:Point,key:typeof lower|typeof upper|typeof estimate):[number,number]=>[sx(p.n,0,max),sy(p.r[key],lo,hi)];
  const rankY=(rank:number)=>total<=1?T:T+(H-B-T)*(rank-1)/(total-1);
  const Y=(p:Point)=>metric==='rank'?rankY(p.rank):sy(p.r[estimate],lo,hi);
  const linePath=(points:Point[])=>metric==='rank'?points.map((p,i)=>i?`H${sx(p.n,0,max)} V${Y(p)}`:`M${sx(p.n,0,max)} ${Y(p)}`).join(' '):path(points.map(p=>xy(p,estimate)));
  const change=latest&&selected?selected[0].rank-latest.rank:0;
  const ordered=[...series.filter(s=>s.id!==focus),...series.filter(s=>s.id===focus)];
  const describe=(id:number,p:Point)=>`R${id+1} · Query ${p.n}: ${metric==='rank'?`rank ${p.rank} of ${total}`:metric==='gain'?pp(p.r.estimated_gain):pct(p.r.estimated_harm)}${p.answer==='unsure'?' (unsure)':''}`;
  return <div className="ars-chart"><div className="ars-chart-head"><strong>Revision trajectory</strong><small>{total} revisions{focus!==null?` · R${focus+1} highlighted`:''}</small></div><div className="ars-metric-tabs">{(['gain','harm','rank'] as const).map(v=><button key={v} aria-pressed={metric===v} className={metric===v?'':'ghost'} onClick={()=>setMetric(v)}>{v}</button>)}</div>
    {metric==='rank'&&latest&&<div className="ars-rank-summary"><strong>#{latest.rank} <small>of {total}</small></strong><span className={change>0?'ok':change<0?'err':'muted'}>{change>0?`↑ ${change} places`:change<0?`↓ ${-change} places`:'No change'} <small>since start</small></span></div>}
    <svg viewBox={`0 0 ${W} ${H}`} role="group" aria-label={metric==='rank'?'Estimated-gain rank over queries, rank one is best':'Candidate trajectories over recorded queries'}>
      {metric==='rank'?integerTicks(1,Math.max(1,total)).map(v=><g key={v}><line x1={L} x2={W-R} y1={rankY(v)} y2={rankY(v)} stroke="currentColor" opacity={v===1?.4:.13}/><text x={L-5} y={rankY(v)+3} textAnchor="end">#{v}</text></g>):[0,.25,.5,.75,1].map(f=>{const y=lo+f*(hi-lo);return <g key={f}><line x1={L} x2={W-R} y1={sy(y,lo,hi)} y2={sy(y,lo,hi)} stroke="currentColor" opacity={y===0?.36:.12}/><text x={L-5} y={sy(y,lo,hi)+3} textAnchor="end">{(y*100).toFixed(1)}{metric==='gain'?' pp':'%'}</text></g>})}
      {integerTicks(0,lastQuery).map(v=><g key={v}><line x1={sx(v,0,max)} x2={sx(v,0,max)} y1={T} y2={H-B} stroke="currentColor" opacity=".07"/><text x={sx(v,0,max)} y={H-15} textAnchor="middle">{v}</text></g>)}
      <text x={(L+W-R)/2} y={H-2} textAnchor="middle">Queries (including unsure)</text>
      {metric!=='rank'&&<>{selected&&selected.length>0&&<path d={path([...selected.map(p=>xy(p,upper)),...selected.slice().reverse().map(p=>xy(p,lower))])+' Z'} fill={palette[0]} opacity=".14"/>}<line x1={L} x2={W-R} y1={sy(threshold,lo,hi)} y2={sy(threshold,lo,hi)} stroke={palette[1]} strokeDasharray="4 3"/></>}
      {ordered.map(({id,points})=>{const active=id===focus,color=active?palette[0]:'var(--muted)',end=points[points.length-1];return <g key={id} className={`ars-trajectory-series${active?' selected':''}`} data-candidate={id} role="button" tabIndex={0} aria-pressed={active} aria-label={`Highlight revision R${id+1}`} onClick={()=>onFocus(id)} onKeyDown={e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();onFocus(id)}}}>
        <title>{describe(id,end)}</title>
        <path d={linePath(points)} fill="none" stroke="transparent" strokeWidth="9" pointerEvents="stroke"/>
        <path className="ars-trajectory-line" d={linePath(points)} fill="none" stroke={color} strokeWidth={active?2.7:1.15} opacity={active?1:.42} strokeLinejoin="round" pointerEvents="none"/>
        {active?points.map(p=><circle key={p.n} cx={sx(p.n,0,max)} cy={Y(p)} r={p===end?4:2.7} fill={p.answer==='unsure'?'var(--bg)':color} stroke={color} strokeWidth="1.3"><title>{describe(id,p)}</title></circle>):<circle cx={sx(end.n,0,max)} cy={Y(end)} r="3" fill={color} opacity=".6"><title>{describe(id,end)}</title></circle>}
      </g>})}
    </svg>
    <div className="ars-legend ars-trajectory-legend"><span><i style={{background:'var(--muted)',opacity:.55}}/>Other revisions</span>{focus!==null&&<span><i style={{background:palette[0]}}/>R{focus+1}{metric!=='rank'?' + bounds':''}</span>}{metric!=='rank'&&<span><i style={{background:palette[1]}}/>Threshold</span>}{metric==='rank'&&<span>Rank 1 = best</span>}</div>
  </div>;
}

export function GroupMatrix({frame,focus,onFocus}:{frame:Frame;focus:number|null;onFocus:(id:number)=>void}){
  const ids=frame.ranking.slice(0,12).map(r=>r.candidate_id);
  if(focus!==null&&!ids.includes(focus)){if(ids.length===12)ids[11]=focus;else ids.push(focus)}
  const groups=[...frame.groups].sort((a,b)=>(b.score??-1)-(a.score??-1)||b.mass-a.mass).slice(0,10);
  const max=Math.max(.0000001,...groups.map(g=>g.score??0));
  if(!groups.length)return null;
  return <div className="ars-membership-visual"><div className="ars-chart-head"><strong>Membership & acquisition</strong><small>Top {groups.length} groups · {ids.length} displayed revisions</small></div><div className="ars-matrix-scroll"><table className="ars-matrix"><thead><tr><th>Group</th>{ids.map(id=><th key={id}><button className={focus===id?'':'ghost'} onClick={()=>onFocus(id)}>R{id+1}</button></th>)}<th>Mass</th><th>Score</th></tr></thead><tbody>{groups.map(g=><tr key={g.id} className={frame.query?.group_id===g.id?'current':''}><th>G{g.id}</th>{ids.map(id=><td key={id} title={`G${g.id} ${g.members.includes(id)?'affected':'unchanged'} by R${id+1}`}><i className={g.members.includes(id)?'on':'off'}/></td>)}<td>{pct(g.mass)}</td><td><div className="ars-scorebar"><span style={{width:`${100*(g.score??0)/max}%`}}/></div><small>{g.score===null?'—':g.score.toPrecision(3)}</small></td></tr>)}</tbody></table></div></div>;
}
