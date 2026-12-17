import { useState } from 'react';
import type { Example, Literal, FeatureDefinition, ConceptAtlas } from './types';

// Draw the actual Boolean input, with each detector's template overlaid separately.
export function ConceptReason({example, terms, removed = []}: {example: Example; terms: Literal[]; removed?: Literal[]}) {
  const grid = example.grid;
  return <div className="concept-reason">{terms.length === 0 && <p>No conditions (always true).</p>}
    {terms.map(l => {
      const f = example.definitions[l.index];
      const cells = new Map(f.cells);
      const dropped = removed.some(r => r.index === l.index);
      const actual = Boolean(example.features[l.index]);
      return <div className="concept-card" key={l.index}>
        <svg viewBox={`0 0 ${grid} ${grid}`} role="img" aria-label={`${f.name} template on Boolean image`}>
          {example.booleanPixels.map((v, i) => <rect key={i} x={i % grid} y={Math.floor(i / grid)} width={1} height={1} fill={v ? '#fff' : '#111'} stroke="#777" strokeWidth={0.025}/>)}
          {[...cells].map(([i,v]) => <rect key={i} x={i % grid + .06} y={Math.floor(i/grid)+.06} width={.88} height={.88} fill={v ? '#2684df' : '#ed8936'} fillOpacity={.38} stroke={dropped ? '#ed8936' : v ? '#2684df' : '#ed8936'} strokeWidth={.12} strokeDasharray={l.requiresInk ? undefined : '.18 .12'}/>)}
        </svg>
        <strong>{f.name}{dropped ? ' · removed' : ''}</strong>
        <span>Requires {f.kind === 'concept' ? (l.requiresInk ? 'active' : 'inactive') : (l.requiresInk ? 'ink' : 'blank')}; actual {Number(actual)}</span>
        <span>{actual === l.requiresInk ? 'Agrees' : 'Disagrees'} · {f.maxMismatches} allowed mismatches</span>
      </div>;
    })}
  </div>;
}

function EvidenceMap({grid, values, onCell, focused}: {grid:number; values:number[]; onCell:(i:number)=>void; focused:number|null}) {
  return <div className="atlas-map" style={{gridTemplateColumns:`repeat(${grid},1fr)`}}>
    {values.map((v,i)=><button key={i} className={`atlas-cell ${focused===i?'focus':''}`}
      style={{background:`rgb(${Math.round(244-220*v)},${Math.round(245-188*v)},${Math.round(247-113*v)})`}}
      title={`Cell (${Math.floor(i/grid)},${i%grid}): ${(100*v).toFixed(1)}%`}
      aria-label={`Cell ${i}: ${(100*v).toFixed(1)} percent`} onClick={()=>onCell(i)}/>)}
  </div>;
}

function Template({grid, cells, active}: {grid:number; cells:[number,boolean][]; active:boolean}) {
  return <svg viewBox={`0 0 ${grid} ${grid}`} role="img" aria-label="Feature template">
    {Array.from({length:grid*grid},(_,i)=><rect key={i} x={i%grid} y={Math.floor(i/grid)} width={1} height={1} fill="#20252c" stroke="#69717d" strokeWidth={.035}/>)}
    {cells.map(([i,v])=><rect key={i} x={i%grid+.07} y={Math.floor(i/grid)+.07} width={.86} height={.86}
      fill={v?'#2684df':'#ed8936'} fillOpacity={active ? .85 : .32} stroke={v?'#2684df':'#ed8936'} strokeWidth={.12} strokeDasharray={active?undefined:'.18 .12'}/>)}
  </svg>;
}

export function ConceptAtlasPanel({atlas}: {atlas: ConceptAtlas}) {
  const [label,setLabel] = useState(atlas.targetLabel);
  const [selected,setSelected] = useState(0);
  const [focused,setFocused] = useState<number|null>(null);
  const [page,setPage] = useState(0);
  const group = atlas.classes.find(c=>c.label===label);
  if (!group) return <p>No evidence for selected class.</p>;
  const className = `${group.name} (class ${group.label})`;
  const piName = (index:number) => `${group.name} · PI ${index+1}`;
  const definitions = new Map(group.featureRows.map(f=>[f.index,f]));
  const reasons = group.reasons.map((term,index)=>({term,index})).filter(({term})=>focused===null || term.some(l=>definitions.get(l.index)?.cells.some(([i])=>i===focused)));
  const chosen = reasons.find(r=>r.index===selected) ?? reasons[0];
  const pageSize = 12;
  const reset = (cell:number|null)=>{setFocused(cell);setPage(0);setSelected(0);};
  return <section className="panel"><h2>Feature evidence · PI explorer</h2>
    
  
    <label>Class <select value={group.label} onChange={e=>{setLabel(Number(e.target.value));reset(null);}}>
      {atlas.classes.map(c=><option key={c.label} value={c.label}>{c.name} (class {c.label}) · {c.discoveredUniqueSourceReasons} discovered source PIs</option>)}
    </select></label>
    <div className="atlas-overviews">
      {([{name:'Training ink frequency',values:group.empiricalInk},{name:'All PI template footprints',values:group.maps.all},{name:'Active / ink literals',values:group.maps.active},{name:'Inactive / blank literals',values:group.maps.inactive}]).map(m=><div key={m.name} className="atlas-overview"><strong>{m.name}</strong><EvidenceMap grid={atlas.grid} values={m.values} focused={focused} onCell={reset}/></div>)}
    </div>
    <div className="atlas-scale">0% <span className="atlas-ramp"/>100%</div>
     {focused!==null && <p>Cell ({Math.floor(focused/atlas.grid)}, {focused%atlas.grid}) · {reasons.length} matching PIs <button onClick={()=>reset(null)}>Clear filter</button></p>}
    <h3>Discovered source PIs for {className} ({reasons.length})</h3>
    <p className="muted">Blue: required active / ink; orange: required inactive / blank; purple: both kinds of condition overlap.</p>
    {!reasons.length && <p className="muted">No saved PIs for {className} match this selection.</p>}
    {!!reasons.length && <><div className="pi-gallery">
      {reasons.slice(page*pageSize,(page+1)*pageSize).map(({term,index})=>{
        const active = new Set(term.filter(l=>l.requiresInk).flatMap(l=>definitions.get(l.index)?.cells.map(([i])=>i) ?? []));
        const inactive = new Set(term.filter(l=>!l.requiresInk).flatMap(l=>definitions.get(l.index)?.cells.map(([i])=>i) ?? []));
        return <button key={`${group.label}-${index}`} className={`pi-tile ${chosen?.index===index?'pi-selected':''}`} onClick={()=>setSelected(index)}>
          <svg viewBox={`0 0 ${atlas.grid} ${atlas.grid}`} aria-label={`${piName(index)} footprint`}>
            {Array.from({length:atlas.grid*atlas.grid},(_,i)=><rect key={i} x={i%atlas.grid} y={Math.floor(i/atlas.grid)} width={1} height={1} fill={active.has(i)&&inactive.has(i)?'#9467bd':active.has(i)?'#2684df':inactive.has(i)?'#ed8936':'#20252c'} stroke="#69717d" strokeWidth={.035}/>)}
          </svg><strong>{piName(index)}</strong><span>{term.length} literals</span>
        </button>;
      })}
    </div><div className="pi-nav"><button disabled={page===0} onClick={()=>setPage(page-1)}>Previous</button><span>Page {page+1} / {Math.ceil(reasons.length/pageSize)}</span><button disabled={(page+1)*pageSize>=reasons.length} onClick={()=>setPage(page+1)}>Next</button></div>
    <label>Focus PI <select value={chosen?.index ?? ''} onChange={e=>{const index=Number(e.target.value);setSelected(index);setPage(Math.floor(reasons.findIndex(r=>r.index===index)/pageSize));}}>{reasons.map(r=><option key={r.index} value={r.index}>{piName(r.index)} ({r.term.length} literals)</option>)}</select></label>
    {chosen && <><h3>{piName(chosen.index)} · conjunction of {chosen.term.length} conditions</h3>
      {!chosen.term.length && <p>Empty reason: always true.</p>}
      <div className="concept-reason">{chosen.term.map(l=>{
        const f=definitions.get(l.index); if(!f)return null;
        return <div className="concept-card" key={l.index}><Template grid={atlas.grid} cells={f.cells} active={l.requiresInk}/><strong>{f.name}</strong><span>Requires {f.kind==='concept'?(l.requiresInk?'active':'inactive'):(l.requiresInk?'ink':'blank')}</span><span>{f.maxMismatches} allowed mismatches</span></div>;
      })}</div><p className="muted">Blue = template ink; orange = template blank; dashed = inactive concept or blank pixel literal.</p></>}
    </>}
    <details><summary>Feature activation statistics</summary><div style={{overflowX:'auto'}}><table className="concept-table"><thead><tr><th>Feature</th><th>Class activation</th><th>Other activation</th><th>PI requires active</th><th>PI requires inactive</th></tr></thead>
      <tbody>{group.featureRows.map(f => <tr key={f.index}><td>{f.name}</td>{[f.targetSupport,f.otherSupport,f.positivePI,f.negativePI].map((v,i)=><td key={i}>{(100*v).toFixed(1)}%</td>)}</tr>)}</tbody></table></div></details>
  </section>;
}

export function detectorValues(grid: number[], definitions: FeatureDefinition[]) {
  return definitions.map(f => Number(f.cells.filter(([i,v]) => Boolean(grid[i]) !== v).length <= f.maxMismatches));
}
