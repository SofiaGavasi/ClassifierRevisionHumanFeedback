import { useState } from 'react';
import type { Atlas } from './types';

type Layer = 'target' | 'other' | 'logicInk' | 'logicBlank' | 'tension' | 'clean';

const LAYERS: { key:Layer, title:string, meaning:string }[] = [
  { key:'target', title:'Target-class images', meaning:'Fraction of training images of the desired class that contain ink here.' },
  { key:'other', title:'Other-class images', meaning:'Fraction of training images in the opposite class containing ink here.' },
  { key:'logicInk', title:'Reasons require ink', meaning:'Share of DISTINCT saved desired-class source reasons that require ink here.' },
  { key:'logicBlank', title:'Reasons require no ink', meaning:'Share of DISTINCT saved desired-class source reasons that require no ink here.' },
  { key:'tension', title:'Visual-logical mismatch', meaning:'Frequency with which saved reasons constrain a cell against the typical target-class ink value.' },
  { key:'clean', title:'Class images before marker', meaning:'Unmodified original training images, before the synthetic corner-marker shortcut was added.' },
];

function values(atlas:Atlas, layer:Layer) {
  switch(layer) {
    case 'target': return atlas.empiricalTargetInk;
    case 'other': return atlas.empiricalOtherInk;
    case 'logicInk': return atlas.sourcePIRequiresInk;
    case 'logicBlank': return atlas.sourcePIRequiresBlank;
    case 'tension': return atlas.sourcePITension;
    default: return atlas.cleanTargetInk ?? atlas.empiricalTargetInk;
  }
}

function Heatmap({atlas,layer,onCell,focused}: {atlas:Atlas;layer:Layer;onCell:(index:number)=>void;focused:number|null}) {
  const items = values(atlas,layer);
  return <div className="atlas-map" style={{ gridTemplateColumns: `repeat(${atlas.grid},1fr)` }}
    role="group" aria-label={`${layer} grid`}>{items.map((v,i)=>
      <button key={i} className={`atlas-cell ${i===focused?'focus':''}`}
        style={{background:`rgb(${Math.round(244-220*v)},${Math.round(245-188*v)},${Math.round(247-113*v)})`}}
        title={`(${Math.floor(i/atlas.grid)},${i%atlas.grid}) · ${(v*100).toFixed(1)}%`}
        aria-label={`Row ${Math.floor(i/atlas.grid)} column ${i%atlas.grid}, ${(v*100).toFixed(1)} percent`}
        onClick={()=>onCell(i)}/>)}</div>;
}

export function AtlasPanel({atlas, desired, onMarkCells}: {
  atlas:Atlas; desired:string; onMarkCells:(indices:number[])=>void;
}) {
  const [detail, setDetail] = useState<Layer>('tension');
  const [focused,setFocused]=useState<number|null>(null);
  const focus = focused === null ? null : {
    row: Math.floor(focused/atlas.grid), col: focused%atlas.grid,
    target: atlas.empiricalTargetInk[focused],
    other: atlas.empiricalOtherInk[focused],
    ink:atlas.sourcePIRequiresInk[focused], blank: atlas.sourcePIRequiresBlank[focused],
  };
  const showLayers = atlas.cleanTargetInk ? ['target','logicInk','tension','clean'] as Layer[] : ['target','logicInk','logicBlank','tension'] as Layer[];
  return <section className="panel atlas-panel">
    <h2> Visual-logical alignment</h2>
    <div className="atlas-overviews">
      {showLayers.map(layer=>
        <div className="atlas-overview" key={layer}>
          <strong>{LAYERS.find(item=>item.key===layer)?.title}</strong>
          <Heatmap atlas={atlas} layer={layer} focused={focused} onCell={setFocused}/>
        </div>)}
    </div>
    
    
    <div className="atlas-inspector">
      <label>Inspect layer <select value={detail} onChange={e=>setDetail(e.target.value as Layer)}>
        {LAYERS.filter(l=>l.key!=='clean'||atlas.cleanTargetInk).map(l=><option key={l.key} value={l.key}>{l.title}</option>)}
      </select></label>
      <div className="atlas-focus-map"><Heatmap atlas={atlas} layer={detail} focused={focused} onCell={setFocused}/></div>
      <span className="muted">{LAYERS.find(l=>l.key===detail)?.meaning}</span>
      {focus && <div className="atlas-focus">
        <strong>Cell ({focus.row},{focus.col})</strong>
        <span>Ink among {desired} examples: {(100*focus.target).toFixed(0)}%</span>
        <span>Ink in other-class examples: {(100*focus.other).toFixed(0)}%</span>
        <span>Discovered PIs requiring ink: {(100*focus.ink).toFixed(0)}%</span>
        <span>Requiring no ink: {(100*focus.blank).toFixed(0)}%</span>
      </div>}
    </div>
    
  </section>;
}
