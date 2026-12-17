import { useEffect, useRef, useState } from 'react';
import type { PointerEvent } from 'react';
import './concept-lab.css';

type Cell = [number, number];
type Pattern = { literals: Cell[]; group: number; tolerance?: number; stats?: Count[]; target_support?: number; other_support?: number };
type Count = { count: number; total: number };
type Group = { label: number; name: string; count: number; average: number[] };
type Data = { grid: number; classes: Group[]; task?: string };
type Dictionary = Data & { patterns: Pattern[]; provenance: Record<string, unknown>; settings?: Settings; summary?: { selected_patterns?: number; evaluated_candidates?: number; search_complete?: boolean } };
type Preview = Dictionary & { preview_id: string };
type Settings = Record<string, number | boolean | string | null>;
type Catalog = { dictionaries: string[]; datasets: string[]; defaults: Settings };
type Stats = { individual: Count[][]; draft: Count[] | null; any: Count[] | null; all: Count[] | null };
type Sample = { index: number; label: number; pixels: number[] };
type Export = { dictionary: string; dataset: string };
type Config = { prepared?: string; task: Record<string, unknown>; grid: number; threshold: number; train_limit: number; test_limit: number; seed: number; val_fraction: number };

async function request<T>(route: string, body?: unknown, signal?: AbortSignal): Promise<T> {
  const response = await fetch('/api/concepts/' + route, { signal, ...(body === undefined ? {} : { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }) });
  const result = await response.json();
  if (!response.ok) throw new Error(typeof result.detail === 'string' ? result.detail : JSON.stringify(result.detail));
  return result;
}
const percent = (n: number) => (n * 100).toFixed(1) + '%';
const errorText = (e: unknown) => e instanceof Error ? e.message : String(e);

function Grid({ grid, average, cells = [], draw }: { grid: number; average?: number[]; cells?: Cell[]; draw?: (i: number) => void }) {
  const lookup = new Map(cells);
  const previous = useRef<number | null>(null);
  function paint(e: PointerEvent<SVGSVGElement>) {
    if (!draw || (e.type === 'pointermove' && !(e.buttons & 1))) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const x = Math.floor((e.clientX - rect.left) / rect.width * grid);
    const y = Math.floor((e.clientY - rect.top) / rect.height * grid);
    if (x < 0 || x >= grid || y < 0 || y >= grid) { previous.current = null; return; }
    const index = y * grid + x;
    if (previous.current === null) draw(index);
    else {
      const x0 = previous.current % grid, y0 = Math.floor(previous.current / grid);
      const steps = Math.max(Math.abs(x - x0), Math.abs(y - y0), 1);
      for (let k = 1; k <= steps; k++) draw(Math.round(y0 + (y-y0)*k/steps)*grid + Math.round(x0 + (x-x0)*k/steps));
    }
    previous.current = index;
  }
  return <svg className={'cl-grid' + (draw ? ' cl-draw' : '')} viewBox={`0 0 ${grid * 20} ${grid * 20}`} onPointerDown={e => { if (draw && e.button === 0) { previous.current = null; e.currentTarget.setPointerCapture(e.pointerId); paint(e); } }} onPointerMove={paint} onPointerUp={() => { previous.current = null; }} onPointerCancel={() => { previous.current = null; }}>
    {Array.from({ length: grid * grid }, (_, i) => {
      const x = i % grid * 20, y = Math.floor(i / grid) * 20, v = lookup.get(i);
      const gray = Math.round((average?.[i] ?? 0) * 255);
      return <g key={i}><rect x={x} y={y} width="20" height="20" fill={`rgb(${gray},${gray},${gray})`} stroke="#51545a" strokeWidth=".6" />
        {v !== undefined && <rect x={x + 1.5} y={y + 1.5} width="17" height="17" fill={v ? '#2799ff' : '#ef9d37'} fillOpacity=".48" stroke={v ? '#2799ff' : '#ef9d37'} strokeWidth="2" />}
        <title>{`Cell ${i}${average ? ` · ink ${percent(average[i])}` : ''}${v === undefined ? '' : v ? ' · ink required' : ' · blank required'}`}</title></g>;
    })}
  </svg>;
}
function conceptCoverage(patterns: Pattern[], grid: number) {
  const counts = Array.from({ length: grid * grid }, () => ({ ink: 0, blank: 0 }));
  for (const pattern of patterns) {
    for (const [index, value] of new Map(pattern.literals)) {
      if (!counts[index]) continue;
      if (value === 1) counts[index].ink++;
      else counts[index].blank++;
    }
  }
  return counts;
}
function OverlapGrid({ grid, average, counts, total }: { grid: number; average: number[]; counts: ReturnType<typeof conceptCoverage>; total: number }) {
  const opacity = (count: number) => .18 + .77 * count / Math.max(1, total);
  return <svg className="cl-grid" viewBox={`0 0 ${grid * 20} ${grid * 20}`}>
    {counts.map(({ink, blank}, i) => {
      const x = i % grid * 20, y = Math.floor(i / grid) * 20;
      const gray = Math.round(average[i] * 255);
      return <g key={i}>
        <rect x={x} y={y} width="20" height="20" fill={`rgb(${gray},${gray},${gray})`} stroke="#51545a" strokeWidth=".6"/>
        {ink > 0 && <rect x={x+1} y={y+1} width={blank ? 9 : 18} height="18" fill="#2799ff" fillOpacity={opacity(ink)} stroke="#2799ff" strokeWidth=".7"/>}
        {blank > 0 && <rect x={x+(ink ? 10 : 1)} y={y+1} width={ink ? 9 : 18} height="18" fill="#ef9d37" fillOpacity={opacity(blank)} stroke="#ef9d37" strokeWidth=".7"/>}
        <title>{`Cell ${i} · ink frequency ${percent(average[i])} · ${ink}/${total} concepts require ink · ${blank}/${total} require blank`}</title>
      </g>;
    })}
  </svg>;
}
function ConceptOverlap({ doc, patterns }: { doc: Dictionary; patterns: Pattern[] }) {
  const counts = conceptCoverage(patterns, doc.grid);
  return <><h2>Combined overlay · {patterns.length} concepts</h2>
    {doc.classes.length ? <div className="cl-editor">{doc.classes.map(g => <div key={g.label}><label>{g.name}</label><OverlapGrid grid={doc.grid} average={g.average} counts={counts} total={patterns.length}/></div>)}</div> : <p className="muted">Matching training dataset not found.</p>}
    <div className="row cl-legend"><span><i style={{background:'#2799ff'}}/> Ink</span><span><i style={{background:'#ef9d37'}}/> Blank</span><span className="muted">Stronger color = more concepts</span></div>
  </>;
}
function Counts({ values, groups }: { values?: Count[] | null; groups: Group[] }) {
  if (!values) return <span className="muted">—</span>;
  return <div className="cl-counts">{values.map((v, i) => <div key={i}><span>{groups.find(g => g.label === i)?.name ?? `Class ${i}`}</span><strong>{percent(v.total ? v.count / v.total : 0)}</strong><small>{v.count} / {v.total}</small><div className="cl-bar"><i style={{ width: percent(v.total ? v.count / v.total : 0) }} /></div></div>)}</div>;
}
function DatasetForm({ catalog, onLoad, busy }: { catalog: Catalog; onLoad: (c: Config) => void; busy: boolean }) {
  const [kind, setKind] = useState('pair'), [positive, setPositive] = useState(1), [negative, setNegative] = useState(0), [parity, setParity] = useState('odd');
  const [digits, setDigits] = useState(Array.from({ length: 10 }, (_, i) => i));
  const [grid, setGrid] = useState(7), [threshold, setThreshold] = useState(.2), [train, setTrain] = useState(2500), [test, setTest] = useState(1000), [seed, setSeed] = useState(10), [val, setVal] = useState(.2), [prepared, setPrepared] = useState('');
  const task = kind === 'pair' ? { kind, positive_digit: positive, negative_digit: negative } : kind === 'digit' ? { kind, positive_digit: positive, digits } : { kind, positive_parity: parity, digits };
  const digitSelect = (value: number, setter: (n: number) => void) => <select value={value} onChange={e => setter(+e.target.value)}>{Array.from({ length: 10 }, (_, i) => <option key={i}>{i}</option>)}</select>;
  return <section className="panel cl-settings"><div className="cl-fields"><label className="cl-span">Dataset<select value={prepared} onChange={e => setPrepared(e.target.value)}><option value="">New MNIST split</option>{catalog.datasets.map(p => <option key={p}>{p}</option>)}</select></label>
    {!prepared && <><label>Task<select value={kind} onChange={e => setKind(e.target.value)}><option value="pair">Digit vs digit</option><option value="digit">Digit vs rest</option><option value="parity">Parity</option></select></label>
    {kind === 'parity' ? <label>Positive<select value={parity} onChange={e => setParity(e.target.value)}><option>odd</option><option>even</option></select></label> : <label>Positive{digitSelect(positive, setPositive)}</label>}
    {kind === 'pair' ? <label>Negative{digitSelect(negative, setNegative)}</label> : <div className="cl-span"><label>Digits</label><div className="row">{Array.from({ length: 10 }, (_, i) => <button key={i} className={digits.includes(i) ? '' : 'ghost'} onClick={() => setDigits(old => old.includes(i) ? old.filter(d => d !== i) : [...old, i].sort((a,b) => a-b))}>{i}</button>)}</div></div>}
    <label>Grid<select value={grid} onChange={e => setGrid(+e.target.value)}>{[4,7,14,28].map(g => <option key={g} value={g}>{g} × {g}</option>)}</select></label>
    {[["Threshold", threshold, setThreshold, .01], ["Train pool", train, setTrain, 1], ["Test", test, setTest, 1], ["Seed", seed, setSeed, 1], ["Validation fraction", val, setVal, .01]].map(([label, value, setter, step]) => <label key={String(label)}>{String(label)}<input type="number" value={Number(value)} step={Number(step)} onChange={e => (setter as (n: number) => void)(+e.target.value)} /></label>)} </>}
    </div><button disabled={busy} onClick={() => onLoad({ prepared: prepared || undefined, task, grid, threshold, train_limit: train, test_limit: test, seed, val_fraction: val })}>Load training split</button></section>;
}
// Use the very same explorer for saved dictionaries and unsaved discoveries.
function DictionaryExplorer({ doc }: { doc: Dictionary }) {
  const [group, setGroup] = useState('all'), [index, setIndex] = useState(0);
  const items = doc.patterns.map((p, i) => ({ p, i })).filter(({p}) => group === 'all' || p.group === +group);
  const active = items.find(x => x.i === index) ?? items[0];
  return <div className="cl-workspace"><section className="panel"><div className="row between"><h2>{doc.patterns.length} concepts · {doc.grid}×{doc.grid}</h2><select aria-label="Filter concepts by class" className="cl-inline" value={group} onChange={e => setGroup(e.target.value)}><option value="all">All classes</option>{[0,1].map(g => <option key={g} value={g}>{doc.classes.find(c => c.label === g)?.name ?? `Class ${g}`}</option>)}</select></div><div className="cl-gallery">{items.map(({p,i}) => <button key={i} className={'ghost cl-tile ' + (active?.i === i ? 'cl-active' : '')} onClick={() => setIndex(i)}><Grid grid={doc.grid} cells={p.literals}/><span>C{i+1} · {p.group == null ? '?' : doc.classes.find(c => c.label === p.group)?.name ?? `Class ${p.group}`}</span></button>)}</div>{!items.length && <span className="muted">No concepts</span>}</section>
  <section className="panel"><ConceptOverlap doc={doc} patterns={items.map(({p}) => p)}/><hr/>{active && <><h2>Concept {active.i+1}</h2><div className="cl-images"><div><label>Template</label><Grid grid={doc.grid} cells={active.p.literals}/></div>{doc.classes.map(g => <div key={g.label}><label>{g.name}</label><Grid grid={doc.grid} average={g.average} cells={active.p.literals}/></div>)}</div><div className="row"><span>{active.p.literals.length} cells</span><span>{active.p.tolerance} mismatches</span></div><Counts values={active.p.stats} groups={doc.classes}/>{!doc.classes.length && <p className="notice">Matching training dataset not found. Saved support: {percent(active.p.target_support ?? 0)} target · {percent(active.p.other_support ?? 0)} other.</p>}</>}</section></div>;
}
function Saved({ catalog }: { catalog: Catalog }) {
  const [path, setPath] = useState(''), [doc, setDoc] = useState<Dictionary | null>(null), [error, setError] = useState(''), [busy, setBusy] = useState(false);
  async function load() { setBusy(true); setError(''); setDoc(null); try { setDoc(await request<Dictionary>('load', { path })); } catch(e) { setError(errorText(e)); } finally { setBusy(false); } }
  return <><section className="panel"><div className="row"><select className="cl-grow" value={path} onChange={e => setPath(e.target.value)}><option value="">Select dictionary</option>{catalog.dictionaries.map(p => <option key={p}>{p}</option>)}</select><button disabled={!path || busy} onClick={load}>{busy ? 'Loading...' : 'Load'}</button></div>{error && <p className="err">{error}</p>}</section>{doc && <DictionaryExplorer doc={doc}/>}</>;
}
function Generator({ catalog, config, data, onSaved }: { catalog: Catalog; config: Config; data: Data; onSaved: () => void }) {
  const [settings, setSettings] = useState<Settings>({ ...catalog.defaults, search_strategy: 'hybrid_beam', beam_width: 300, max_literals: Math.min(9, data.grid ** 2) });
  const [target, setTarget] = useState('both'), [name, setName] = useState('automatic'), [busy, setBusy] = useState(false), [saving, setSaving] = useState(false), [error, setError] = useState(''), [result, setResult] = useState<Export | null>(null);
  const [preview, setPreview] = useState<Preview | null>(null), [generatedWith, setGeneratedWith] = useState(''), [saveError, setSaveError] = useState('');
  const signature = JSON.stringify({ settings, target });
  const changed = preview !== null && signature !== generatedWith;
  const working = busy || saving;
  async function run() {
    setBusy(true); setError(''); setSaveError('');
    try {
      const next = await request<Preview>('preview', { config, settings, target: target === 'both' ? null : +target, previous_preview_id: result ? undefined : preview?.preview_id });
      setPreview(next); setGeneratedWith(signature); setResult(null);
    } catch(e) { setError(errorText(e)); } finally { setBusy(false); }
  }
  async function save() {
    if (!preview || result || working) return;
    setSaving(true); setError(''); setSaveError('');
    try { setResult(await request<Export>('save-preview', { preview_id: preview.preview_id, name })); onSaved(); }
    catch(e) { setSaveError(errorText(e)); } finally { setSaving(false); }
  }
  async function discard() {
    if (!preview || working) return;
    setError(''); setSaveError(''); setBusy(true);
    try { if (!result) await request('discard-preview', { preview_id: preview.preview_id }); setPreview(null); setResult(null); setGeneratedWith(''); }
    catch(e) { setError(errorText(e)); } finally { setBusy(false); }
  }
  function field(key: string) { const v = settings[key]; const change = (value: Settings[string]) => setSettings(s => ({ ...s, [key]: value })); return <label key={key}>{key.replace(/_/g,' ')}{key === 'search_strategy' ? <select disabled={working} value={String(v)} onChange={e => change(e.target.value)}>{['global_beam','local_search','random_restart','spatial_beam','diversity_beam','hybrid_beam'].map(s => <option key={s}>{s}</option>)}</select> : typeof v === 'boolean' ? <input disabled={working} type="checkbox" checked={v} onChange={e => change(e.target.checked)}/> : <input disabled={working} type="number" step="any" value={v === null ? '' : String(v)} placeholder="None" onChange={e => change(e.target.value === '' ? null : +e.target.value)}/>}</label>; }
  const primary = ['search_strategy','min_support','min_contrast','min_literals','max_literals','max_patterns','max_mismatches','mismatch_fraction','max_blank_literals','connectivity','beam_width','max_candidates'];
  return <><section className="panel"><div className="cl-images">{data.classes.map(g => <div key={g.label}><label>{g.name} · {g.count}</label><Grid grid={data.grid} average={g.average}/></div>)}</div><div className="cl-fields"><label>Mine<select disabled={working} value={target} onChange={e => setTarget(e.target.value)}><option value="both">Both classes</option>{data.classes.map(g => <option key={g.label} value={g.label}>{g.name}</option>)}</select></label>{primary.map(field)}</div><details><summary>Advanced settings</summary><div className="cl-fields">{Object.keys(settings).filter(k => k !== 'grid_size' && !primary.includes(k)).map(field)}</div></details><div className="row"><button disabled={working} onClick={run}>{busy ? 'Working...' : preview ? 'Regenerate patterns' : 'Generate patterns'}</button>{preview && !result && <span className="muted">Unsaved preview</span>}</div>{error && <p className="err" role="alert">{error}</p>}</section>
    {preview && <><section className="panel"><div className="row between"><h2>{result ? 'Saved dictionary' : 'Discovery preview'} · {preview.patterns.length} concepts</h2><span className="muted">{preview.summary?.evaluated_candidates !== undefined ? `${preview.summary.evaluated_candidates.toLocaleString()} candidates evaluated${preview.summary.search_complete === false ? ' · search not exhaustive' : ''}` : ''}</span></div>{changed && !result && <p className="notice">Settings have changed. Regenerate to preview the new settings. Saving uses the displayed patterns and their original settings.</p>}<details><summary>Settings used for this preview</summary><pre className="cl-path">{JSON.stringify(preview.settings, null, 2)}</pre></details><div className="row"><label>Dictionary name<input disabled={working || !!result} value={name} onChange={e => setName(e.target.value)}/></label><button disabled={working || !!result || !name.trim()} onClick={save}>{saving ? 'Saving...' : result ? 'Saved' : 'Save dictionary'}</button><button className="ghost" disabled={working} onClick={discard}>{result ? 'Close preview' : 'Discard preview'}</button></div>{saveError && <p className="err" role="alert">{saveError}</p>}{result && <p className="ok cl-path">application_mnist/{result.dictionary}<br/>application_mnist/{result.dataset}</p>}</section><DictionaryExplorer key={preview.preview_id} doc={preview}/></>}
    </>;
}
function Manual({ config, data, onSaved }: { config: Config; data: Data; onSaved: () => void }) {
  const [target, setTarget] = useState('both'), [group, setGroup] = useState(1), [brush, setBrush] = useState(1), [cells, setCells] = useState<Cell[]>([]), [patterns, setPatterns] = useState<Pattern[]>([]), [selected, setSelected] = useState<number[]>([]), [tolerance, setTolerance] = useState(0), [stats, setStats] = useState<Stats | null>(null), [error, setError] = useState(''), [name, setName] = useState('handcrafted'), [saving, setSaving] = useState(false), [result, setResult] = useState<Export | null>(null), [editing, setEditing] = useState<number | null>(null);
  const [view, setView] = useState('average'), [sample, setSample] = useState<Sample | null>(null), [sampleBusy, setSampleBusy] = useState(false);
  const sampleRequest = useRef<AbortController | null>(null);
  async function randomImage(label: number, previous?: number) {
    sampleRequest.current?.abort();
    const controller = new AbortController();
    sampleRequest.current = controller;
    setSampleBusy(true);
    try {
      const image = await request<Sample>('sample', { config, label, previous }, controller.signal);
      if (!controller.signal.aborted) { setSample(image); setView('random'); }
    } catch(e) { if (!controller.signal.aborted) setError(errorText(e)); }
    finally { if (!controller.signal.aborted) setSampleBusy(false); }
  }
  function showAverage() {
    sampleRequest.current?.abort(); setSampleBusy(false); setView('average');
  }
  useEffect(() => {
    if (view === 'random' && sample?.label !== group) randomImage(group);
  }, [group, view]);
  useEffect(() => () => sampleRequest.current?.abort(), []);
  const draft = { literals: cells, group };
  useEffect(() => { const controller = new AbortController(); setStats(null); const timer = window.setTimeout(() => { request<Stats>('stats', { config, patterns, selected, draft, tolerance }, controller.signal).then(setStats).catch(e => { if (!controller.signal.aborted) setError(errorText(e)); }); }, 140); return () => { controller.abort(); window.clearTimeout(timer); }; }, [config, patterns, selected, cells, group, tolerance]);
  function paint(i: number) { setCells(old => { const existing = old.find(c => c[0] === i); if (brush === -1 && !existing || existing?.[1] === brush) return old; return [...old.filter(c => c[0] !== i), ...(brush === -1 ? [] : [[i, brush] as Cell])].sort((a,b) => a[0]-b[0]); }); }
  function add() { if (!cells.length || tolerance >= cells.length) return; if (patterns.some((p,i) => i !== editing && JSON.stringify(p.literals) === JSON.stringify(cells))) { setError('Duplicate concept'); return; } setError(''); setResult(null); if (editing === null) { setSelected(old => [...old, patterns.length]); setPatterns(old => [...old,draft]); } else { setPatterns(old => old.map((p,i) => i === editing ? draft : p)); } setCells([]); setEditing(null); }
  function remove(i: number) { setPatterns(old => old.filter((_, j) => i !== j)); setSelected(old => old.filter(j => i !== j).map(j => j > i ? j - 1 : j)); setEditing(null); setCells([]); setResult(null); }
  async function save() { setSaving(true); setError(''); try { setResult(await request<Export>('save', { config, patterns, tolerance, name })); onSaved(); } catch(e) { setError(errorText(e)); } finally { setSaving(false); } }
  const current = data.classes.find(g => g.label === group)!;
  const invalid = patterns.some(p => p.literals.length <= tolerance);
  return <div className="cl-workspace"><section className="panel"><div className="row"><label>Mine<select value={target} onChange={e => { setTarget(e.target.value); if(e.target.value !== 'both') setGroup(+e.target.value); }}><option value="both">Both classes</option>{data.classes.map(g => <option key={g.label} value={g.label}>{g.name}</option>)}</select></label><label>Drawing on<select value={group} disabled={target !== 'both'} onChange={e => setGroup(+e.target.value)}>{data.classes.map(g => <option key={g.label} value={g.label}>{g.name}</option>)}</select></label><label>Shared mismatches<input type="number" min="0" max={data.grid ** 2 - 1} value={tolerance} onChange={e => setTolerance(Math.max(0,Math.floor(+e.target.value)))}/></label></div>
    <div className="row cl-brush">{[[1,'Ink'],[0,'Blank'],[-1,'Erase']].map(([v,label]) => <button key={v} className={brush === v ? '' : 'ghost'} onClick={() => setBrush(+v)}>{label}</button>)}<button className="ghost" onClick={() => {setCells([]);setEditing(null);}}>Clear</button></div>
    <div className="row cl-brush"><button className={view === 'average' ? '' : 'ghost'} onClick={showAverage}>Average</button><button className={view === 'random' ? '' : 'ghost'} disabled={sampleBusy} onClick={() => randomImage(group, sample?.label === group ? sample.index : undefined)}>{sampleBusy ? 'Loading...' : view === 'random' ? 'New random image' : 'Random image'}</button>{view === 'random' && sample?.label === group && <span className="muted">Train #{sample.index}</span>}</div>
    <div className="cl-editor"><div><label>{current.name} · {view === 'random' && sample?.label === group ? 'sample' : 'average'} · draw</label><Grid grid={data.grid} average={view === 'random' && sample?.label === group ? sample.pixels : current.average} cells={cells} draw={paint}/></div><div><label>{data.classes.find(g => g.label !== group)?.name}</label><Grid grid={data.grid} average={data.classes.find(g => g.label !== group)?.average} cells={cells}/></div></div>
    <div className="row between"><span>{cells.length} cells {cells.length > 0 && tolerance >= cells.length ? '· reduce mismatches' : ''}</span><button disabled={!cells.length || tolerance >= cells.length} onClick={add}>{editing === null ? 'Add concept' : 'Update concept'}</button></div><Counts values={stats?.draft} groups={data.classes}/></section>
    <section className="panel"><div className="row between"><h2>Concepts ({patterns.length})</h2><button className="ghost" onClick={() => setSelected(patterns.map((_,i) => i))}>Select all</button><button className="ghost" onClick={() => setSelected([])}>None</button></div><div className="cl-gallery">{patterns.map((p,i) => <div key={i} className={'cl-tile ' + (selected.includes(i) ? 'cl-active' : '')}><label className="checkbox"><input type="checkbox" checked={selected.includes(i)} onChange={e => setSelected(old => e.target.checked ? [...old,i] : old.filter(j => j !== i))}/>C{i+1} · Class {p.group}</label><Grid grid={data.grid} cells={p.literals}/><Counts values={stats?.individual[i]} groups={data.classes}/><div className="row"><button className="ghost" onClick={() => {setEditing(i);setCells(p.literals);setGroup(p.group);setTarget('both');}}>Edit</button><button className="ghost" onClick={() => remove(i)}>×</button></div></div>)}</div><h3>Selected ({selected.length}) · ANY</h3><Counts values={stats?.any} groups={data.classes}/><h3>Selected ({selected.length}) · ALL</h3><Counts values={stats?.all} groups={data.classes}/><div className="row"><label>Dictionary name<input value={name} onChange={e => setName(e.target.value)}/></label><button disabled={saving || !patterns.length || invalid || cells.length > 0} onClick={save}>{saving ? 'Saving...' : 'Save dictionary'}</button></div>{invalid && <p className="err">Reduce mismatches below the smallest concept size.</p>}{error && <p className="err">{error}</p>}{result && <p className="ok cl-path">application_mnist/{result.dictionary}<br/>application_mnist/{result.dataset}</p>}</section></div>;
}
export default function ConceptLab() {
  const [tab, setTab] = useState('saved'), [catalog, setCatalog] = useState<Catalog | null>(null), [config, setConfig] = useState<Config | null>(null), [data, setData] = useState<Data | null>(null), [busy, setBusy] = useState(false), [error, setError] = useState(''), [version, setVersion] = useState(0);
  function refresh() { request<Catalog>('catalog').then(setCatalog).catch(e => setError(errorText(e))); }
  useEffect(refresh, []);
  async function load(c: Config) { setBusy(true); setError(''); try { const result = await request<Data>('dataset', c); setConfig(c); setData(result); setVersion(v => v + 1); } catch(e) { setError(errorText(e)); } finally { setBusy(false); } }
  return <main className="app cl-app"><header className="row between"><h1>Concepts</h1><nav className="row"><a href="/">Revision ↗</a><a href="/ars">ARS ↗</a></nav></header><nav className="row cl-nav">{[['saved','Explore'],['auto','Discover'],['manual','Draw']].map(([id,label]) => <button key={id} className={tab === id ? '' : 'ghost'} onClick={() => setTab(id)}>{label}</button>)}<button className="ghost" onClick={refresh}>Refresh</button></nav>{error && <p className="err">{error}</p>}{catalog && <>{tab === 'saved' && <Saved catalog={catalog}/>}<div hidden={tab === 'saved'}><DatasetForm catalog={catalog} onLoad={load} busy={busy}/>{data && <div className="row cl-status">{data.task} · {data.grid}×{data.grid} · {data.classes.map(g => `${g.name}: ${g.count}`).join(' / ')}</div>}{busy && <p>Loading training split...</p>}{config && data && <><div hidden={tab !== 'auto'}><Generator key={version} catalog={catalog} config={config} data={data} onSaved={refresh}/></div><div hidden={tab !== 'manual'}><Manual key={version} config={config} data={data} onSaved={refresh}/></div></>}</div></>}<div className="row cl-legend"><span><i style={{background:'#2799ff'}}/> Ink required</span><span><i style={{background:'#ef9d37'}}/> Blank required</span></div></main>;
}
