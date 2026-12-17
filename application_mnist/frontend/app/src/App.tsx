import { useEffect, useMemo, useRef, useState } from 'react';
import RevisionTraining, {revisionTrainingRequest, type Result} from './RevisionTraining';
import { api } from './api';
import { ImageTile, OriginalImage, RuleGrid } from './ImageViews';
import { ConceptReason, ConceptAtlasPanel, detectorValues } from './ConceptViews';
import { AtlasPanel } from './AtlasPanel';
import { encodeDrawnPixels, exportSelection, rankedCandidates } from './visual';
import type { Atlas, ConceptAtlas, Candidate, Example, Family, Mistake, Model, ModelInfo, RunList } from './types';

function ConditionLegend() {
  return <div className="legend">
    <span><i className="swatch ink"/> Ink required</span>
    <span><i className="swatch no-ink"/> No ink required</span>
    <span><i className="swatch free"/> Irrelevant</span>
    <span><i className="swatch dropped"/> Removed requirement</span>
  </div>;
}

function Gallery({ title, description, examples, grid, synthetic = false }: {
  title: string; description: string;
  examples: { pixels?: number[]; features?: number[]; booleanPixels?: number[] }[];
  grid: number; synthetic?: boolean;
}) {
  return <section className="gallery">
    <div className="gallery-heading"><strong>{title}</strong><p className="muted">{description}</p></div>
    {examples.length ? <div className="thumb-row">
      {examples.map((item, index) => <ImageTile key={index} grid={grid} pixels={item.booleanPixels ? undefined : item.pixels} features={item.booleanPixels ?? item.features}
        title={synthetic ? `Constructed ${index + 1}` : `Example ${index + 1}`}/>)}
    </div> : <p className="muted">No matching training images in this sample.</p>}
  </section>;
}

export default function App() {
  const [trainingOpen, setTrainingOpen] = useState(false);
  const [trainingMounted,setTrainingMounted]=useState(false);
  const [draft,setDraft] = useState<Result|null>(null);
  const [draftBusy,setDraftBusy] = useState(false);
  const [modelInfo,setModelInfo] = useState<ModelInfo|null>(null);
  const [infoError,setInfoError] = useState('');
  const [catalogVersion, setCatalogVersion] = useState(0);
  const wantedModel = useRef('');
  const [runs, setRuns] = useState<RunList | null>(null);
  const [run, setRun] = useState('');
  const [models, setModels] = useState<Model[]>([]);
  const [modelId, setModelId] = useState('');
  const [mistakes, setMistakes] = useState<Mistake[]>([]);
  const [feedbackMessage, setFeedbackMessage] = useState('');
  const [mistakeId, setMistakeId] = useState<number | null>(null);
  const [example, setExample] = useState<Example | null>(null);
  const [marked, setMarked] = useState<number[]>([]);
  const [intentMode, setIntentMode] = useState<'region' | 'sketch'>('region');
  const [sketchPixels, setSketchPixels] = useState<number[] | null>(null);
  const [sketchBrush, setSketchBrush] = useState<'ink' | 'remove'>('ink');
  const [brush, setBrush] = useState<'paint' | 'erase'>('paint');
  const [selectedId, setSelectedId] = useState<number | null>(null);
  const [showOnlyMatched, setShowOnlyMatched] = useState(true);
  const [family, setFamily] = useState<Family | null>(null);
  const [atlas, setAtlas] = useState<Atlas | ConceptAtlas | null>(null);
  const [sampleSeed, setSampleSeed] = useState(0);
  const [loading, setLoading] = useState('');
  const [error, setError] = useState('');

  useEffect(() => {
    api.runs().then(result => { setRuns(result); setRun(result.runs.includes('pilot_002') ? 'pilot_002' : result.runs[0] ?? ''); })
      .catch(e => setError(`Cannot connect to backend: ${String(e.message)}`));
  }, []);

  useEffect(() => {
    setModels([]); setModelId(''); setMistakes([]); setFeedbackMessage(''); setMistakeId(null);
    setExample(null); setAtlas(null); setMarked([]); setSketchPixels(null); setSelectedId(null); setFamily(null); setSampleSeed(0);
    if (!run) return;
    let active = true;
    setLoading(run.startsWith('notebook--') ? 'Preparing saved tree and revision candidates...' : 'Loading available models...'); setError('');
    api.models(run).then(result => {
      if (!active) return;
      setModels(result.models);
      setModelId(result.models.find(m => m.id === wantedModel.current)?.id ?? result.models.find(m => m.task === '3_vs_8' && m.grid === 7)?.id ?? result.models[0]?.id ?? '');
      wantedModel.current = '';
    }).catch(e => { if (active) setError(String(e.message)); })
      .finally(() => { if (active) setLoading(''); });
    return () => { active = false; };
  }, [run, catalogVersion]);

  useEffect(() => {
    setModelInfo(null);setInfoError('');
    if (!run || !modelId) return;
    let active=true;
    api.modelInfo(run,modelId).then(v=>{if(active)setModelInfo(v)}).catch(e=>{if(active)setInfoError(String(e.message))});
    return ()=>{active=false};
  },[run,modelId,catalogVersion]);

  useEffect(() => {
    setMistakes([]); setFeedbackMessage(''); setMistakeId(null); setExample(null); setAtlas(null); setSelectedId(null); setMarked([]); setSketchPixels(null); setFamily(null);
    if (!run || !modelId) return;
    let active = true;
    setError(''); setLoading(runs?.preparedRuns?.includes(run) ? 'Generating revision candidates for the saved ARS model...' : 'Loading feedback examples...');
    api.mistakes(run, modelId).then(result => {
      if (!active) return;
      setMistakes(result.mistakes); setFeedbackMessage(result.message ?? '');
      // A useful default when several alternatives have been discovered.
      const most = [...result.mistakes].sort((a, b) => b.candidateCount - a.candidateCount)[0];
      setMistakeId(most?.index ?? null);
    }).catch(e => { if (active) setError(String(e.message)); })
      .finally(() => { if (active) setLoading(''); });
    return () => { active = false; };
  }, [run, modelId]);

  useEffect(() => {
    setExample(null); setAtlas(null); setSelectedId(null); setFamily(null); setSampleSeed(0); setMarked([]); setSketchPixels(null);
    if (!run || !modelId || mistakeId === null) return;
    let active = true;
    setLoading('Reconstructing the original tree and image...'); setError('');
    api.example(run, modelId, mistakeId).then(result => {
      if (active) setExample(result);
    }).catch(e => { if (active) setError(String(e.message)); })
      .finally(() => { if (active) setLoading(''); });
    return () => { active = false; };
  }, [run, modelId, mistakeId]);

  useEffect(() => {
    setAtlas(null);
    if (!example || !run || !modelId) return;
    let active=true;
    api.atlas(run,modelId,example.index).then(value=>{if(active)setAtlas(value);})
      .catch(e=>{if(active)setError(`Atlas unavailable: ${String(e.message)}`);});
    return ()=>{active=false;};
  },[run,modelId,example]);

  useEffect(() => {
    setFamily(null);
    if (selectedId === null || !example) return;
    let active = true;
    setLoading('Finding real examples and constructing visual rule families'); setError('');
    api.family(run, modelId, example.index, selectedId, sampleSeed)
      .then(result => { if (active) setFamily(result); })
      .catch(e => { if (active) setError(String(e.message)); })
      .finally(() => { if (active) setLoading(''); });
    return () => { active = false; };
  }, [run, modelId, example, selectedId, sampleSeed]);

  const conceptMode = Boolean(example && example.representation !== 'pixels');
  const sketchGrid = useMemo(() => example && sketchPixels ? encodeDrawnPixels(sketchPixels, example.grid, example.threshold) : example?.booleanPixels ?? [], [example, sketchPixels]);
  const sketchFeatures = useMemo(() => example && conceptMode ? detectorValues(sketchGrid, example.definitions) : sketchGrid, [example, conceptMode, sketchGrid]);
  const sketchChanges = useMemo(() => example ? sketchGrid.flatMap((v, i) => v !== example.booleanPixels[i] ? [i] : []) : [], [example, sketchGrid]);
  const activeMarks = intentMode === 'region' ? marked : sketchChanges;
  const changedFeatures = useMemo(() => example ? sketchFeatures.flatMap((v, i) => v !== example.features[i] ? [i] : []) : [], [example, sketchFeatures]);
  const matchingMarks = intentMode === 'sketch' ? changedFeatures : activeMarks;
  const ranked = useMemo(() => rankedCandidates(example?.candidates ?? [], matchingMarks, intentMode === 'sketch'), [example, matchingMarks, intentMode]);
  const visible = matchingMarks.length && showOnlyMatched ? ranked.filter(c => c.overlap > 0) : ranked;
  const selected: Candidate | null = example?.candidates.find(c => c.index === selectedId) ?? null;


  function updateSketch(index: number, mode: 'ink' | 'remove') {
    if (!example) return;
    setSketchPixels(previous => {
      const next = [...(previous ?? example.pixels)];
      const y = Math.floor(index / 28), x = index % 28;
      // A 3×3 stroke is large enough to be usable on 7×7 and 14×14 grids.
      for (let r = Math.max(0, y - 1); r <= Math.min(27, y + 1); r++)
        for (let c = Math.max(0, x - 1); c <= Math.min(27, x + 1); c++)
          next[r * 28 + c] = mode === 'ink' ? 255 : 0;
      return next;
    });
  }

  function updateMark(index: number, mode: 'paint' | 'erase') {
    setMarked(previous => mode === 'paint'
      ? previous.includes(index) ? previous : [...previous, index]
      : previous.filter(i => i !== index));
  }

  async function downloadChoice() {
    if (!example || !selected) return;
    let payload: Record<string, unknown>;
    try {
      const compatible = await api.exportRevision(run, modelId, example.index, selected.index);
      const annotation = exportSelection(run, modelId, example, selected, activeMarks);
      payload = { ...compatible, visual_intent_cells: annotation.visual_intent_cells,
        visual_intent_mode: intentMode,
        ...(intentMode === 'sketch' ? {sketched_features: sketchFeatures} : {}) };
    } catch (e) { setError(`Could not export selected revision: ${String(e)}`); return; }
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url; a.download = `mnist_visual_revision_${example.index}_candidate_${selected.index}.json`;
    a.click(); URL.revokeObjectURL(url);
  }

  async function openTrainedModel(result: Result) {
    const catalog = await api.runs();
    const previous=draft;
    if (!result.run.startsWith('draft--')) throw new Error('Expected unsaved classifier preview');
    setDraft(result);
    wantedModel.current = result.model_id;
    setRuns({...catalog,runs:[result.run,...catalog.runs],preparedRuns:[result.run,...(catalog.preparedRuns??[])]});
    setRun(result.run); setCatalogVersion(v=>v+1); setTrainingOpen(false);
    if(previous && previous.run!==result.run) {
      try {await revisionTrainingRequest('discard',{run:previous.run});} catch { /* old preview is bounded by the backend cache */ }
    }
  }
  async function saveClassifier(){
    if(!draft || draftBusy)return;
    setDraftBusy(true);setError('');
    try{
      const saved=await revisionTrainingRequest<Result>('save',{run:draft.run});
      setDraft(null);
      const catalog=await api.runs();
      wantedModel.current=saved.model_id;setRuns(catalog);setRun(saved.run);setCatalogVersion(v=>v+1);
    }catch(e){setError((e as Error).message)}finally{setDraftBusy(false)}
  }
  async function discardClassifier(){
    if(!draft || draftBusy)return;
    setDraftBusy(true);setError('');
    try{
      await revisionTrainingRequest('discard',{run:draft.run});setDraft(null);
      const catalog=await api.runs();setRuns(catalog);
      if(run===draft.run){setRun(catalog.runs[0]??'');setModelId('');}
      setCatalogVersion(v=>v+1);
    }catch(e){setError((e as Error).message)}finally{setDraftBusy(false)}
  }

  return <main className="app">
    <header className="workbench-header">
      <nav className="row"><button type="button" className={trainingOpen ? "ghost" : ""} onClick={()=>{setTrainingMounted(true);setTrainingOpen(true)}} disabled={trainingOpen||draftBusy}>+ Train new model</button><a href="/concepts">Concepts ↗</a><a href="/ars">ARS ↗</a></nav>
    </header>

    {trainingMounted&&<div hidden={!trainingOpen}><RevisionTraining onTrained={openTrainedModel} onClose={()=>setTrainingOpen(false)}/></div>}
    {draft && <section className="panel rev-draft-bar"><div><strong>Unsaved classifier</strong></div><div className="row"><button disabled={draftBusy||!!loading||trainingOpen} onClick={()=>void saveClassifier()}>Save classifier</button><button className="ghost" disabled={draftBusy||!!loading||trainingOpen} onClick={()=>void discardClassifier()}>Discard</button></div></section>}

    <section className="panel">
      <h2>Model and feedback example</h2>
      <div className="selectors">
        <label> <select value={run} disabled={draftBusy} onChange={e => setRun(e.target.value)}>
          {runs?.runs.map(item => <option key={item} value={item}>{item.startsWith("draft--") ? "Unsaved classifier (preview)" : item.startsWith("notebook--") ? `Notebook · ${item.slice(10)}` : item.startsWith("revision_dictionary_") ? `Dictionary · ${item.slice(20)}` : runs?.preparedRuns?.includes(item) ? `ARS · ${item}` : item}</option>)}
        </select></label>
        <label> <select value={modelId} onChange={e => setModelId(e.target.value)} disabled={!models.length}>
          {models.map(m => <option key={m.id} value={m.id}>{m.scenario ? `[${m.scenario}] ` : ''}{m.task} · {m.representation ?? "pixels"} · {m.grid}×{m.grid} · {m.tree} · {m.feedbackCount} {m.prepared ? "feedback mistakes to search" : "feedback images"}</option>)}
        </select></label>
        <label> <select value={mistakeId ?? ''} disabled={!mistakes.length} onChange={e => setMistakeId(Number(e.target.value))}>
          {mistakes.map(m => <option key={m.index} value={m.index}>#{m.index} · {m.candidateCount} revisions {m.complete ? '' : '· incomplete search'}</option>)}
        </select></label>
      </div>
      {runs && !runs.runs.length && <p className="err">No saved model or experiment found in {runs.location}.</p>}
      {modelInfo && <div className="rev-model-info">
        <div className="rev-model-metrics">
          <div><small>Validation accuracy</small><strong>{(100*modelInfo.validationAccuracy).toFixed(2)}%</strong></div>
          <div><small>Actual depth / maximum</small><strong>{modelInfo.actualDepth} / {modelInfo.requestedDepth??'∞'}</strong></div>
          <div><small>Tree leaves</small><strong>{modelInfo.leaves}</strong></div>
          <div><small>Full validation mistakes</small><strong>{modelInfo.validationMistakes} / {modelInfo.validationSize}</strong></div>
        </div>
        {modelInfo.feedbackSize!==undefined && <p className="muted">Feedback reservoir: {modelInfo.feedbackMistakes} mistakes among {modelInfo.feedbackSize} images (search limit {modelInfo.feedbackLimit}); {mistakes.length} revision examples available{loading?' so far':''}.</p>}
        <details><summary>Training diagnostics</summary><p>Training accuracy: {(modelInfo.trainAccuracy*100).toFixed(2)}% · Training images: {modelInfo.trainSize} · Features used: {modelInfo.usedFeatures} / {modelInfo.features} ({modelInfo.varyingFeatures} vary on training data) · Minimum leaf size: {modelInfo.minLeaf} · Pruning α: {modelInfo.pruningAlpha}</p>
        <p>Positive fraction: training {(100*modelInfo.trainPositiveFraction).toFixed(1)}%, validation {(100*modelInfo.validationPositiveFraction).toFixed(1)}%.</p>
        {modelInfo.trainRepresentationCeiling!==undefined&&<p>Distinct training concept signatures: {modelInfo.distinctTrainSignatures} · Maximum achievable training accuracy with these signatures: {(100*modelInfo.trainRepresentationCeiling).toFixed(2)}%. </p>}
       </details>
      </div>}
      {infoError&&<p className="muted">Model summary unavailable: {infoError}</p>}
      {loading && <p className="muted loading">{loading}</p>}
      {feedbackMessage && !loading && <p className="muted">{feedbackMessage}</p>}
      {error && <p className="err" role="alert">{error}</p>}
      {!loading && !error && modelId && !mistakes.length && !feedbackMessage && <p className="muted">No feedback examples with revision candidates.</p>}
    </section>

    {example && <>
      {example.scenarioDetails && <section className="panel">
        <h2>Controlled rule-failure experiment</h2>
        <p>{example.scenarioDetails.description}</p>
        <p className="muted">{example.scenarioDetails.warning}</p>
        {example.scenarioDetails.train_digits && <p className="muted">Training digits: {example.scenarioDetails.train_digits.join(', ')} · Unseen: {example.scenarioDetails.unseen_digits?.join(', ')}</p>}
      </section>}
      {atlas && "featureRows" in atlas && <ConceptAtlasPanel key={`${run}/${modelId}`} atlas={atlas}/>}
      {atlas && !("featureRows" in atlas) && <AtlasPanel atlas={atlas} desired={example.desired} onMarkCells={indices=>{
        setIntentMode('region'); setMarked(indices); setShowOnlyMatched(true);
      }}/>}
      <section className="panel">
        <h2>Region you want the model to reconsider</h2>
        <div className="wide-two">
          <div className="image-workbench">
            <ImageTile pixels={example.pixels} grid={example.grid} title="Original MNIST image"/>
            <OriginalImage booleanPixels={intentMode === "region" ? example.booleanPixels : undefined} pixels={intentMode === 'sketch' ? (sketchPixels ?? example.pixels) : example.pixels}
              grid={example.grid} marked={activeMarks} blockers={selected?.removed ?? []}
              brush={intentMode === 'sketch' ? sketchBrush : brush}
              onMark={intentMode === 'region' ? updateMark : undefined}
              onPixel={intentMode === 'sketch' ? updateSketch : undefined}/>
            <p className="muted">Blue = your intention {intentMode === 'sketch' ? '(Boolean features changed by sketch)' : '(marked region)'}. Orange outline = the selected revision's blocking conditions.</p>
          </div>
          <div className="toolbox">
            <dl className="small-kv"><dt>Predicted</dt><dd>{example.predicted}</dd><dt>Correction requested</dt><dd>{example.desired}</dd>
              <dt>Grid</dt><dd>{example.grid} x {example.grid}</dd><dt>Minimum disagreement</dt><dd>{example.distance} Boolean conditions</dd></dl>
            <div className="row" role="group" aria-label="Interaction mode">
              <button className={intentMode === 'region' ? '' : 'ghost'} onClick={() => setIntentMode('region')}>Highlight region</button>
              <button className={intentMode === 'sketch' ? '' : 'ghost'} onClick={() => setIntentMode('sketch')}>Edit digit shape</button>
            </div>
            {intentMode === 'region' ? <div className="row" role="group" aria-label="Region brush">
              <button onClick={() => setBrush('paint')} className={brush === 'paint' ? '' : 'ghost'}>Mark</button>
              <button onClick={() => setBrush('erase')} className={brush === 'erase' ? '' : 'ghost'}>Unmark</button>
              <button className="ghost" onClick={() => setMarked([])} disabled={!marked.length}>Clear</button>
            </div> : <div className="row" role="group" aria-label="Digit editor brush">
              <button className={sketchBrush === 'ink' ? '' : 'ghost'} onClick={() => setSketchBrush('ink')}>Draw ink</button>
              <button className={sketchBrush === 'remove' ? '' : 'ghost'} onClick={() => setSketchBrush('remove')}>Erase ink</button>
              <button className="ghost" onClick={() => setSketchPixels(null)} disabled={!sketchPixels}>Reset image</button>
            </div>}
            <p><strong>{activeMarks.length}</strong> Boolean cells {intentMode === 'region' ? 'marked' : 'changed by the sketch'}.</p>
            {intentMode === 'sketch' && conceptMode && <p>{changedFeatures.length} feature activations changed.</p>}
            {intentMode === 'sketch' && <div className="row"><ImageTile pixels={example.pixels} grid={example.grid} title="Original MNIST image"/><ImageTile grid={example.grid} features={sketchGrid} title="Sketch after binarization"/></div>}
            <p className="muted">Region selection matches template cells. Sketch selection matches changed feature activations.</p>
            <p className="muted"></p>
            {!example.complete && <p className="notice"></p>}
          </div>
        </div>
      </section>

      <section className="panel">
        <h2>Choose among the revisions that match your intention</h2>
        <div className="row between">
          <label className="checkbox"><input type="checkbox" checked={showOnlyMatched} onChange={e => setShowOnlyMatched(e.target.checked)}/> Only matching</label>
        </div>
        
        <div className="candidates">
          {visible.map(c => <button key={c.index} className={`candidate-card ${selectedId === c.index ? 'chosen' : ''}`}
            onClick={() => {setSelectedId(c.index); setSampleSeed(0);}} aria-pressed={selectedId === c.index}>
            <strong>Revision {c.index}</strong>
            <span>{c.removed.length} blocking condition{c.removed.length !== 1 ? 's' : ''} removed</span>
            <span>{c.kept.length} remaining condition{c.kept.length !== 1 ? 's' : ''}</span>
            {matchingMarks.length > 0 && <span className={c.overlap ? 'ok' : 'muted'}>{c.overlap} marked condition{c.overlap !== 1 ? 's' : ''} matched</span>}
            <span className="muted">{c.removed.map(l => l.name ?? `(${l.row},${l.col})`).join(' ')}</span>
          </button>)}
        </div>
      </section>

      {selected && <section className="panel">
        <h2>Understand what revision {selected.index} means</h2>
        {conceptMode ? <p className="muted">Blue: template ink. Orange: template blank or removed detector outline. Dashed: required inactive. Inactive does not mean all template cells are blank.</p> : <ConditionLegend/>}
        <div className="rule-compare">
          <div><h3>Original desired-class reason</h3>
            {conceptMode ? <ConceptReason example={example} terms={selected.source} removed={selected.removed}/> : <RuleGrid grid={example.grid} terms={selected.source} removed={selected.removed}/>}
            
          </div>
          <div><h3>After minimal weakening</h3>
            {conceptMode ? <ConceptReason example={example} terms={selected.kept}/> : <RuleGrid grid={example.grid} terms={selected.kept}/>}
           
          </div>
        </div>
        
        {family && <>
          <div className="section-divider"/>
          <h2>Family of images described by this reason</h2>
          <div className="gallery-columns">
            <Gallery grid={example.grid} title="Real examples satisfying the original reason"
              description={`${family.realOriginalCount} matches among unlabeled training images`}
              examples={family.realOriginal}/>
            <Gallery grid={example.grid} title="Real examples newly satisfying the weakened reason"
              description={`${family.realNewlyAllowedCount} training images match the weakened reason but not the original`}
              examples={family.realNewlyAllowed}/>
          </div>
          {conceptMode ? <p className="muted">Synthetic feature assignments are not shown: overlapping concepts may make them unrealizable as images.</p> : <>
          <div className="row between"><h3>More possible shapes: synthetic Boolean completions</h3>
          </div>
          
          <div className="gallery-columns">
            <Gallery grid={example.grid} title="Patterns constrained by original reason"
              description=""
              examples={family.syntheticOriginal.map(features => ({ features }))} synthetic/>
            <Gallery grid={example.grid} title="Patterns allowed only after weakening"
              description=""
              examples={family.syntheticRelaxed.map(features => ({ features }))} synthetic/>
          </div>
          </>}
        </>}
        {selectedId !== family?.candidateIndex && <p className="muted">Loading rule-family examples...</p>}
        <div className="section-divider"/>
        <button onClick={downloadChoice}>Export selected revision</button>
      </section>}
    </>}
    
  </main>;
}
