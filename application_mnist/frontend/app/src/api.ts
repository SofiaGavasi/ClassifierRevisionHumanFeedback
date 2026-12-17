import type { Atlas, ConceptAtlas, Example, Family, Mistake, Model, ModelInfo, RunList } from './types';

async function get<T>(path: string, params: Record<string, string | number> = {}): Promise<T> {
  const query = new URLSearchParams(Object.entries(params).map(([k, v]) => [k, String(v)]));
  const response = await fetch(`/api/${path}${query.size ? '?' + query.toString() : ''}`);
  if (!response.ok) {
    let detail = `HTTP ${response.status}`;
    try { const body = await response.json(); detail = String(body.detail ?? detail); } catch { /* use status */ }
    throw new Error(detail);
  }
  return response.json();
}

export const api = {
  runs: () => get<RunList>('runs'),
  models: (run: string) => get<{ models: Model[] }>('models', { run }),
  modelInfo: (run:string, model_id:string) => get<ModelInfo>('model-info', {run,model_id}),
  mistakes: (run: string, model_id: string) => get<{ mistakes: Mistake[]; message?: string }>('mistakes', { run, model_id }),
  example: (run: string, model_id: string, mistake_index: number) => get<Example>('example', { run, model_id, mistake_index }),
  atlas: (run: string, model_id: string, mistake_index: number) => get<Atlas | ConceptAtlas>('atlas', { run, model_id, mistake_index }),
  family: (run: string, model_id: string, mistake_index: number, candidate_index: number, sample_seed = 0) =>
    get<Family>('family', { run, model_id, mistake_index, candidate_index, sample_seed }),
  exportRevision: (run: string, model_id: string, mistake_index: number, candidate_index: number) =>
    get<Record<string, unknown>>('revision-export', { run, model_id, mistake_index, candidate_index }),
};
