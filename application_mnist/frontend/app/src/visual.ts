import type { Candidate } from './types';

export function rankedCandidates(candidates: Candidate[], marked: number[], featureIndices = false) {
  const selected = new Set(marked);
  return candidates.map(c => ({ ...c, overlap: c.removed.filter(l => featureIndices ? selected.has(l.index) : (l.cells ?? [[l.index, l.requiresInk]]).some(([i]) => selected.has(i))).length }))
    .sort((a, b) => b.overlap - a.overlap || a.removed.length - b.removed.length || a.index - b.index);
}

export function initialGrid(features: number[], grid: number) {
  return features.length === grid * grid;
}

export function exportSelection(run: string, modelId: string, example: { index: number; split: string; grid: number; desiredBinary: number },
  candidate: Candidate, marked: number[]) {
  return {
    kind: 'mnist_unary_visual_selection', version: 1,
    run, model_id: modelId, feedback_split: example.split, mistake_index: example.index,
    grid: example.grid, desired_label: example.desiredBinary,
    revision: example.desiredBinary === 1 ? 'Delta OR rho' : 'Delta AND NOT rho',
    source_reason: candidate.source.map(l => [l.index, l.requiresInk]),
    weakened_reason: candidate.kept.map(l => [l.index, l.requiresInk]),
    removed_literals: candidate.removed.map(l => [l.index, l.requiresInk]),
    visual_intent_cells: [...marked].sort((a, b) => a - b).map(i => [Math.floor(i / example.grid), i % example.grid]),
    note: 'Export of a selected EXISTING minimal revision, not a modified MNIST dataset or refitted tree.',
  };
}

// Same block-mean encoding as application_mnist/data/features.py.
export function encodeDrawnPixels(pixels: number[], grid: number, threshold: number) {
  if (pixels.length !== 784 || 28 % grid !== 0) throw new Error('Invalid 28×28 input');
  const size = 28 / grid;
  const output: number[] = [];
  for (let row = 0; row < grid; row++) for (let col = 0; col < grid; col++) {
    let total = 0;
    for (let r = 0; r < size; r++) for (let c = 0; c < size; c++)
      total += pixels[(row * size + r) * 28 + col * size + c];
    output.push(total / (size * size * 255) > threshold ? 1 : 0);
  }
  return output;
}
