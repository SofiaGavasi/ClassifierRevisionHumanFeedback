import { useEffect, useRef, type PointerEvent } from 'react';
import type { Literal } from './types';

type OriginalImageProps = {
  pixels: number[]; booleanPixels?: number[]; grid: number; marked: number[]; blockers: Literal[];
  brush?: 'paint' | 'erase' | 'ink' | 'remove';
  onMark?: (index: number, mode: 'paint' | 'erase') => void;
  onPixel?: (index: number, mode: 'ink' | 'remove') => void;
};

export function OriginalImage({ pixels, booleanPixels, grid, marked, blockers, brush = 'paint', onMark, onPixel }: OriginalImageProps) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const canvas = ref.current;
    if (!canvas || pixels.length !== 784) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    const offscreen = document.createElement('canvas');
    offscreen.width = offscreen.height = 28;
    const source = offscreen.getContext('2d');
    if (!source) return;
    const bitmap = source.createImageData(28, 28);
    pixels.forEach((v, i) => { bitmap.data[i * 4] = v; bitmap.data[i * 4 + 1] = v;
      bitmap.data[i * 4 + 2] = v; bitmap.data[i * 4 + 3] = 255; });
    source.putImageData(bitmap, 0, 0);
    ctx.clearRect(0, 0, 280, 280);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(offscreen, 0, 0, 280, 280);
    const step = 280 / grid;
    if (booleanPixels) booleanPixels.forEach((v,i) => {ctx.fillStyle = v ? '#fff' : '#111'; ctx.fillRect(i%grid*step, Math.floor(i/grid)*step,step,step);});
    ctx.fillStyle = 'rgba(42, 111, 219, 0.38)';
    marked.forEach(i => ctx.fillRect((i % grid) * step, Math.floor(i / grid) * step, step, step));
    ctx.strokeStyle = 'rgba(255,255,255,.16)'; ctx.lineWidth = 0.7;
    for (let k = 1; k < grid; k++) { ctx.beginPath(); ctx.moveTo(k * step, 0); ctx.lineTo(k * step, 280); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(0, k * step); ctx.lineTo(280, k * step); ctx.stroke(); }
    ctx.lineWidth = 2.5; ctx.strokeStyle = '#e6a14a';
    blockers.forEach(l => (l.cells ?? [[l.index, l.requiresInk]]).forEach(([i]) => ctx.strokeRect(i%grid * step + 1.5, Math.floor(i/grid) * step + 1.5, step - 3, step - 3)));
  }, [pixels, booleanPixels, grid, marked, blockers]);

  function onPointer(e: PointerEvent<HTMLCanvasElement>) {
    if (!onMark && !onPixel) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const col = Math.floor((e.clientX - rect.left) / rect.width * grid);
    const row = Math.floor((e.clientY - rect.top) / rect.height * grid);
    if (onPixel) {
      const x = Math.floor((e.clientX - rect.left) / rect.width * 28);
      const y = Math.floor((e.clientY - rect.top) / rect.height * 28);
      if (x >= 0 && x < 28 && y >= 0 && y < 28) onPixel(y * 28 + x, brush as 'ink' | 'remove');
    } else if (col >= 0 && col < grid && row >= 0 && row < grid) onMark?.(row * grid + col, brush as 'paint' | 'erase');
  }
  return <canvas ref={ref} width={280} height={280} className={`original-image ${onMark || onPixel ? 'editable-image' : ''}`}
    aria-label="Original handwritten digit; blue painted cells are spatial intentions, orange outlines are conditions a chosen revision removes"
    onPointerDown={e => { if (!onMark && !onPixel) return; e.currentTarget.setPointerCapture(e.pointerId); onPointer(e); }}
    onPointerMove={e => { if ((onMark || onPixel) && (e.buttons & 1)) onPointer(e); }}
    onPointerUp={e => { if (e.currentTarget.hasPointerCapture(e.pointerId)) e.currentTarget.releasePointerCapture(e.pointerId); }} />;
}

export function RuleGrid({ grid, terms, removed = [] }: { grid: number; terms: Literal[]; removed?: Literal[] }) {
  const map = new Map(terms.map(l => [l.index, l.requiresInk]));
  const removedSet = new Set(removed.map(l => l.index));
  return <div className="rule-grid" style={{ gridTemplateColumns: `repeat(${grid}, 1fr)` }}
    role="img" aria-label={`${grid} by ${grid} rule template: dark is required ink, crossed peach means absent ink, pale gray is unconstrained`}>
    {Array.from({ length: grid * grid }, (_, index) => {
      const val = map.get(index);
      return <div key={index} className={`rule-cell ${val === undefined ? 'free' : val ? 'ink' : 'no-ink'} ${removedSet.has(index) ? 'rule-removed' : ''}`}
        title={`(${Math.floor(index / grid)}, ${index % grid}): ${val === undefined ? 'free' : val ? 'ink required' : 'no ink required'}`} />;
    })}
  </div>;
}

export function ImageTile({ pixels, features, grid, title }: { pixels?: number[]; features?: number[]; grid: number; title?: string }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const canvas = ref.current; if (!canvas) return;
    const ctx = canvas.getContext('2d'); if (!ctx) return;
    const N = pixels ? 28 : grid;
    const values = pixels ?? features;
    if (!values || values.length !== N * N) return;
    const offscreen = document.createElement('canvas'); offscreen.width = N; offscreen.height = N;
    const temp = offscreen.getContext('2d'); if (!temp) return;
    const data = temp.createImageData(N, N);
    values.forEach((v, i) => { const shade = pixels ? v : v * 255;
      data.data[i * 4] = shade; data.data[i * 4 + 1] = shade;
      data.data[i * 4 + 2] = shade; data.data[i * 4 + 3] = 255; });
    temp.putImageData(data, 0, 0);
    ctx.imageSmoothingEnabled = false;
    ctx.fillStyle = '#050505'; ctx.fillRect(0, 0, 120, 120);
    ctx.drawImage(offscreen, 0, 0, 120, 120);
  }, [pixels, features, grid]);
  return <div className="tile"><canvas ref={ref} width={120} height={120} /><span className="tile-title">{title ?? ''}</span></div>;
}
