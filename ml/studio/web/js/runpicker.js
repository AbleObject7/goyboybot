// Shared by the result screens: choose which finished run to look at.
import { state, set } from './state.js';
import { api } from './api.js';
import { h, emptyState, fmt } from './util.js';
import { refreshRuns } from './actions.js';

const cache = new Map();
export async function part(runId, name) {
  const key = `${runId}|${name}`;
  if (cache.has(key)) return cache.get(key);
  const value = await api.part(runId, name);
  const run = state.runs.find((r) => r.run_id === runId);
  if (run && run.status !== 'running') cache.set(key, value);
  return value;
}

/** Returns {runs, runId} or null if there are no runs yet (an empty state is rendered into root). */
export async function pickRun(root, ctx) {
  const runs = (await refreshRuns()).filter((r) => r.status !== 'running');
  if (!runs.length) {
    root.append(emptyState('No runs yet', 'Train a model first and its results will appear here.', h('button', { class: 'btn primary', onClick: () => ctx.navigate('training') }, 'Go to Training')));
    return null;
  }
  const runId = runs.some((r) => r.run_id === state.runId) ? state.runId : runs[0].run_id;
  set({ runId });
  return { runs, runId };
}

export function runSelect(runs, runId, onChange) {
  return h('label', { class: 'row small muted' }, 'Run ',
    h('select', { 'aria-label': 'Run', onChange: (e) => { set({ runId: e.target.value }); onChange(e.target.value); } },
      ...runs.map((r) => h('option', { value: r.run_id, selected: r.run_id === runId }, `${r.run_id} · ${r.status} · ${fmt.time(r.created_at)}`))));
}
