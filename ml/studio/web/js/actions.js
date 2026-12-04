// Calls that several screens share. They only forward to the API and store the answer.
import { api } from './api.js';
import { state, set } from './state.js';
import { h, icon } from './util.js';

export async function refreshRuns() {
  const runs = await api.runs();
  set({ runs });
  return runs;
}

export async function refreshRunCount() {
  if (!state.datasetPath) { set({ runCount: null, datasetHash: null }); return; }
  try {
    const r = await api.runCount({ path: state.datasetPath });
    set({ runCount: r.count, datasetHash: r.dataset_hash });
  } catch { /* counter is informational */ }
}

/** Run the readiness check for the current dataset and config; also fetches per-feature display info. */
export async function runCheck({ withProfile = true } = {}) {
  if (!state.datasetPath) return null;
  const check = await api.check(state.datasetPath, state.config);
  set({ check });
  if (withProfile && !state.profile) {
    try { set({ profile: (await api.profile(state.datasetPath)).features || {} }); } catch { set({ profile: {} }); }
  }
  return check;
}

export const OVERFIT_NOTE = 'Every run is another lottery ticket: the more runs on the same data, the more likely one of them looks good by luck alone.';

/** The visible run counter with the overfitting reminder (rigor rule). */
export function runCounterNote(compact = false, n = state.runCount) {
  const label = n == null ? 'No dataset yet' : `${n} ${n === 1 ? 'run' : 'runs'} so far on this dataset`;
  if (compact) {
    return h('span', { class: `pill ${n >= 10 ? 'warn' : ''}`, title: OVERFIT_NOTE }, h('span', { html: icon('info') }), label);
  }
  return h('div', { class: 'note', role: 'note' }, h('span', { html: icon('alert') }),
    h('div', {}, h('b', {}, label + '. '), OVERFIT_NOTE));
}
