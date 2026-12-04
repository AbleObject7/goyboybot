// One small shared store. Persisted per tab (sessionStorage) so a reload keeps the dataset and settings.
export const state = {
  info: null, schema: [], defaults: null, config: null,
  datasetPath: null, datasetName: null, check: null, profile: null, runCount: null,
  runs: [], runId: null,
};
const listeners = new Set();
const KEEP = ['datasetPath', 'datasetName', 'config', 'runId'];

export function restore() {
  try {
    const saved = JSON.parse(sessionStorage.getItem('studio-state') || '{}');
    for (const k of KEEP) if (saved[k] !== undefined) state[k] = saved[k];
  } catch { /* storage may be unavailable */ }
}
export function set(patch) {
  Object.assign(state, patch);
  try { sessionStorage.setItem('studio-state', JSON.stringify(Object.fromEntries(KEEP.map((k) => [k, state[k]])))); } catch { /* ignore */ }
  listeners.forEach((fn) => fn(state));
}
export const subscribe = (fn) => { listeners.add(fn); return () => listeners.delete(fn); };

export const getPath = (obj, key) => key.split('.').reduce((o, k) => (o == null ? undefined : o[k]), obj);
export function setPath(obj, key, value) {
  const parts = key.split('.');
  let node = obj;
  for (const p of parts.slice(0, -1)) node = node[p] ??= {};
  node[parts.at(-1)] = value;
  return obj;
}
export const clone = (o) => JSON.parse(JSON.stringify(o));
