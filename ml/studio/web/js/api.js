// The only file that talks to the server. Everything else calls these functions.
async function request(url, opts = {}) {
  const res = await fetch(url, opts);
  if (!res.ok) {
    let msg = res.statusText;
    try { const body = await res.json(); msg = typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail ?? body); } catch { /* keep status text */ }
    const err = new Error(msg); err.status = res.status; throw err;
  }
  const type = res.headers.get('content-type') || '';
  return type.includes('json') ? res.json() : res.text();
}
const post = (url, body) => request(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
const upload = (url, file) => { const f = new FormData(); f.append('file', file); return request(url, { method: 'POST', body: f }); };

export const api = {
  info: () => request('/api/info'),
  schema: () => request('/api/schema'),
  defaultConfig: () => request('/api/config/default'),
  loadConfig: (file) => upload('/api/config/load', file),
  saveConfig: (config, name) => post('/api/config/save', { config, name }),
  upload: (file) => upload('/api/dataset/upload', file),
  demo: (kind) => request(`/api/dataset/demo/${kind}`, { method: 'POST' }),
  check: (data_path, config) => post('/api/check', { data_path, config }),
  profile: (path) => post('/api/dataset/profile', { path }),
  runCount: ({ hash, path }) => request('/api/run_count?' + new URLSearchParams(hash ? { dataset_hash: hash } : { data_path: path })),
  train: (data_path, config) => post('/api/train', { data_path, config }),
  active: () => request('/api/training/active'),
  cancel: (id) => request(`/api/runs/${id}/cancel`, { method: 'POST' }),
  runs: () => request('/api/runs'),
  events: (id) => request(`/api/runs/${id}/events`),
  part: (id, part) => request(`/api/runs/${id}/data/${part}`),
};

export function openRunSocket(runId, onEvent, onClose) {
  const proto = location.protocol === 'https:' ? 'wss' : 'ws';
  const ws = new WebSocket(`${proto}://${location.host}/ws/runs/${encodeURIComponent(runId)}`);
  ws.onmessage = (m) => onEvent(JSON.parse(m.data));
  ws.onclose = (e) => onClose && onClose(e);
  return ws;
}
