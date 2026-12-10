import { api } from '../api.js';
import { state, set, getPath } from '../state.js';
import { h, icon, fmt, toast, emptyState } from '../util.js';
import { refreshRuns } from '../actions.js';

const d3 = window.d3;
const STATUS = { completed: ['good', 'check'], cancelled: ['warn', 'stop'], failed: ['bad', 'x'], running: ['warn', 'play'] };

export async function mount(root, ctx) {
  let runs = await refreshRuns(), picked = [];
  const list = h('div', { class: 'runs' }), compare = h('div');
  root.append(h('div', { class: 'grid' }, h('div', { class: 'card' }, h('div', { class: 'row between' }, h('div', {}, h('h2', {}, 'Every run'), h('p', { class: 'sub' }, 'Pick two to compare them side by side. Cancelled runs are kept too: nothing runs off the record.')),
    h('button', { class: 'btn', onClick: async () => { runs = await refreshRuns(); paint(); } }, h('span', { html: icon('reset') }), 'Refresh')), list), compare));

  function paint() {
    if (!runs.length) { list.replaceChildren(emptyState('No runs yet', 'Every training you start from the Studio is recorded here.', h('button', { class: 'btn primary', onClick: () => ctx.navigate('training') }, 'Start one'))); return; }
    list.replaceChildren(...runs.map((r) => {
      const [kind, ic] = STATUS[r.status] || ['', 'info'], on = picked.includes(r.run_id);
      return h('div', { class: `run ${on ? 'sel' : ''}` },
        h('div', { class: 'row between' }, h('span', { class: `pill ${kind}` }, h('span', { html: icon(ic) }), r.status),
          h('label', { class: 'row small', style: { gap: '6px', cursor: 'pointer' } }, 'compare', h('span', { class: 'toggle' }, h('input', { type: 'checkbox', checked: on, 'aria-label': `Compare run ${r.run_id}`, onChange: (e) => togglePick(r.run_id, e.target.checked) }), h('span')))),
        h('div', { class: 'id mono' }, r.run_id), h('div', { class: 'muted small' }, fmt.time(r.created_at), ' · ', (r.dataset_path || '').split(/[\\/]/).pop(), ' · ', (r.models || []).join(', ')),
        h('div', {}, headline(r.headline)),
        h('div', { class: 'row' },
          h('button', { class: 'btn', disabled: r.status === 'running', onClick: () => { set({ runId: r.run_id }); ctx.navigate('money'); } }, 'Open results'),
          h('button', { class: 'btn', onClick: () => { location.hash = `#/training?replay=${encodeURIComponent(r.run_id)}`; } }, h('span', { html: icon('play') }), 'Replay'),
          h('a', { class: 'chip', href: `/api/runs/${encodeURIComponent(r.run_id)}/report`, target: '_blank', rel: 'noopener' }, 'report')));
    }));
  }
  const headline = (hl) => (typeof hl === 'string' ? hl : hl && typeof hl === 'object' ? Object.entries(hl).map(([k, v]) => `${k}: ${typeof v === 'number' ? +v.toFixed(3) : v}`).join(' · ') : '');
  function togglePick(id, on) {
    picked = on ? [...picked.filter((x) => x !== id), id].slice(-2) : picked.filter((x) => x !== id);
    paint(); paintCompare();
  }

  const flat = (o, p = '') => Object.entries(o || {}).flatMap(([k, v]) => (v && typeof v === 'object' && !Array.isArray(v) ? flat(v, `${p}${k}.`) : [[`${p}${k}`, JSON.stringify(v)]]));
  async function paintCompare() {
    if (picked.length < 2) { compare.replaceChildren(picked.length ? h('p', { class: 'muted' }, 'Pick one more run to compare.') : ''); return; }
    compare.replaceChildren(h('div', { class: 'card' }, h('div', { class: 'spinner' })));
    try {
      const data = await Promise.all(picked.map(async (id) => ({ run: runs.find((r) => r.run_id === id), config: await api.part(id, 'config'), metrics: await api.part(id, 'metrics'), eco: await api.part(id, 'economic') })));
      const cfgs = data.map((d) => Object.fromEntries(flat(d.config)));
      const keys = [...new Set(cfgs.flatMap((c) => Object.keys(c)))].filter((k) => cfgs[0][k] !== cfgs[1][k]);
      const col = (d) => {
        const byModel = d3.rollups(d.metrics || [], (v) => ({ ll: d3.mean(v, (x) => x.logloss), br: d3.mean(v, (x) => x.brier), auc: d3.mean(v, (x) => x.auc_target) }), (x) => x.model);
        return h('div', { class: 'card' }, h('h3', { class: 'mono' }, d.run.run_id), h('p', { class: 'muted small' }, `${d.run.status} · ${fmt.time(d.run.created_at)}`),
          h('h3', { style: { margin: '10px 0 4px' } }, 'Prediction quality (mean over windows)'),
          h('table', { class: 't' }, h('tr', {}, ...['model', 'log loss', 'Brier', 'AUC'].map((x) => h('th', {}, x))), ...byModel.map(([m, v]) => h('tr', {}, h('td', {}, m), h('td', {}, v.ll.toFixed(4)), h('td', {}, v.br.toFixed(4)), h('td', {}, v.auc.toFixed(3))))),
          h('h3', { style: { margin: '12px 0 4px' } }, 'Economic test'),
          Object.keys(d.eco || {}).length ? h('table', { class: 't' }, h('tr', {}, ...['model', 'avg R', 'percentile', '95% CI'].map((x) => h('th', {}, x))),
            ...Object.entries(d.eco).map(([m, e]) => h('tr', {}, h('td', {}, m), h('td', {}, fmt.signed(e.avg_r)), h('td', {}, `${Math.round(e.percentile)}th of ${(e.random_k || []).length}`), h('td', {}, `${fmt.signed(e.ci_low)} … ${fmt.signed(e.ci_high)}`)))) : h('p', { class: 'muted small' }, 'No economic result (cancelled).'));
      };
      compare.replaceChildren(h('div', { class: 'compare' }, ...data.map(col)),
        h('div', { class: 'card', style: { marginTop: '14px' } }, h('h2', {}, 'What was different in the settings'), keys.length
          ? h('table', { class: 't' }, h('tr', {}, h('th', {}, 'setting'), ...picked.map((id) => h('th', { class: 'mono' }, id.slice(-6)))), ...keys.map((k) => h('tr', {}, h('td', { class: 'mono' }, k), ...cfgs.map((c) => h('td', { class: 'diff' }, c[k] ?? '–')))))
          : h('p', { class: 'muted' }, 'The two runs used identical settings.')));
    } catch (e) { toast(e.message, 'bad'); compare.replaceChildren(); }
  }

  paint();
  const poll = setInterval(async () => { if (runs.some((r) => r.status === 'running')) { runs = await refreshRuns(); paint(); } }, 3000);
  return () => clearInterval(poll);
}
