import { api } from '../api.js';
import { state, set, getPath, setPath, clone } from '../state.js';
import { h, icon, toast, fmt, dur, CLASS_COLOR, PALETTE } from '../util.js';
import { runCheck, refreshRunCount, runCounterNote } from '../actions.js';

const d3 = window.d3;
const KIND = {
  continuous: { label: 'continuous number', color: PALETTE[0] },
  count: { label: 'count / integer', color: PALETTE[1] },
  flag: { label: 'yes/no flag', color: PALETTE[2] },
  other: { label: 'other', color: PALETTE[7] },
};

export function mount(root) {
  const results = h('div', { class: 'grid', style: { marginTop: '18px' } });
  const fileName = h('span', { class: 'pill' });
  const pathInput = h('input', { type: 'text', id: 'path', 'aria-label': 'Path of a training table on the server machine', placeholder: '/path/to/training_table.parquet', value: state.datasetPath || '', style: { flex: '1 1 260px' } });
  const checkBtn = h('button', { class: 'btn primary', onClick: doCheck }, h('span', { html: icon('check') }), 'Check data');
  const fileInput = h('input', { type: 'file', accept: '.parquet', hidden: true, 'aria-label': 'Choose a Parquet file', onChange: (e) => e.target.files[0] && pick(e.target.files[0]) });
  const zone = h('div', { class: 'dropzone', role: 'group', 'aria-label': 'Drop a Parquet file here' },
    h('span', { html: icon('upload') }),
    h('div', {}, h('b', {}, 'Drag a training table here'), h('div', { class: 'muted small' }, 'one Parquet file, one row per proposed trade')),
    h('button', { class: 'btn', onClick: () => fileInput.click() }, h('span', { html: icon('folder') }), 'Choose a file'), fileInput);
  ['dragenter', 'dragover'].forEach((t) => zone.addEventListener(t, (e) => { e.preventDefault(); zone.classList.add('over'); }));
  ['dragleave', 'drop'].forEach((t) => zone.addEventListener(t, (e) => { e.preventDefault(); zone.classList.remove('over'); }));
  zone.addEventListener('drop', (e) => e.dataTransfer.files[0] && pick(e.dataTransfer.files[0]));

  const demoRow = state.info?.demo_datasets ? h('div', { class: 'row' }, h('span', { class: 'muted small' }, 'No data yet? Try:'),
    h('button', { class: 'chip', onClick: () => demo('good') }, 'a healthy demo table'),
    h('button', { class: 'chip', onClick: () => demo('broken') }, 'a broken demo table')) : null;

  root.append(h('div', { class: 'card' },
    h('h2', {}, '1 · Load a training table'), h('p', { class: 'sub' }, 'Then press Check data. Nothing is trained yet.'),
    zone,
    h('div', { class: 'row', style: { marginTop: '12px' } }, h('label', { for: 'path', class: 'muted small' }, 'or a path on this machine'), pathInput,
      h('button', { class: 'btn', onClick: () => { setDataset(pathInput.value.trim(), pathInput.value.trim().split(/[\\/]/).pop()); } }, 'Use path')),
    h('div', { class: 'row', style: { marginTop: '12px' } }, fileName, demoRow, h('span', { class: 'spacer' }), checkBtn)), results);

  function paintName() {
    fileName.replaceChildren(h('span', { html: icon('dataset') }), state.datasetName || 'no file selected');
    pathInput.value = state.datasetPath || '';
  }
  function setDataset(path, name) {
    if (!path) return;
    set({ datasetPath: path, datasetName: name || path, check: null, profile: null });
    paintName(); results.replaceChildren(); refreshRunCount();
  }
  async function pick(file) {
    try { const r = await api.upload(file); setDataset(r.path, r.name); toast(`Loaded ${r.name}. Press Check data.`); } catch (e) { toast(e.message, 'bad'); }
  }
  async function demo(kind) {
    try { const r = await api.demo(kind); setDataset(r.path, r.name); await doCheck(); } catch (e) { toast(e.message, 'bad'); }
  }
  async function doCheck() {
    if (!state.datasetPath) { toast('Choose a file first.', 'bad'); return; }
    checkBtn.disabled = true; checkBtn.firstChild.replaceWith(h('span', { class: 'spinner' }));
    try {
      set({ profile: null });
      await runCheck();
      await refreshRunCount();
      paintResults();
    } catch (e) { toast(e.message, 'bad'); }
    finally { checkBtn.disabled = false; checkBtn.firstChild.replaceWith(h('span', { html: icon('check') })); }
  }

  function paintResults() {
    const rep = state.check;
    if (!rep) { results.replaceChildren(); return; }
    const s = rep.summary || {};
    const items = [
      ...rep.errors.map((p) => ({ ...p, kind: 'err' })),
      ...rep.warnings.map((p) => ({ ...p, kind: 'warn' })),
    ];
    const nodes = [];
    nodes.push(h('div', { class: 'card' },
      h('div', { class: 'row between' }, h('h2', {}, '2 · What the check found'),
        h('span', { class: `pill ${rep.ok ? 'good' : 'bad'}` }, h('span', { html: icon(rep.ok ? 'check' : 'x') }), rep.ok ? 'Ready to train' : `${rep.errors.length} problem${rep.errors.length === 1 ? '' : 's'} to fix`)),
      h('div', { class: 'stats', style: { margin: '10px 0 14px' } },
        stat(fmt.int(s.rows), 'trades'), stat(fmt.int((s.features || []).length), 'features'),
        stat(s.date_range ? s.date_range.map((d) => d.slice(0, 4)).join('–') : '–', 'years'), stat(fmt.int((s.windows || []).length), 'walk-forward windows')),
      h('div', { class: 'problems' }, items.length ? items.map(problem) : h('div', { class: 'problem ok' }, h('div', { class: 'head' }, h('span', { html: icon('check') }), 'All clear'), h('div', { class: 'fix' }, 'No missing columns, bad labels or broken dates.')))));
    nodes.push(runCounterNote());
    if ((s.features || []).length || (getPath(state.config, 'data.exclude_features') || []).length) nodes.push(featuresCard(s));
    if (Object.keys(s.label_mix_by_year || {}).length) nodes.push(labelCard(s.label_mix_by_year));
    results.replaceChildren(...nodes);
  }

  const stat = (v, l) => h('div', { class: 'stat' }, h('b', {}, v), h('span', {}, l));
  const problem = (p) => h('div', { class: `problem ${p.kind}`, role: p.kind === 'err' ? 'alert' : null },
    h('div', { class: 'head' }, h('span', { html: icon(p.kind === 'err' ? 'x' : 'alert') }), h('span', {}, p.kind === 'err' ? 'Problem' : 'Heads-up'), h('span', { class: 'mono muted' }, p.code)),
    h('div', {}, p.message), h('div', { class: 'fix' }, h('b', {}, 'How to fix: '), p.fix));

  function featuresCard(s) {
    const excluded = () => new Set(getPath(state.config, 'data.exclude_features') || []);
    const names = [...new Set([...(s.features || []), ...excluded()])].sort();
    const prof = state.profile || {};
    const W = Math.max(280, Math.min(880, root.clientWidth - 60)), H = W < 520 ? 560 : 360;
    const nodes = names.map((n) => {
      const p = prof[n] || { coverage: 1, kind: 'other' };
      return { name: n, coverage: p.coverage ?? 1, kind: p.kind || 'other', r: 13 + 30 * Math.pow(p.coverage ?? 1, 2.2), x: W / 2 + (Math.random() - .5) * 200, y: H / 2 + (Math.random() - .5) * 100 };
    });
    const sim = d3.forceSimulation(nodes).force('x', d3.forceX(W / 2).strength(0.035)).force('y', d3.forceY(H / 2).strength(0.07))
      .force('c', d3.forceCollide((d) => d.r + 4).strength(1).iterations(8)).stop();
    for (let i = 0; i < 400; i++) sim.tick();
    const x0 = d3.min(nodes, (d) => d.x - d.r) - 8, x1 = d3.max(nodes, (d) => d.x + d.r) + 8, y0 = d3.min(nodes, (d) => d.y - d.r) - 8, y1 = d3.max(nodes, (d) => d.y + d.r) + 8;
    const svg = d3.create('svg').attr('class', 'chart').attr('viewBox', `${x0} ${y0} ${x1 - x0} ${y1 - y0}`).attr('role', 'group').attr('aria-label', 'Feature bubbles. Press a bubble to include or exclude that feature.');
    const counter = h('span', { class: 'pill' });
    const paintCount = () => { const ex = excluded(); counter.textContent = `${names.length - ex.size} of ${names.length} features included`; };
    const g = svg.selectAll('g.fbubble').data(nodes, (d) => d.name).join('g').attr('class', 'fbubble').attr('tabindex', 0).attr('role', 'button')
      .attr('transform', (d) => `translate(${d.x},${d.y})`);
    g.append('title').text((d) => `${d.name}: ${fmt.pct(d.coverage, 1)} filled, ${KIND[d.kind].label}`);
    g.append('circle').attr('r', 0).attr('fill', (d) => KIND[d.kind].color).attr('fill-opacity', 0.9).attr('stroke', 'var(--text)').attr('stroke-width', 1.5)
      .transition().delay((d, i) => dur(i * 22)).duration(dur(700)).ease(d3.easeElasticOut.amplitude(1).period(0.5)).attr('r', (d) => d.r);
    g.append('text').attr('text-anchor', 'middle').attr('dy', '.35em').style('font-size', (d) => `${Math.max(9, Math.min(13, d.r / 3.4))}px`)
      .text((d) => { const t = d.name.replace(/^f_/, ''); const max = Math.floor(d.r / 4.2); return d.r < 20 ? '' : t.length > max ? t.slice(0, max - 1) + '…' : t; });
    const flip = (d) => {
      const ex = excluded(); ex.has(d.name) ? ex.delete(d.name) : ex.add(d.name);
      const cfg = clone(state.config); setPath(cfg, 'data.exclude_features', [...ex].sort()); set({ config: cfg });
      paint(); paintCount();
    };
    const paint = () => { const ex = excluded(); g.classed('off', (d) => ex.has(d.name)).attr('aria-pressed', (d) => String(!ex.has(d.name))).attr('aria-label', (d) => `${d.name}, ${ex.has(d.name) ? 'excluded' : 'included'}`); };
    g.on('click', (e, d) => flip(d)).on('keydown', (e, d) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); flip(d); } });
    paint(); paintCount();
    return h('div', { class: 'card' },
      h('div', { class: 'row between' }, h('h2', {}, '3 · Features'), counter),
      h('p', { class: 'sub' }, 'Bigger bubble = fewer missing values. Click a bubble to leave that feature out of training (dashed = excluded).'),
      svg.node(),
      h('div', { class: 'legend' }, ...Object.values(KIND).filter((k) => nodes.some((n) => KIND[n.kind] === k)).map((k) => h('span', {}, h('i', { style: { background: k.color } }), k.label))),
      !state.profile || !Object.keys(state.profile).length ? h('p', { class: 'muted small', style: { marginTop: '6px' } }, 'The check report lists feature names only, so all bubbles have the same size here.') : null);
  }

  function labelCard(mix) {
    const years = Object.keys(mix).sort();
    const avg = Object.fromEntries(['target', 'stop', 'timeout'].map((c) => [c, d3.mean(years, (y) => mix[y][c])]));
    const W = Math.max(280, Math.min(640, root.clientWidth - 60)), k = W / 640, H = Math.round(230 * Math.max(k, 0.62));
    const pos = { target: 130 * k, stop: 320 * k, timeout: 510 * k };
    const R = (v) => (20 + Math.sqrt(v) * 100) * k;
    const svg = d3.create('svg').attr('class', 'chart').attr('viewBox', `0 0 ${W} ${H}`).attr('role', 'img');
    const blobs = svg.append('g').attr('filter', 'url(#goo)');
    const classes = ['target', 'stop', 'timeout'];
    blobs.selectAll('circle').data(classes).join('circle').attr('cx', (c) => pos[c]).attr('cy', H / 2).attr('fill', (c) => CLASS_COLOR[c]).attr('fill-opacity', .92).attr('r', 0);
    const labels = svg.selectAll('text.bl').data(classes).join('text').attr('class', 'bub-label bl').attr('x', (c) => pos[c]).attr('y', H / 2).attr('text-anchor', 'middle').style('font-size', `${Math.max(10, Math.round(15 * Math.max(k, .7)))}px`);
    const sel = h('select', { id: 'yr', 'aria-label': 'Year of the label mix', onChange: () => update(sel.value) }, h('option', { value: 'all' }, 'average of all years'), ...years.map((y) => h('option', { value: y }, y)));
    const summary = h('p', { class: 'sr-only muted small' });
    function update(key) {
      const m = key === 'all' ? avg : mix[key];
      blobs.selectAll('circle').transition().duration(dur(750)).ease(d3.easeElasticOut.amplitude(1).period(0.6)).attr('r', (c) => R(m[c]));
      labels.text((c) => `${c} ${fmt.pct(m[c])}`);
      svg.attr('aria-label', `Label mix ${key === 'all' ? 'averaged over years' : key}: ` + classes.map((c) => `${c} ${fmt.pct(m[c])}`).join(', '));
    }
    setTimeout(() => update('all'), 60);
    return h('div', { class: 'card' },
      h('div', { class: 'row between' }, h('h2', {}, '4 · What happened to the trades'), h('label', { class: 'row small muted', for: 'yr' }, 'Show ', sel)),
      h('p', { class: 'sub' }, 'Every trade ends as target (+2 R), stop (−1 R) or timeout. Blob size = share of trades.'), svg.node(), summary);
  }

  paintName(); paintResults();
  return () => {};
}
