import { h, dur, fmt, CLASS_COLOR } from '../util.js';
import { pickRun, runSelect, part } from '../runpicker.js';

const d3 = window.d3;
const CLASSES = ['target', 'stop', 'timeout'];

export async function mount(root, ctx) {
  const picked = await pickRun(root, ctx);
  if (!picked) return;
  let { runs, runId } = picked, rows = [], model = null, win = 'pooled';
  const grid = h('div', { class: 'cal-grid' });
  const controls = h('div', { class: 'row' });
  const chips = h('div', { class: 'chips' });
  root.append(h('div', { class: 'grid' }, h('div', { class: 'card' }, controls, h('div', { style: { marginTop: '10px' } }, chips)),
    h('div', { class: 'card' }, h('h2', {}, 'Predicted vs. actual'), h('p', { class: 'sub' }, 'Each dot is a bin of trades with similar predicted probability. On the dashed diagonal = the model is honest. Bigger dot = more trades.'), grid)));

  const svgs = {};
  for (const c of CLASSES) {
    const s = d3.create('svg').attr('class', 'chart').attr('viewBox', '0 0 340 340').attr('role', 'img');
    svgs[c] = s;
    grid.append(h('div', {}, h('h3', { style: { color: CLASS_COLOR[c], marginBottom: '2px' } }, `p(${c})`), s.node()));
  }

  async function load() {
    try { rows = (await part(runId, 'calibration')) || []; } catch { rows = []; }
    const models = [...new Set(rows.map((r) => r.model))];
    model = models.includes(model) ? model : models[0];
    controls.replaceChildren(runSelect(runs, runId, (id) => { runId = id; load(); }),
      models.length > 1 ? h('label', { class: 'row small muted' }, 'Model ', h('select', { 'aria-label': 'Model', onChange: (e) => { model = e.target.value; draw(); } }, ...models.map((m) => h('option', { value: m, selected: m === model }, m)))) : null);
    if (!rows.length) grid.replaceChildren(h('p', { class: 'muted' }, 'This run has no calibration data (for example because it was cancelled early).'));
    draw();
  }
  function draw() {
    if (!rows.length) { chips.replaceChildren(); return; }
    const wins = [...new Set(rows.map((r) => r.window))].sort();
    chips.replaceChildren(h('button', { class: 'chip', 'aria-pressed': String(win === 'pooled'), onClick: () => { win = 'pooled'; draw(); }, title: 'All windows together, weighted by trade count' }, 'pooled'),
      ...wins.map((w) => h('button', { class: 'chip', 'aria-pressed': String(win === w), onClick: () => { win = w; draw(); } }, w)));
    const sub = rows.filter((r) => r.model === model);
    const rScale = d3.scaleSqrt([0, d3.max(sub, (r) => r.count) || 1], [2.5, 7]);
    for (const c of CLASSES) {
      let pts = sub.filter((r) => r.class === c);
      if (win === 'pooled') {
        pts = [...d3.group(pts, (r) => r.bin)].map(([bin, v]) => { const n = d3.sum(v, (r) => r.count) || 1; return { bin, count: n, predicted_mean: d3.sum(v, (r) => r.predicted_mean * r.count) / n, actual_rate: d3.sum(v, (r) => r.actual_rate * r.count) / n }; });
      } else pts = pts.filter((r) => r.window === win);
      const all = pts.flatMap((r) => [r.predicted_mean, r.actual_rate]);        // zoom to what is shown, so the dots spread out
      const span = Math.max(((d3.max(all) || 0.5) - (d3.min(all) || 0)), 0.08);
      const lo = Math.max(0, (d3.min(all) || 0) - span * 0.12), hi = Math.min(1, (d3.max(all) || 0.5) + span * 0.12);   // same range on both axes: the diagonal stays the diagonal
      const m = 44, S = 340, x = d3.scaleLinear([lo, hi], [m, S - 14]), y = d3.scaleLinear([lo, hi], [S - m, 12]);
      const svg = svgs[c];
      svg.attr('aria-label', `Calibration of p(${c}): ${pts.length} bins`);
      if (svg.select('.ax').empty()) {
        svg.append('g').attr('class', 'axis ax gx'); svg.append('g').attr('class', 'axis ax gy');
        svg.append('line').attr('class', 'diag').attr('stroke', 'var(--muted)').attr('stroke-dasharray', '5 5');
        svg.append('text').attr('class', 'axis-label').attr('x', S / 2).attr('y', S - 6).attr('text-anchor', 'middle').text('predicted probability');
        svg.append('text').attr('class', 'axis-label').attr('transform', `translate(11,${S / 2}) rotate(-90)`).attr('text-anchor', 'middle').text('what actually happened');
      }
      const t = d3.transition().duration(dur(650)).ease(d3.easeCubicInOut);
      svg.select('.gx').attr('transform', `translate(0,${S - m})`).transition(t).call(d3.axisBottom(x).ticks(5).tickFormat(d3.format('.0%')));
      svg.select('.gy').attr('transform', `translate(${m},0)`).transition(t).call(d3.axisLeft(y).ticks(5).tickFormat(d3.format('.0%')));
      svg.select('.diag').transition(t).attr('x1', x(lo)).attr('y1', y(lo)).attr('x2', x(hi)).attr('y2', y(hi));
      const sorted = [...pts].sort((a, b) => a.predicted_mean - b.predicted_mean);
      svg.selectAll('circle.dot').data(sorted, (d) => d.bin).join(
        (e) => e.append('circle').attr('class', 'dot').attr('cx', (d) => x(d.predicted_mean)).attr('cy', (d) => y(d.predicted_mean)).attr('r', 0).attr('fill', CLASS_COLOR[c]).attr('fill-opacity', .8).attr('stroke', 'var(--text)').attr('stroke-width', 1)
          .call((s) => s.append('title')),
        (u) => u, (x_) => x_.transition().duration(dur(250)).attr('r', 0).remove())
        .call((s) => s.select('title').text((d) => `predicted ${fmt.pct(d.predicted_mean, 1)} → actual ${fmt.pct(d.actual_rate, 1)} (${d.count} trades)`))
        .transition(t).attr('cx', (d) => x(d.predicted_mean)).attr('cy', (d) => y(d.actual_rate)).attr('r', (d) => rScale(d.count));
    }
  }
  await load();
}
