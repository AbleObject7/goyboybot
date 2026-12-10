import { api } from '../api.js';
import { h, dur, fmt, ordinal, observeWidth } from '../util.js';
import { pickRun, runSelect, part } from '../runpicker.js';
import { runCounterNote } from '../actions.js';

const d3 = window.d3;

export async function mount(root, ctx) {
  const picked = await pickRun(root, ctx);
  if (!picked) return;
  let { runs, runId } = picked, eco = {}, model = null, metric = 'avg_r', sim = null;
  let W = 900, H = 400;
  const controls = h('div', { class: 'row' });
  const verdict = h('div');
  const noteBox = h('div');
  const svg = d3.create('svg').attr('class', 'chart').attr('viewBox', `0 0 ${W} ${H}`).attr('role', 'img');
  root.append(h('div', { class: 'grid' }, h('div', { class: 'card' }, controls),
    h('div', { class: 'card' }, h('h2', {}, 'The model vs. random picks'), h('p', { class: 'sub' }, 'Small dots: what random selection earned in each of the random-K runs on the same trades. The big bubble: the model.'), svg.node(), verdict), noteBox));

  async function load() {
    try { eco = (await part(runId, 'economic')) || {}; } catch { eco = {}; }
    const models = Object.keys(eco);
    model = models.includes(model) ? model : models[0];
    const run = runs.find((r) => r.run_id === runId);
    try { const c = await api.runCount({ hash: run?.dataset_hash }); noteBox.replaceChildren(runCounterNote(false, c.count)); } catch { noteBox.replaceChildren(); }
    controls.replaceChildren(runSelect(runs, runId, (id) => { runId = id; load(); }),
      models.length ? h('div', { class: 'chips', role: 'group', 'aria-label': 'Model' }, ...models.map((m) => h('button', { class: 'chip', 'aria-pressed': String(m === model), onClick: () => { model = m; load2(); } }, m))) : null,
      h('span', { class: 'spacer' }),
      h('div', { class: 'chips', role: 'group', 'aria-label': 'Measure' }, ...[['avg_r', 'average R per trade'], ['total_r', 'total R']].map(([k, l]) => h('button', { class: 'chip', 'aria-pressed': String(metric === k), onClick: () => { metric = k; load2(); } }, l))));
    draw();
  }
  const load2 = () => { load(); };

  function draw() {
    sim?.stop(); svg.selectAll('*').remove();
    const res = eco[model];
    const swarm = res?.random_k || [];
    // Rigor rule: a result is never shown without its random-K swarm.
    if (!res || !swarm.length) {
      svg.append('text').attr('x', W / 2).attr('y', H / 2).attr('text-anchor', 'middle').attr('class', 'axis-label').style('font-size', '14px')
        .text(res ? 'No random-K runs were recorded, so the result is not shown.' : 'This run has no economic result (for example because it was cancelled).');
      verdict.replaceChildren(); return;
    }
    const vals = swarm.map((d) => d[metric]);
    const mine = res[metric];
    const scaleCi = metric === 'total_r' && res.n_trades ? res.n_trades : 1;           // the CI is reported per trade
    const ciLo = res.ci_low * scaleCi, ciHi = res.ci_high * scaleCi;
    const ext = d3.extent([...vals, mine, ciLo, ciHi]);
    const pad = (ext[1] - ext[0]) * 0.08 || 1;
    const x = d3.scaleLinear([ext[0] - pad, ext[1] + pad], [60, W - 40]);
    const y0 = H - 150, axisY = H - 42;
    svg.append('g').attr('class', 'axis').attr('transform', `translate(0,${axisY})`).call(d3.axisBottom(x).ticks(W < 520 ? 5 : 9).tickFormat((v) => (metric === 'avg_r' ? d3.format('+.2f')(v) : d3.format('+.0f')(v))));
    svg.append('text').attr('class', 'axis-label').attr('x', W / 2).attr('y', H - 6).attr('text-anchor', 'middle').text(metric === 'avg_r' ? 'average R per trade' : 'total R');
    const nodes = swarm.map((d) => ({ v: d[metric], x: x(d[metric]), y: y0 + (Math.random() - 0.5) * 6, seed: d.seed }));
    sim = d3.forceSimulation(nodes).force('x', d3.forceX((d) => x(d.v)).strength(1)).force('y', d3.forceY(y0).strength(0.06)).force('c', d3.forceCollide(W < 520 ? 4.2 : 5.2)).stop();
    for (let i = 0; i < 320; i++) sim.tick();
    const top = d3.min(nodes, (d) => d.y), R = W < 520 ? 27 : 34;
    const cy = Math.max(R + 12, top - R - 26);
    const q95 = d3.quantile([...vals].sort(d3.ascending), 0.95), med = d3.median(vals);
    svg.append('line').attr('x1', x(q95)).attr('x2', x(q95)).attr('y1', top - 14).attr('y2', axisY).attr('stroke', 'var(--muted)').attr('stroke-dasharray', '3 4');
    svg.append('text').attr('class', 'axis-label').attr('x', x(q95) + 5).attr('y', axisY - 6).text(W < 520 ? '95% of random' : '95% of random runs fall below');
    svg.append('g').selectAll('circle').data(nodes).join('circle').attr('cx', (d) => d.x).attr('cy', (d) => d.y).attr('r', 0).attr('fill', 'var(--muted)').attr('fill-opacity', .7)
      .call((s) => s.append('title').text((d) => `random run ${d.seed}: ${d.v.toFixed(3)}`)).transition().delay((d, i) => dur(i * 4)).duration(dur(400)).attr('r', W < 520 ? 3.4 : 4.4);
    svg.append('line').attr('x1', x(mine)).attr('x2', x(mine)).attr('y1', cy + R).attr('y2', axisY).attr('stroke', 'var(--accent)').attr('stroke-width', 2).attr('opacity', 0.5);
    // confidence interval of the model result
    const ciY = axisY - 24;
    svg.append('path').attr('d', `M${x(ciLo)},${ciY - 6}v12M${x(ciLo)},${ciY}H${x(ciHi)}M${x(ciHi)},${ciY - 6}v12`).attr('stroke', 'var(--accent)').attr('stroke-width', 3).attr('fill', 'none').attr('stroke-linecap', 'round')
      .append('title').text(`95% confidence interval of the model result: ${fmt.signed(ciLo)} to ${fmt.signed(ciHi)}`);
    svg.append('text').attr('class', 'axis-label').attr('x', Math.min(x(ciHi) + 8, W - 70)).attr('y', ciY - 10).style('fill', 'var(--accent)').text('model 95% CI');
    const bub = svg.append('g').attr('transform', `translate(${x(mine)},-60)`);
    bub.append('circle').attr('r', R).attr('fill', 'var(--accent)').attr('stroke', 'var(--text)').attr('stroke-width', 2).attr('filter', 'url(#glow)');
    bub.append('text').attr('class', 'bub-label').attr('text-anchor', 'middle').attr('dy', '-.1em').style('font-size', W < 520 ? '14px' : '17px').text(ordinal(res.percentile));
    bub.append('text').attr('class', 'bub-label').attr('text-anchor', 'middle').attr('dy', '1.35em').style('font-size', '10px').text('percentile');
    bub.append('title').text(`${model}: ${fmt.signed(mine)} (${ordinal(res.percentile)} percentile of ${swarm.length} random runs)`);
    bub.transition().delay(dur(900)).duration(dur(1100)).ease(d3.easeBounceOut).attr('transform', `translate(${x(mine)},${cy})`);
    svg.attr('aria-label', `${model} ${metric === 'avg_r' ? 'average R' : 'total R'} ${mine.toFixed(3)} is at the ${ordinal(res.percentile)} percentile of ${swarm.length} random-K runs`);
    const better = mine > med;
    verdict.replaceChildren(h('div', { class: 'stats', style: { marginTop: '10px' } },
      stat(ordinal(res.percentile), `percentile of ${swarm.length} random runs`),
      stat(`${fmt.signed(res.avg_r)} R`, `average per trade (95% CI ${fmt.signed(res.ci_low)} to ${fmt.signed(res.ci_high)})`),
      stat(`${fmt.signed(res.total_r, 1)} R`, `total over ${fmt.int(res.n_trades)} trades`),
      stat(fmt.signed(metric === 'avg_r' ? med : med, metric === 'avg_r' ? 3 : 1), `median of random runs (${better ? 'model above' : 'model at or below'})`)),
      h('p', { class: 'muted small', style: { marginTop: '8px' } }, 'A high percentile is evidence, not proof: it is one result among all the runs made on this dataset.'));
  }
  const stat = (v, l) => h('div', { class: 'stat' }, h('b', {}, v), h('span', {}, l));
  const stopObserving = observeWidth(svg.node(), (w) => {
    W = Math.max(300, Math.min(900, Math.round(w))); H = W < 520 ? 360 : Math.round(W * 0.44);
    svg.attr('viewBox', `0 0 ${W} ${H}`); draw();
  });
  await load();
  return () => { sim?.stop(); stopObserving(); };
}
