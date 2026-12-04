import { h, icon, dur, fmt, PALETTE, observeWidth } from '../util.js';
import { pickRun, runSelect, part } from '../runpicker.js';

const d3 = window.d3;

export async function mount(root, ctx) {
  const picked = await pickRun(root, ctx);
  if (!picked) return;
  let { runs, runId } = picked, rows = [], model = null, win = null, playing = null;
  let W = 760, H = 520;
  const chips = h('div', { class: 'chips', role: 'tablist', 'aria-label': 'Window' });
  const modelBox = h('span');
  const list = h('div', { style: { display: 'grid', gap: '6px' } });
  const msg = h('div');
  const svg = d3.create('svg').attr('class', 'chart').attr('viewBox', `0 0 ${W} ${H}`).attr('role', 'img');
  const playBtn = h('button', { class: 'btn', onClick: togglePlay }, h('span', { html: icon('play') }), 'Play through the years');
  const stable = (name) => PALETTE[[...name].reduce((a, c) => a + c.charCodeAt(0), 0) % PALETTE.length];

  root.append(h('div', { class: 'grid' },
    h('div', { class: 'card' }, h('div', { class: 'row' }, runSelect(runs, runId, (id) => { runId = id; load(); }), modelBox, h('span', { class: 'spacer' }), playBtn), msg),
    h('div', { class: 'grid two' },
      h('div', { class: 'card' }, h('h2', {}, 'What the model leans on'), h('p', { class: 'sub' }, 'Bigger blob = more important. Pick a window to watch the importances shift.'), chips, svg.node()),
      h('div', { class: 'card' }, h('h2', {}, 'Ranking'), h('p', { class: 'sub' }, 'The same numbers as a list.'), list))));

  async function load() {
    stopPlay();
    try { rows = (await part(runId, 'importance')) || []; } catch (e) { rows = []; msg.replaceChildren(h('p', { class: 'pill bad' }, e.message)); }
    const models = [...new Set(rows.map((r) => r.model))];
    model = models.includes(model) ? model : models[0];
    modelBox.replaceChildren(models.length > 1 ? h('label', { class: 'row small muted' }, 'Model ', h('select', { 'aria-label': 'Model', onChange: (e) => { model = e.target.value; draw(); } }, ...models.map((m) => h('option', { value: m, selected: m === model }, m)))) : null);
    const wins = [...new Set(rows.map((r) => r.window))].sort();
    win = wins.includes(win) || win === 'avg' ? win : wins[0];
    msg.replaceChildren(rows.length ? null : h('p', { class: 'muted', style: { marginTop: '8px' } }, 'This run has no importance data (for example because it was cancelled early).'));
    svg.selectAll('*').remove();
    draw();
  }
  const windows = () => [...new Set(rows.map((r) => r.window))].sort();

  function dataFor() {
    const sub = rows.filter((r) => r.model === model);
    if (win === 'avg') { const by = d3.rollup(sub, (v) => d3.mean(v, (x) => x.importance), (x) => x.feature); return [...by].map(([feature, importance]) => ({ feature, importance })); }
    return sub.filter((r) => r.window === win);
  }
  function paintChips() {
    chips.replaceChildren(...windows().map((w) => h('button', { class: 'chip', role: 'tab', 'aria-selected': String(win === w), onClick: () => { stopPlay(); win = w; draw(); } }, w)),
      h('button', { class: 'chip', role: 'tab', 'aria-selected': String(win === 'avg'), onClick: () => { stopPlay(); win = 'avg'; draw(); } }, 'average'));
  }
  function draw() {
    paintChips();
    const data = dataFor();
    if (!data.length) { list.replaceChildren(); return; }
    const root_ = d3.pack().size([W, H]).padding(5)(d3.hierarchy({ children: data }).sum((d) => d.importance || 0));
    const leaves = root_.leaves();
    const total = d3.sum(data, (d) => d.importance);
    svg.attr('aria-label', `Feature importance for ${model}, ${win === 'avg' ? 'averaged over windows' : 'window ' + win}. Top: ${[...data].sort((a, b) => b.importance - a.importance).slice(0, 3).map((d) => d.feature).join(', ')}`);
    const t = d3.transition().duration(dur(800)).ease(d3.easeCubicInOut);
    const g = svg.selectAll('g.fb').data(leaves, (d) => d.data.feature).join(
      (enter) => { const e = enter.append('g').attr('class', 'fb').attr('transform', (d) => `translate(${d.x},${d.y})`);
        e.append('circle').attr('r', 0).attr('fill', (d) => stable(d.data.feature)).attr('fill-opacity', .88).attr('stroke', 'var(--text)').attr('stroke-opacity', .5);
        e.append('title'); e.append('text').attr('class', 'bub-label').attr('text-anchor', 'middle').attr('dy', '.3em'); return e; });
    g.select('title').text((d) => `${d.data.feature}: ${fmt.pct(d.data.importance / total, 1)}`);
    g.transition(t).attr('transform', (d) => `translate(${d.x},${d.y})`);
    g.select('circle').transition(t).attr('r', (d) => d.r);
    g.select('text').text((d) => { if (d.r < 24) return ''; const n = d.data.feature.replace(/^f_/, ''); const max = Math.floor(d.r / 3.6); return n.length > max ? n.slice(0, max - 1) + '…' : n; })
      .style('font-size', (d) => `${Math.max(9, Math.min(15, d.r / 3.2))}px`);
    const top = [...data].sort((a, b) => b.importance - a.importance).slice(0, 10), mx = top[0].importance;
    list.replaceChildren(...top.map((d) => h('div', { style: { display: 'grid', gridTemplateColumns: '130px 1fr 46px', gap: '8px', alignItems: 'center', fontSize: '.85rem' } },
      h('span', { class: 'mono', title: d.feature }, d.feature.replace(/^f_/, '')),
      h('span', { style: { height: '10px', borderRadius: '99px', background: stable(d.feature), width: `${(d.importance / mx) * 100}%`, transition: 'width .6s var(--ease)' } }),
      h('span', { class: 'muted' }, fmt.pct(d.importance / total, 1)))));
  }
  function togglePlay() { playing ? stopPlay() : startPlay(); }
  function startPlay() {
    const ws = windows(); if (!ws.length) return;
    let i = Math.max(0, ws.indexOf(win)) ; win = ws[i]; draw();
    playBtn.replaceChildren(h('span', { html: icon('stop') }), 'Stop');
    playing = setInterval(() => { i = (i + 1) % ws.length; win = ws[i]; draw(); }, dur(1500) || 1500);
  }
  function stopPlay() { if (playing) { clearInterval(playing); playing = null; } playBtn.replaceChildren(h('span', { html: icon('play') }), 'Play through the years'); }

  const stopObserving = observeWidth(svg.node(), (w) => {
    W = Math.max(300, Math.min(900, Math.round(w))); H = Math.round(W * (W < 520 ? 1.0 : 0.68));
    svg.attr('viewBox', `0 0 ${W} ${H}`); svg.selectAll('*').remove(); draw();
  });
  await load();
  return () => { stopPlay(); stopObserving(); };
}
