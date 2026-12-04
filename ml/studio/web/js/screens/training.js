import { api } from '../api.js';
import { state, subscribe } from '../state.js';
import { h, icon, toast, fmt, dur, ordinal, observeWidth } from '../util.js';
import { live, replay, follow, startReplay, stopReplay } from '../session.js';
import { runCheck, runCounterNote } from '../actions.js';

const d3 = window.d3;

export function mount(root, ctx) {
  const query = new URLSearchParams(location.hash.split('?')[1] || '');
  const replayId = query.get('replay');
  const S = replayId ? replay : live;
  if (replayId && !(replay.runId === replayId && replay.events.length)) startReplay(replayId).catch((e) => toast(e.message, 'bad'));

  const sel = { window: null, model: null };         // null window = follow the live window
  let W = 760, H = 390;
  const m = { l: 58, r: 20, t: 16, b: 46 };

  // ---- skeleton -------------------------------------------------------------------------------------
  const trainBtn = h('button', { class: 'btn primary', onClick: onTrain }, h('span', { html: icon('play') }), 'Train');
  const cancelBtn = h('button', { class: 'btn danger', onClick: onCancel }, h('span', { html: icon('stop') }), 'Cancel');
  const statusPill = h('span', { class: 'pill' });
  const elapsed = h('span', { class: 'muted small mono' });
  const bar = h('div', { style: { height: '10px', borderRadius: '99px', background: 'var(--line)', overflow: 'hidden', flex: '1 1 160px', minWidth: '120px' }, role: 'progressbar', 'aria-label': 'Overall progress', 'aria-valuemin': 0, 'aria-valuemax': 100 },
    h('div', { style: { height: '100%', width: '0%', background: 'linear-gradient(90deg,var(--accent),var(--accent2))', borderRadius: '99px', transition: 'width .4s var(--ease)' } }));
  const stage = h('span', { class: 'muted small' });
  const tabs = h('div', { class: 'row' });
  const svg = d3.create('svg').attr('class', 'chart').attr('viewBox', `0 0 ${W} ${H}`).attr('role', 'img').attr('aria-label', 'Tuning trials: trial number against validation log loss');
  const ringBox = h('div', { class: 'rings' });
  const feed = h('div', { class: 'feed', 'aria-label': 'Recent events' });
  const facts = h('div', { class: 'stats' });
  const results = h('div');
  const banner = replayId ? h('div', { class: 'banner' }, h('span', { html: icon('runs') }), h('span', {}, h('b', {}, 'Replaying run '), h('span', { class: 'mono' }, replayId), ' from its saved events'),
    h('span', { class: 'spacer' }), h('button', { class: 'btn', onClick: () => startReplay(replayId) }, h('span', { html: icon('reset') }), 'Replay again'),
    h('button', { class: 'btn ghost', onClick: () => { stopReplay(); location.hash = '#/training'; } }, 'Back to live')) : null;
  const notice = h('div');
  const noteSlot = h('div');
  const paintNote = () => noteSlot.replaceChildren(runCounterNote());
  paintNote();
  const unsubscribe = subscribe(paintNote);              // the counter changes when a run starts

  root.append(h('div', { class: 'grid' }, banner,
    h('div', { class: 'card' }, h('div', { class: 'row' }, trainBtn, cancelBtn, statusPill, h('span', { class: 'spacer' }), elapsed),
      h('div', { class: 'row', style: { marginTop: '12px' } }, bar, stage), notice),
    noteSlot,
    h('div', { class: 'grid two wide' },
      h('div', { class: 'card' }, h('h2', {}, 'Tuning trials'), h('p', { class: 'sub' }, 'Each bubble is one tuning trial of the model shown. Lower is better; the glowing bubble is the best so far.'), tabs, svg.node(),
        h('div', { class: 'legend', id: 'legend' })),
      h('div', { class: 'grid', style: { alignContent: 'start' } },
        h('div', { class: 'card' }, h('h2', {}, 'Windows'), h('p', { class: 'sub' }, 'One ring per walk-forward window.'), ringBox, facts),
        h('div', { class: 'card' }, h('h2', {}, 'Activity'), feed))),
    results));

  // chart layers
  const gAxX = svg.append('g').attr('class', 'axis');
  const gAxY = svg.append('g').attr('class', 'axis');
  const gGrid = svg.append('g').attr('class', 'axis');
  const xLabel = svg.append('text').attr('class', 'axis-label').attr('text-anchor', 'middle').text('trial number');
  const yLabel = svg.append('text').attr('class', 'axis-label').attr('text-anchor', 'middle').text('validation log loss (lower is better)');
  const bestLine = svg.append('path').attr('fill', 'none').attr('stroke', 'var(--accent2)').attr('stroke-width', 2).attr('stroke-dasharray', '5 4').attr('opacity', .85);
  const gPts = svg.append('g');
  const bestRing = svg.append('circle').attr('class', 'best-ring').attr('filter', 'url(#glow)').attr('r', 0);
  const defs = svg.append('defs');
  const grad = defs.append('linearGradient').attr('id', 'depthgrad');
  d3.range(0, 1.01, 0.1).forEach((t) => grad.append('stop').attr('offset', `${t * 100}%`).attr('stop-color', d3.interpolateViridis(t)));
  const empty = svg.append('text').attr('text-anchor', 'middle').attr('class', 'axis-label').style('font-size', '14px');
  function layout(w) {                                    // the chart is drawn at the size it is shown, so text stays readable on narrow screens
    W = Math.max(300, Math.min(900, Math.round(w))); H = W < 520 ? 340 : Math.round(W * 0.52);
    svg.attr('viewBox', `0 0 ${W} ${H}`);
    gAxX.attr('transform', `translate(0,${H - m.b})`); gAxY.attr('transform', `translate(${m.l},0)`);
    xLabel.attr('x', (m.l + W - m.r) / 2).attr('y', H - 8); yLabel.attr('transform', `translate(14,${(m.t + H - m.b) / 2}) rotate(-90)`);
    empty.attr('x', W / 2).attr('y', H / 2);
  }
  layout(700);
  let lastKey = '';

  // ---- actions --------------------------------------------------------------------------------------
  async function onTrain() {
    if (!state.datasetPath) return;
    trainBtn.disabled = true;
    try {
      const rep = await runCheck();
      if (!rep.ok) { toast('The data check found problems. Fix them on the Dataset screen first.', 'bad'); ctx.navigate('dataset'); return; }
      const { run_id } = await api.train(state.datasetPath, state.config);
      sel.window = null; follow(run_id);
    } catch (e) { toast(e.message, 'bad'); }
    finally { paint(); }
  }
  async function onCancel() {
    cancelBtn.disabled = true;
    try { await api.cancel(S.runId); toast('Cancelling after the current step…'); } catch (e) { toast(e.message, 'bad'); }
  }

  // ---- drawing --------------------------------------------------------------------------------------
  const models = () => [...new Set(S.trials.map((t) => t.model))];
  // "follow live": the model being trained now (once it has trials), else the one that produced the latest trial.
  const effModel = () => sel.model && models().includes(sel.model) ? sel.model
    : S.current?.model && models().includes(S.current.model) ? S.current.model : (S.trials.at(-1)?.model || models()[0]);
  const effWindow = () => {                                   // "follow live": the running window once it has trials, else the latest one that has
    if (sel.window) return sel.window;
    const cur = S.current?.window;
    if (cur && S.trials.some((t) => t.window === cur && t.model === effModel())) return cur;
    return S.trials.at(-1)?.window || cur || S.windows[0]?.window;
  };
  const pickRange = (key, fallback) => { const r = S.config?.gbt?.[key]; return Array.isArray(r) ? r : fallback; };
  let raf = 0;
  const schedule = () => { if (!raf) raf = requestAnimationFrame(() => { raf = 0; paint(); }); };

  function paintTabs() {
    const ms = models();
    const winChips = S.windows.map((w, i) => h('button', { class: 'chip', 'aria-pressed': String(effWindow() === w.window), onClick: () => { sel.window = w.window; paint(true); } },
      w.window, S.current?.window === w.window && S.running ? ' ●' : ''));
    tabs.replaceChildren(
      h('button', { class: 'chip', 'aria-pressed': String(!sel.window), onClick: () => { sel.window = null; paint(true); }, title: 'Always show the window being trained' }, 'follow live'),
      ...winChips, ms.length > 1 ? h('select', { 'aria-label': 'Model', onChange: (e) => { sel.model = e.target.value; paint(true); } }, ...ms.map((x) => h('option', { value: x, selected: x === effModel() }, x))) : null);
  }

  function paintChart(force) {
    const w = effWindow(), mod = effModel();
    const trials = S.trials.filter((t) => t.window === w && t.model === mod);
    const key = `${S.runId}|${w}|${mod}`;
    if (key !== lastKey || force) { gPts.selectAll('circle').remove(); lastKey = key; }
    empty.text(trials.length ? '' : S.status === 'idle' ? 'Press Train to start. Trials will pop in here.' : 'Waiting for the first trial…');
    const maxT = Math.max(10, d3.max(trials, (t) => t.trial) + 1 || 0);
    const losses = trials.map((t) => t.val_logloss);
    const lo = losses.length ? d3.min(losses) : 1.02, hi = losses.length ? d3.max(losses) : 1.07, pad = Math.max((hi - lo) * 0.18, 0.004);
    const x = d3.scaleLinear([0, maxT], [m.l, W - m.r]), y = d3.scaleLinear([lo - pad, hi + pad], [H - m.b, m.t]);
    const [nLo, nHi] = pickRange('n_estimators', [100, 1000]), [dLo, dHi] = pickRange('max_depth', [2, 6]);
    const r = d3.scaleSqrt([nLo, nHi], [6, 21]).clamp(true);
    const color = d3.scaleSequential(d3.interpolateViridis).domain([dLo, dHi]).clamp(true);
    const t = d3.transition().duration(dur(350));
    gAxX.transition(t).call(d3.axisBottom(x).ticks(Math.min(maxT, 10)).tickFormat(d3.format('d')));
    gAxY.transition(t).call(d3.axisLeft(y).ticks(6).tickFormat(d3.format('.3f')));
    gGrid.selectAll('line').data(y.ticks(6)).join('line').attr('x1', m.l).attr('x2', W - m.r).attr('stroke', 'var(--line)').attr('stroke-dasharray', '2 5').transition(t).attr('y1', y).attr('y2', y);
    const best = trials.filter((d) => d.is_best);
    const bestNow = best.at(-1);
    bestLine.transition(t).attr('d', best.length ? d3.line().curve(d3.curveStepAfter).x((d) => x(d.trial)).y((d) => y(d.val_logloss))([...best, { trial: maxT, val_logloss: bestNow.val_logloss }]) : null);
    const radius = (d) => (d.params?.n_estimators ? r(d.params.n_estimators) : 10);
    gPts.selectAll('circle').data(trials, (d) => d.trial).join(
      (enter) => enter.append('circle').attr('cx', (d) => x(d.trial)).attr('cy', (d) => y(d.val_logloss) - 28).attr('r', 0).attr('fill', (d) => (d.params?.max_depth != null ? color(d.params.max_depth) : 'var(--muted, #8a8fb3)')).attr('fill-opacity', .88)
        .attr('stroke', 'var(--text)').attr('stroke-width', 1.2).style('cursor', 'help')
        .call((e) => e.append('title').text(tip)).call((e) => e.transition().duration(dur(750)).ease(d3.easeElasticOut.amplitude(1).period(.55)).attr('cy', (d) => y(d.val_logloss)).attr('r', radius)),
      (update) => update.call((u) => u.transition(t).attr('cx', (d) => x(d.trial)).attr('cy', (d) => y(d.val_logloss)).attr('r', radius)),
    );
    bestRing.attr('opacity', bestNow ? 1 : 0).transition(t).attr('cx', bestNow ? x(bestNow.trial) : 0).attr('cy', bestNow ? y(bestNow.val_logloss) : 0).attr('r', bestNow ? radius(bestNow) + 5 : 0);
    const legend = root.querySelector('#legend');
    const treeModel = trials.some((d) => d.params?.max_depth != null);
    if (!treeModel && trials.length) { legend.replaceChildren(h('span', {}, `${mod}: one bubble per setting tried (no trees, so all bubbles are the same size)`)); return; }
    legend.replaceChildren(h('span', {}, 'bubble size = number of trees'), h('span', {}, 'colour = tree depth ', h('span', { class: 'mono' }, dLo), ' ',
      h('span', { style: { display: 'inline-block', width: '90px', height: '10px', borderRadius: '6px', verticalAlign: '-1px', background: `linear-gradient(90deg,${d3.range(0, 1.01, .25).map((q) => d3.interpolateViridis(q)).join(',')})` } }), ' ', h('span', { class: 'mono' }, dHi)));
  }
  const tip = (d) => {
    const p = d.params || {}, parts = [];
    if (p.max_depth != null) parts.push(`depth ${p.max_depth}`);
    if (p.n_estimators != null) parts.push(`${p.n_estimators} trees`);
    if (p.learning_rate != null) parts.push(`learning rate ${(+p.learning_rate).toFixed(3)}`);
    if (p.C != null) parts.push(`C ${(+p.C).toPrecision(3)}`);
    return `trial ${d.trial} · log loss ${d.val_logloss.toFixed(4)}${parts.length ? ' · ' + parts.join(' · ') : ''}`;
  };

  function paintRings() {
    const ws = S.windows;
    if (ringBox.children.length !== ws.length) {
      ringBox.replaceChildren(...ws.map((w) => {
        const el = h('div', { class: 'ring', 'data-w': w.window }, h('span'), h('span', { class: 'st' }));
        const s = d3.create('svg').attr('viewBox', '-32 -32 64 64').attr('role', 'img');
        s.append('circle').attr('class', 'track').attr('r', 24.5).attr('fill', 'none').attr('stroke-width', 7);
        s.append('path').attr('class', 'arc');
        s.append('text').attr('class', 'lbl').attr('text-anchor', 'middle').attr('dy', '.35em').text(w.window);
        el.firstChild.replaceWith(s.node());
        return el;
      }));
    }
    const arc = d3.arc().innerRadius(21).outerRadius(28).cornerRadius(3).startAngle(0);
    ws.forEach((w, i) => {
      const el = ringBox.children[i]; if (!el) return;
      const f = S.ringFraction(w.window, i), done = S.windowDone(w.window), running = S.running && !done && f > 0;
      el.classList.toggle('done', done); el.classList.toggle('run', running);
      const path = d3.select(el).select('.arc'), from = +(path.attr('data-f') || 0);
      path.attr('data-f', f).transition().duration(dur(400)).attrTween('d', () => { const ip = d3.interpolate(from, f); return (q) => arc({ endAngle: Math.max(0.001, ip(q)) * Math.PI * 2 }); });
      const label = `${w.window}: ${done ? 'done' : running ? 'training' : 'waiting'}`;
      el.querySelector('svg').setAttribute('aria-label', label);
      el.querySelector('.st').textContent = done ? 'done ✓' : running ? 'training' : 'waiting';
    });
  }

  function paintFeed() {
    const line = (ev) => {
      switch (ev.type) {
        case 'run_started': return ['run started', `${ev.windows.length} windows · models ${ev.models.join(', ')}`];
        case 'window_started': return [`${ev.window} · ${ev.model}`, 'started'];
        case 'trial': return [`${ev.window} · trial ${ev.trial}`, `log loss ${ev.val_logloss.toFixed(4)}${ev.is_best ? ' · new best ✨' : ''}`];
        case 'window_finished': return [`${ev.window} · ${ev.model} done`, `log loss ${ev.metrics.logloss.toFixed(4)} · AUC ${ev.metrics.auc_target.toFixed(3)}`];
        case 'evaluation_finished': return [`${ev.model} evaluated`, `avg ${fmt.signed(ev.avg_r)} R · ${ordinal(ev.percentile)} percentile`];
        case 'run_finished': return ['run ' + ev.status, ev.summary?.headline || ''];
        case 'error': return ['error', ev.message];
        default: return null;
      }
    };
    feed.replaceChildren(...S.events.filter((e) => e.type !== 'progress').slice(-9).reverse().map((e) => { const l = line(e); return l && h('div', {}, h('b', {}, l[0] + ' '), l[1]); }));
  }

  function paintHead() {
    const idle = S.status === 'idle';
    const label = idle ? 'ready' : S.status;
    statusPill.className = `pill ${S.status === 'completed' ? 'good' : S.status === 'failed' ? 'bad' : S.running ? 'warn' : ''}`;
    statusPill.replaceChildren(S.running ? h('span', { class: 'spinner' }) : null, label);
    const canTrain = !!state.datasetPath && !S.running && !replayId;
    trainBtn.disabled = !canTrain; cancelBtn.disabled = !(S.running && !replayId);
    cancelBtn.style.display = replayId ? 'none' : ''; trainBtn.style.display = replayId ? 'none' : '';
    const pct = Math.round(S.fraction * 100);
    bar.firstChild.style.width = `${pct}%`; bar.setAttribute('aria-valuenow', pct);
    stage.textContent = S.stage ? `${pct}% · ${S.stage}` : '';
    notice.replaceChildren(!state.datasetPath && !replayId ? h('p', { class: 'muted', style: { marginTop: '10px' } }, 'No dataset yet. ', h('a', { href: '#/dataset' }, 'Load and check one first'), '.') : null,
      S.error ? h('p', { class: 'pill bad', style: { marginTop: '10px' } }, h('span', { html: icon('x') }), S.error.message) : null);
    tick();
  }
  function tick() {
    if (!S.startedAt) { elapsed.textContent = ''; return; }
    const end = S.running ? (S.kind === 'live' ? Date.now() : Date.parse(S.events.at(-1)?.ts)) : (S.endedAt || Date.now());
    elapsed.textContent = `elapsed ${fmt.secs(Math.max(0, (end - S.startedAt) / 1000))}`;
  }

  function paintFacts() {
    const all = S.trials, bestAll = all.length ? d3.min(all, (t) => t.val_logloss) : null;
    facts.replaceChildren(stat(all.length, 'trials so far'), stat(bestAll == null ? '–' : bestAll.toFixed(4), 'best log loss'), stat(`${[...S.windows].filter((w) => S.windowDone(w.window)).length}/${S.windows.length}`, 'windows done'));
  }
  const stat = (v, l) => h('div', { class: 'stat' }, h('b', {}, v), h('span', {}, l));

  function paintResults() {
    if (!['completed', 'cancelled', 'failed'].includes(S.status)) { results.replaceChildren(); return; }
    const evs = Object.values(S.evals);
    results.replaceChildren(h('div', { class: 'card' },
      h('h2', {}, S.status === 'completed' ? 'Run finished' : `Run ${S.status}`),
      h('p', { class: 'sub' }, S.summary?.headline || (S.status === 'cancelled' ? 'The run was stopped and is kept in the history.' : '')),
      evs.length ? h('div', { class: 'stats' }, ...evs.map((e) => h('div', { class: 'stat' }, h('b', {}, `${fmt.signed(e.avg_r)} R`), h('span', {}, `${e.model}: ${ordinal(e.percentile)} percentile vs random`)))) : null,
      h('div', { class: 'row', style: { marginTop: '12px' } },
        S.status === 'completed' ? [h('button', { class: 'btn primary', onClick: () => ctx.navigate('money') }, 'Does it make money?'), h('button', { class: 'btn', onClick: () => ctx.navigate('features') }, 'Features'), h('button', { class: 'btn', onClick: () => ctx.navigate('calibration') }, 'Calibration')] : null,
        h('button', { class: 'btn ghost', onClick: () => ctx.navigate('runs') }, 'All runs'))));
  }

  function paint(force = false) { paintHead(); paintTabs(); paintChart(force); paintRings(); paintFeed(); paintFacts(); paintResults(); }

  function burst() {
    if (!dur(1)) return;
    const cx = W / 2, cy = H / 2, g = svg.append('g');
    g.selectAll('circle').data(d3.range(26)).join('circle').attr('cx', cx).attr('cy', cy).attr('r', 5).attr('fill', (d) => d3.schemeTableau10[d % 10]).attr('opacity', .95)
      .transition().duration(1100).ease(d3.easeCubicOut).attr('cx', (d) => cx + Math.cos(d * 0.62) * (110 + (d % 5) * 38)).attr('cy', (d) => cy + Math.sin(d * 0.62) * (80 + (d % 4) * 30)).attr('r', 0).attr('opacity', 0).on('end', () => g.remove());
  }

  const off = S.on((type) => { if (type === 'reset') { sel.window = null; lastKey = ''; } if (type === 'run_finished' && S.kind === 'live') burst(); if (type === 'run_finished' && S.kind === 'replay') burst(); schedule(); });
  const timer = setInterval(tick, 500);
  const stopObserving = observeWidth(svg.node(), (w) => { layout(w); lastKey = ''; paint(true); });
  paint(true);
  return () => { unsubscribe(); stopObserving(); off(); clearInterval(timer); cancelAnimationFrame(raf); if (replayId) stopReplay(); };
}
