import { api } from '../api.js';
import { state, set, getPath, setPath, clone } from '../state.js';
import { h, icon, toast, debounce, fmt, dur } from '../util.js';
import { runCheck } from '../actions.js';

const d3 = window.d3;
const LOCKED_KEYS = new Set(['data.locked_test_start', 'data.final_evaluation']);

export function mount(root) {
  const form = h('div', { class: 'grid' });
  const timelineBox = h('div', { class: 'card' });
  const nameInput = h('input', { type: 'text', value: 'studio_config', 'aria-label': 'File name for saving', style: { width: '170px' } });
  const fileInput = h('input', { type: 'file', accept: '.yaml,.yml', hidden: true, onChange: onLoad });

  root.append(
    h('div', { class: 'card' }, h('div', { class: 'row' },
      h('button', { class: 'btn', onClick: () => fileInput.click() }, h('span', { html: icon('folder') }), 'Load config'), fileInput,
      nameInput, h('button', { class: 'btn', onClick: onSave }, h('span', { html: icon('save') }), 'Save config'),
      h('span', { class: 'spacer' }),
      h('button', { class: 'btn ghost', onClick: () => { set({ config: clone(state.defaults) }); paintForm(); recheck(); } }, h('span', { html: icon('reset') }), 'Reset to defaults'))),
    timelineBox, form);

  async function onLoad(e) {
    const f = e.target.files[0]; if (!f) return;
    try { set({ config: await api.loadConfig(f) }); paintForm(); recheck(); toast(`Loaded ${f.name}`, 'good'); } catch (err) { toast(err.message, 'bad'); }
    e.target.value = '';
  }
  async function onSave() {
    try {
      const r = await api.saveConfig(state.config, nameInput.value);
      const a = h('a', { href: URL.createObjectURL(new Blob([r.yaml], { type: 'text/yaml' })), download: `${nameInput.value || 'studio_config'}.yaml` });
      document.body.append(a); a.click(); a.remove();
      toast(`Saved to ${r.path} and downloaded`, 'good');
    } catch (err) { toast(err.message, 'bad'); }
  }

  const lockedYear = () => Number((state.info?.locked_test_start || '2021-01-01').slice(0, 4));
  const dayBefore = () => { const d = new Date(state.info.locked_test_start + 'T00:00:00Z'); d.setUTCDate(d.getUTCDate() - 1); return d.toISOString().slice(0, 10); };
  const touch = () => { set({ config: state.config }); recheck(); };

  // ---- one control per setting type ---------------------------------------------------------------
  function slider(min, max, step, value, onInput, label) {
    const input = h('input', { type: 'range', min, max, step, value, 'aria-label': label });
    const paintFill = () => input.style.setProperty('--fill', `${((input.value - min) / (max - min || 1)) * 100}%`);
    input.addEventListener('input', () => { paintFill(); onInput(Number(input.value)); });
    paintFill();
    return input;
  }
  function control(item) {
    const key = item.key, t = item.type;
    const val = () => getPath(state.config, key);
    const put = (v) => { setPath(state.config, key, v); touch(); };
    const shown = (v) => (Number.isInteger(item.step ?? 1) && !String(t).startsWith('float') && t !== 'float' ? fmt.int(v) : String(+Number(v).toFixed(4)));
    if ((t === 'int' || t === 'float') && item.min != null && item.max != null && item.max - item.min <= 2000) {
      const isF = t === 'float', step = isF ? (item.max - item.min) / 100 : 1;
      const out = h('span', { class: 'val' }, String(val()));
      const s = slider(item.min, item.max, isF ? step.toFixed(3) : 1, val(), (v) => { out.textContent = String(+v.toFixed(3)); put(v); }, item.key);
      return h('div', { class: 'ctl' }, h('div', { style: { flex: '1 1 200px' } }, s), out);
    }
    if (t === 'int_range' || t === 'float_range') {
      const isF = t === 'float_range', v = [...val()];
      const lo = h('span', { class: 'val' }, String(v[0])), hi = h('span', { class: 'val' }, String(v[1]));
      const step = isF ? (item.max - item.min) / 200 : 1;
      let sLo, sHi;
      const sync = () => { lo.textContent = String(+v[0].toFixed(4)); hi.textContent = String(+v[1].toFixed(4)); put([...v]); };
      sLo = slider(item.min, item.max, step, v[0], (x) => { v[0] = Math.min(x, v[1]); if (x > v[1]) { sLo.value = v[0]; } sync(); }, `${key} lowest`);
      sHi = slider(item.min, item.max, step, v[1], (x) => { v[1] = Math.max(x, v[0]); if (x < v[0]) { sHi.value = v[1]; } sync(); }, `${key} highest`);
      return h('div', { class: 'ctl' }, h('div', { class: 'pair' }, h('span', { class: 'muted small' }, 'from'), lo, sLo), h('div', { class: 'pair' }, h('span', { class: 'muted small' }, 'to'), hi, sHi));
    }
    if (t === 'bool') {
      const input = h('input', { type: 'checkbox', checked: !!val(), 'aria-label': key, onChange: (e) => put(e.target.checked) });
      return h('div', { class: 'ctl' }, h('label', { class: 'toggle' }, input, h('span')));
    }
    if (t === 'choice') {
      const box = h('div', { class: 'chips', role: 'group', 'aria-label': key });
      const paint = () => box.replaceChildren(...item.choices.map((c) => h('button', { class: 'chip', 'aria-pressed': String(val() === c), onClick: () => { put(c); paint(); } }, c)));
      paint(); return box;
    }
    if (t === 'multichoice') {
      const box = h('div', { class: 'ctl', role: 'group', 'aria-label': key });
      const paint = () => box.replaceChildren(...item.choices.map((c) => {
        const on = (val() || []).includes(c);
        return h('label', { class: 'row', style: { gap: '8px', cursor: 'pointer' } }, h('span', { class: 'toggle' }, h('input', { type: 'checkbox', checked: on, 'aria-label': `Train ${c}`,
          onChange: (e) => { const cur = new Set(val() || []); e.target.checked ? cur.add(c) : cur.delete(c); put(item.choices.filter((x) => cur.has(x))); } }), h('span')), c);
      }));
      paint(); return box;
    }
    if (t === 'int_or_auto') {
      const years = state.check?.summary?.date_range?.map((d) => +d.slice(0, 4));
      const min = years ? years[0] + 1 : item.min, max = lockedYear() - 1;
      const isAuto = () => val() === 'auto' || val() == null;
      const out = h('span', { class: 'val' }, isAuto() ? 'auto' : String(val()));
      const s = slider(min, max, 1, isAuto() ? Math.min(max, min + 4) : val(), (v) => { setAuto.checked = false; out.textContent = String(v); put(v); }, `${key} year`);
      const setAuto = h('input', { type: 'checkbox', checked: isAuto(), 'aria-label': 'Choose the first test year automatically',
        onChange: (e) => { if (e.target.checked) { put('auto'); out.textContent = 'auto'; } else { put(+s.value); out.textContent = s.value; } } });
      return h('div', { class: 'ctl' }, h('label', { class: 'row small', style: { gap: '8px' } }, h('span', { class: 'toggle' }, setAuto, h('span')), 'auto'), h('div', { style: { flex: '1 1 160px' } }, s), out,
        h('span', { class: 'muted small' }, `latest allowed: ${max}`));
    }
    if (t === 'date') {
      const input = h('input', { type: 'date', value: val() || '', max: dayBefore(), 'aria-label': key, onChange: (e) => {
        if (e.target.value && e.target.value > dayBefore()) { e.target.value = dayBefore(); toast(`Dates from ${state.info.locked_test_start} on are the locked test period.`, 'bad'); }
        put(e.target.value || null);
      } });
      return h('div', { class: 'ctl' }, input, h('button', { class: 'chip', onClick: () => { input.value = ''; put(null); } }, 'use all data'), h('span', { class: 'muted small' }, `up to ${dayBefore()}`));
    }
    if (t === 'list') {
      const input = h('input', { type: 'text', value: (val() || []).join(', '), placeholder: 'comma-separated', 'aria-label': key, style: { flex: '1 1 260px' },
        onChange: (e) => put(e.target.value.split(',').map((s) => s.trim()).filter(Boolean)) });
      return h('div', { class: 'ctl' }, input);
    }
    if (t === 'mapping') {
      const input = h('input', { type: 'text', value: JSON.stringify(val() || {}), 'aria-label': key, style: { flex: '1 1 260px' }, class: 'mono',
        onChange: (e) => { try { put(JSON.parse(e.target.value || '{}')); e.target.style.borderColor = ''; } catch { e.target.style.borderColor = 'var(--bad)'; toast('That is not valid JSON, for example {"date_signal": "signal_date"}', 'bad'); } } });
      return h('div', { class: 'ctl' }, input);
    }
    if ((t === 'int' || t === 'float') && typeof val() === 'number') {
      return h('div', { class: 'ctl' }, h('input', { type: 'number', value: val(), min: item.min ?? undefined, max: item.max ?? undefined, 'aria-label': key, onChange: (e) => put(Number(e.target.value)) }),
        item.min != null ? h('span', { class: 'muted small' }, `${item.min} to ${item.max}`) : null);
    }
    // path / string / unknown types: pick a sensible input from the default value
    const v = val();
    if (typeof v === 'number') return h('div', { class: 'ctl' }, h('input', { type: 'number', value: v, 'aria-label': key, onChange: (e) => put(Number(e.target.value)) }));
    if (v !== null && typeof v === 'object') return h('div', { class: 'ctl' }, h('input', { type: 'text', class: 'mono', value: JSON.stringify(v), 'aria-label': key, style: { flex: '1 1 260px' }, onChange: (e) => { try { put(JSON.parse(e.target.value)); } catch { toast('Not valid JSON', 'bad'); } } }));
    return h('div', { class: 'ctl' }, h('input', { type: 'text', value: v ?? '', 'aria-label': key, style: { flex: '1 1 260px' }, onChange: (e) => put(e.target.value || null) }));
  }

  function row(item) {
    const tip = item.description ? h('button', { class: 'help', type: 'button', 'aria-label': `About ${item.key}` }, '?', h('span', { class: 'tip', role: 'tooltip' }, item.description)) : null;
    return h('div', { class: 'setting' }, h('div', { class: 'lab' }, h('span', {}, prettify(item.key), h('span', { class: 'key mono' }, item.key)), tip), control(item));
  }
  const prettify = (k) => k.split('.').pop().replace(/_/g, ' ').replace(/^./, (c) => c.toUpperCase());

  function paintForm() {
    const bySection = new Map();
    for (const item of state.schema) { if (!bySection.has(item.section)) bySection.set(item.section, []); bySection.get(item.section).push(item); }
    const cards = [];
    for (const [section, items] of bySection) {
      const normal = items.filter((i) => !LOCKED_KEYS.has(i.key)), locked = items.filter((i) => LOCKED_KEYS.has(i.key));
      cards.push(h('div', { class: 'card form-section' }, h('h2', {}, section), ...normal.map(row),
        locked.length ? h('div', { class: 'locked', style: { marginTop: '8px' } },
          h('div', { class: 'row' }, h('span', { html: icon('lock') }), h('b', {}, 'Locked test period'), h('span', { class: 'pill' }, 'command line only')),
          h('p', { class: 'muted small', style: { margin: '6px 0 8px' } }, `Data from ${state.info.locked_test_start} on is kept for one final evaluation. The Studio can't select it or switch final evaluation on.`),
          ...locked.map((i) => h('div', { class: 'setting', style: { opacity: .75 } }, h('div', { class: 'lab' }, h('span', {}, prettify(i.key), h('span', { class: 'key mono' }, i.key))),
            i.type === 'bool'
              ? h('div', { class: 'ctl' }, h('label', { class: 'toggle' }, h('input', { type: 'checkbox', disabled: true, checked: false, 'aria-label': 'Final evaluation (locked, command line only)' }), h('span')), h('span', { class: 'muted small' }, 'off'))
              : h('div', { class: 'ctl' }, h('input', { type: 'date', disabled: true, value: state.info.locked_test_start, 'aria-label': 'Start of the locked test period' }))))) : null));
    }
    form.replaceChildren(...cards);
  }

  // ---- timeline ----------------------------------------------------------------------------------
  const recheck = debounce(async () => {
    if (!state.datasetPath) return paintTimeline();
    try { await runCheck({ withProfile: false }); paintTimeline(); } catch (e) { paintTimeline(e.message); }
  }, 450);

  function paintTimeline(error) {
    const head = h('div', { class: 'row between' }, h('h2', {}, 'Walk-forward timeline'));
    const wins = state.check?.summary?.windows || [];
    if (error || !wins.length) {
      timelineBox.replaceChildren(head, h('p', { class: error ? 'pill bad' : 'muted', style: { marginTop: '8px' } },
        error || (state.datasetPath ? 'No windows yet. Press Check data on the Dataset screen, or fix its problems.' : 'Load a dataset to see which years are used for training, calibration, embargo and testing.')));
      return;
    }
    const frac = Number(getPath(state.config, 'walk_forward.calibration_fraction') ?? 0.2);
    const parse = d3.utcParse('%Y-%m-%d'), locked = parse(state.info.locked_test_start);
    const rows = wins.map((w) => { const a = parse(w.train_start), b = parse(w.train_end), c = new Date(+a + (1 - frac) * (+b - +a)); return { w, a, b, c, ts: parse(w.test_start), te: parse(w.test_end) }; });
    const x0 = d3.min(rows, (r) => r.a), x1 = d3.timeYear.offset(d3.max([locked, d3.max(rows, (r) => r.te)]), 2);
    const W = 940, rowH = 22, m = { l: 48, r: 12, t: 30, b: 6 }, H = m.t + rows.length * rowH + m.b;
    const x = d3.scaleUtc().domain([x0, x1]).range([m.l, W - m.r]);
    const svg = d3.create('svg').attr('class', 'chart').attr('viewBox', `0 0 ${W} ${H}`).attr('role', 'img')
      .attr('aria-label', `Timeline of ${rows.length} walk-forward windows: train, calibration, embargo and test periods, then the locked test period from ${state.info.locked_test_start}.`);
    svg.append('g').attr('class', 'axis').attr('transform', `translate(0,${m.t - 6})`).call(d3.axisTop(x).ticks(d3.utcYear.every(2)).tickSize(-(H - m.t + 6)).tickFormat(d3.utcFormat('%Y')))
      .call((g) => g.selectAll('line').attr('stroke-dasharray', '2 4').attr('opacity', .5)).call((g) => g.select('.domain').remove());
    svg.append('rect').attr('x', x(locked)).attr('y', m.t - 4).attr('width', W - m.r - x(locked)).attr('height', H - m.t).attr('fill', 'url(#hatch)').attr('color', 'var(--muted)').attr('opacity', .45);
    ['locked test', 'command line only'].forEach((line, i) => svg.append('text').attr('x', x(locked) + 6).attr('y', m.t + 12 + i * 13).attr('class', 'axis-label').style('font-size', '10.5px').text(line));
    const g = svg.selectAll('g.tl-row').data(rows).join('g').attr('class', 'tl-row').attr('transform', (r, i) => `translate(0,${m.t + i * rowH})`);
    g.append('text').attr('x', m.l - 8).attr('y', 11).attr('text-anchor', 'end').text((r) => r.w.window);
    const bar = (cls, f0, f1, fill, tip) => g.append('rect').attr('class', cls).attr('color', 'var(--muted)').attr('y', 2).attr('height', 14).attr('rx', 4).attr('fill', fill)
      .attr('x', (r) => x(f0(r))).attr('width', 0).call((s) => s.append('title').text((r) => tip(r)))
      .transition().duration(dur(600)).delay((r, i) => dur(i * 40)).attr('width', (r) => Math.max(3, x(f1(r)) - x(f0(r))));
    bar('train', (r) => r.a, (r) => r.c, 'var(--accent)', (r) => `train ${r.w.train_start} → ${fmt_d(r.c)}`);
    bar('cal', (r) => r.c, (r) => r.b, 'var(--accent2)', (r) => `calibration ${fmt_d(r.c)} → ${r.w.train_end}`);
    bar('emb', (r) => r.b, (r) => r.ts, 'url(#hatch)', (r) => `embargo ${r.w.train_end} → ${r.w.test_start}`);
    bar('test', (r) => r.ts, (r) => r.te, 'var(--c-stop)', (r) => `test ${r.w.test_start} → ${r.w.test_end}`);
    const legendItem = (c, t) => h('span', {}, h('i', { style: { background: c } }), t);
    timelineBox.replaceChildren(head, h('p', { class: 'sub' }, 'Each row is one retraining. Models learn on the violet part, calibrate on the teal tail, skip the embargo gap, and are tested on the orange year.'),
      svg.node(), h('div', { class: 'legend' }, legendItem('var(--accent)', 'train'), legendItem('var(--accent2)', `calibration (last ${Math.round(frac * 100)}% of training)`),
        legendItem('repeating-linear-gradient(45deg,var(--muted) 0 2px,transparent 2px 4px)', `embargo (${getPath(state.config, 'walk_forward.embargo_days')} trading days)`), legendItem('var(--c-stop)', 'test year')));
  }
  const fmt_d = (d) => d.toISOString().slice(0, 10);

  paintForm(); paintTimeline();
  if (state.datasetPath && !state.check) recheck();
  return () => recheck.cancel();
}
