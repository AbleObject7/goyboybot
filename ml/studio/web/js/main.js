import { api } from './api.js';
import { state, set, restore, subscribe, clone } from './state.js';
import { $, h, icon, toast } from './util.js';
import { live, follow } from './session.js';
import { refreshRuns, refreshRunCount, runCounterNote } from './actions.js';

const SCREENS = [
  { id: 'dataset', label: 'Dataset', title: 'Dataset', sub: 'Load your training table and check it is ready', load: () => import('./screens/dataset.js') },
  { id: 'settings', label: 'Settings', title: 'Settings', sub: 'Tune the walk-forward, models and evaluation', load: () => import('./screens/settings.js') },
  { id: 'training', label: 'Training', title: 'Training', sub: 'Launch a run and watch the tuning trials appear', load: () => import('./screens/training.js') },
  { id: 'features', label: 'Features', title: 'Features', sub: 'Which inputs matter, window by window', load: () => import('./screens/features.js') },
  { id: 'calibration', label: 'Calibration', title: 'Calibration', sub: 'Do predicted probabilities match what happened?', load: () => import('./screens/calibration.js') },
  { id: 'money', label: 'Does it make money?', navLabel: 'Money', title: 'Does it make money?', sub: 'The model against 200 random picks on the same trades', load: () => import('./screens/money.js') },
  { id: 'runs', label: 'Runs', title: 'Runs', sub: 'Every run ever made, including cancelled ones', load: () => import('./screens/runs.js') },
];
const view = $('#view');
let current = null, cleanup = null, token = 0;

function applyTheme(t) {
  if (t) document.documentElement.dataset.theme = t; else delete document.documentElement.dataset.theme;
  try { t ? localStorage.setItem('studio-theme', t) : localStorage.removeItem('studio-theme'); } catch { /* ignore */ }
}
const isDark = () => document.documentElement.dataset.theme === 'dark' || (!document.documentElement.dataset.theme && matchMedia('(prefers-color-scheme: dark)').matches);

function renderNav() {
  const nav = $('#nav');
  nav.replaceChildren(
    h('div', { class: 'brand', html: '<svg viewBox="0 0 48 48" aria-label="ML Training Studio"><circle cx="19" cy="21" r="14" fill="var(--accent)"/><circle cx="35" cy="32" r="10" fill="var(--accent2)"/><circle cx="33" cy="10" r="5" fill="var(--c-stop)"/></svg>' }),
    ...SCREENS.map((s) => h('a', { class: 'nav-link', href: `#/${s.id}`, 'data-id': s.id, title: s.title },
      h('span', { html: icon(s.id === 'money' ? 'money' : s.id) }), s.navLabel || s.label,
      s.id === 'training' && live.running ? h('span', { class: 'live-dot', title: 'A training is running' }) : null)));
  $('[data-id="' + (current?.id) + '"]', nav)?.setAttribute('aria-current', 'page');
}

function renderTop() {
  const screen = current || SCREENS[0];
  $('#top').replaceChildren(
    h('div', { class: 'title' }, h('h1', {}, screen.title), h('p', {}, screen.sub)),
    runCounterNote(true),
    h('span', { class: `pill ${state.info?.backend === 'mock' ? 'warn' : 'good'}`, title: state.info?.backend === 'mock' ? 'Showing fake data from the mock backend (STUDIO_BACKEND=mock)' : 'Connected to the real pipeline (STUDIO_BACKEND=real)' },
      state.info ? `${state.info.backend} backend` : '…'),
    h('button', { class: 'btn icon-only ghost', 'aria-label': 'Toggle light and dark mode', title: 'Toggle light / dark',
      html: icon(isDark() ? 'sun' : 'moon'), onClick: () => { applyTheme(isDark() ? 'light' : 'dark'); renderTop(); } }));
}

async function route() {
  const id = (location.hash.match(/^#\/(\w+)/) || [])[1] || 'dataset';
  const screen = SCREENS.find((s) => s.id === id) || SCREENS[0];
  const mine = ++token;
  cleanup?.(); cleanup = null;
  current = screen;
  renderNav(); renderTop();
  view.replaceChildren(h('div', { class: 'card empty' }, h('div', { class: 'spinner' })));
  document.title = `${screen.title} · ML Training Studio`;
  try {
    const mod = await screen.load();
    if (mine !== token) return;
    view.replaceChildren();
    cleanup = (await mod.mount(view, { navigate: (to) => { location.hash = `#/${to}`; } })) || null;
  } catch (err) {
    console.error(err);
    view.replaceChildren(h('div', { class: 'card' }, h('h2', {}, 'Something went wrong'), h('p', { class: 'muted' }, String(err.message || err))));
  }
}

async function init() {
  restore();
  try {
    const [info, schema, defaults] = await Promise.all([api.info(), api.schema(), api.defaultConfig()]);
    set({ info, schema, defaults, config: state.config || clone(defaults) });
  } catch (err) {
    view.replaceChildren(h('div', { class: 'card' }, h('h2', {}, 'Cannot reach the Studio server'), h('p', { class: 'muted' }, String(err.message))));
    return;
  }
  refreshRuns().catch(() => {}); refreshRunCount();
  live.on((type, ev) => {
    if (['run_started', 'run_finished'].includes(type)) renderNav();
    if (type === 'run_finished') {
      refreshRuns(); refreshRunCount();
      set({ runId: ev.run_id });
      toast(ev.status === 'completed' ? 'Training finished.' : `Run ${ev.status}.`, ev.status === 'completed' ? 'good' : '');
    }
    if (type === 'run_started') refreshRunCount();
  });
  subscribe(() => renderTop());
  addEventListener('hashchange', route);
  try { // re-attach if a training is already running on the server (e.g. page reload)
    const active = await api.active();
    if (active.running && active.run_id) follow(active.run_id);
  } catch { /* ignore */ }
  route();
}
init();
