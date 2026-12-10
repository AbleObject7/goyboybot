// Small DOM helpers shared by all screens. No framework.
// replaceChildren() would print the text "null" for a null child; skip empty children like h() does.
const nativeReplace = Element.prototype.replaceChildren;
Element.prototype.replaceChildren = function (...kids) {
  return nativeReplace.apply(this, kids.flat(Infinity).filter((k) => k !== null && k !== undefined && k !== false));
};
export const $ = (sel, root = document) => root.querySelector(sel);
export const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];

export function h(tag, attrs = {}, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k.startsWith('on') && typeof v === 'function') el.addEventListener(k.slice(2).toLowerCase(), v);
    else if (k === 'class') el.className = v;
    else if (k === 'html') el.innerHTML = v;
    else if (k === 'style' && typeof v === 'object') Object.assign(el.style, v);
    else if (v === true) el.setAttribute(k, '');
    else el.setAttribute(k, v);
  }
  append(el, kids);
  return el;
}
export function append(el, kids) {
  for (const k of kids.flat(Infinity)) {
    if (k === null || k === undefined || k === false) continue;
    el.append(k.nodeType ? k : document.createTextNode(String(k)));
  }
  return el;
}

const ICONS = {
  dataset: '<ellipse cx="12" cy="6" rx="8" ry="3"/><path d="M4 6v6c0 1.7 3.6 3 8 3s8-1.3 8-3V6M4 12v6c0 1.7 3.6 3 8 3s8-1.3 8-3v-6"/>',
  settings: '<path d="M4 7h10M18 7h2M4 17h2M10 17h10"/><circle cx="16" cy="7" r="2"/><circle cx="8" cy="17" r="2"/>',
  training: '<circle cx="12" cy="12" r="9"/><path d="M10 8.5v7l6-3.5z"/>',
  features: '<circle cx="9" cy="10" r="5.5"/><circle cx="17.5" cy="15.5" r="3.5"/><circle cx="16" cy="6" r="2"/>',
  calibration: '<path d="M4 20L20 4"/><circle cx="8" cy="15" r="2"/><circle cx="14" cy="11" r="2.4"/><circle cx="18" cy="6" r="1.6"/>',
  money: '<circle cx="12" cy="12" r="9"/><path d="M14.5 9.2c-.5-.8-1.4-1.2-2.5-1.2-1.5 0-2.5.8-2.5 1.9 0 2.7 5 1.3 5 4 0 1.1-1.1 1.9-2.6 1.9-1.200 0-2.200-.5-2.700-1.400M12 6.500v1.500M12 16v1.500"/>',
  runs: '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3.5 2"/>',
  sun: '<circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/>',
  moon: '<path d="M20 14.5A8.5 8.5 0 019.500 4 8.500 8.500 0 1020 14.500z"/>',
  lock: '<rect x="5" y="11" width="14" height="9" rx="2.500"/><path d="M8 11V8a4 4 0 018 0v3"/>',
  check: '<path d="M5 12.500l4.500 4.500L19 7.500"/>',
  alert: '<path d="M12 3l10 18H2L12 3z"/><path d="M12 10v5M12 18v.01"/>',
  x: '<circle cx="12" cy="12" r="9"/><path d="M9 9l6 6M15 9l-6 6"/>',
  upload: '<path d="M12 16V4M7 9l5-5 5 5M4 20h16"/>',
  info: '<circle cx="12" cy="12" r="9"/><path d="M12 11v6M12 7.500v.01"/>',
  save: '<path d="M5 4h11l3 3v13H5z"/><path d="M8 4v5h7V4M8 20v-6h8v6"/>',
  folder: '<path d="M3 6h6l2 2h10v11H3z"/>',
  play: '<path d="M7 5l12 7-12 7z"/>',
  stop: '<rect x="6" y="6" width="12" height="12" rx="2"/>',
  reset: '<path d="M4 12a8 8 0 108-8 8 8 0 00-5.700 2.400L4 9M4 4v5h5"/>',
  compare: '<path d="M8 3v18M16 3v18M4 8h8M12 16h8"/>',
};
export function icon(name, cls = 'icon') {
  return `<svg class="${cls}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${ICONS[name] || ''}</svg>`;
}
export const ico = (name, cls) => h('span', { html: icon(name, cls), style: { display: 'inline-flex' } });

export function toast(message, kind = '') {
  const box = $('#toasts');
  const t = h('div', { class: `toast ${kind}`, role: kind === 'bad' ? 'alert' : null }, h('span', { html: icon(kind === 'bad' ? 'alert' : 'info') }), h('span', {}, message));
  box.append(t);
  setTimeout(() => { t.style.transition = 'opacity .4s'; t.style.opacity = 0; setTimeout(() => t.remove(), 450); }, kind === 'bad' ? 7000 : 3500);
}

export function debounce(fn, ms = 300) {
  let t;
  const d = (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); };
  d.cancel = () => clearTimeout(t);
  return d;
}
/** Call cb(width) when the element's rendered width changes (and once after it is first laid out). */
export function observeWidth(el, cb) {
  let last = -99, t;
  const ro = new ResizeObserver(() => {
    const w = el.getBoundingClientRect().width;
    if (w < 1 || Math.abs(w - last) < 8) return;
    last = w; clearTimeout(t); t = setTimeout(() => cb(w), 60);
  });
  ro.observe(el);
  return () => { clearTimeout(t); ro.disconnect(); };
}
export const reducedMotion = () => window.matchMedia('(prefers-reduced-motion: reduce)').matches;
export const dur = (ms) => (reducedMotion() ? 0 : ms);
export const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
export const fmt = {
  int: (n) => (n == null ? '–' : Number(n).toLocaleString('en-US')),
  num: (n, d = 3) => (n == null || Number.isNaN(n) ? '–' : Number(n).toFixed(d)),
  signed: (n, d = 3) => (n == null ? '–' : (n >= 0 ? '+' : '') + Number(n).toFixed(d)),
  pct: (n, d = 0) => (n == null ? '–' : (n * 100).toFixed(d) + '%'),
  time: (iso) => { try { return new Date(iso).toLocaleString(); } catch { return iso; } },
  secs: (s) => (s < 60 ? `${Math.round(s)} s` : `${Math.floor(s / 60)} min ${Math.round(s % 60)} s`),
};
// Okabe-Ito: distinguishable for common colour-vision deficiencies.
export const PALETTE = ['#0072B2', '#E69F00', '#009E73', '#CC79A7', '#56B4E9', '#D55E00', '#B8A800', '#7A7A7A'];
export const CLASS_COLOR = { target: 'var(--c-target)', stop: 'var(--c-stop)', timeout: 'var(--c-timeout)' };
export const ordinal = (n) => { const v = Math.round(n); const s = ['th', 'st', 'nd', 'rd'], m = v % 100; return v + (s[(m - 20) % 10] || s[m] || s[0]); };

export function emptyState(title, text, ...actions) {
  return h('div', { class: 'card empty' },
    h('div', { class: 'blobs', 'aria-hidden': 'true' }, h('i'), h('i'), h('i')),
    h('h2', {}, title), h('p', {}, text), actions.length ? h('div', { class: 'row' }, ...actions) : null);
}
