/* Engine replay UI (ENGINE_SPEC M4). Talks to ui/server.py over a WebSocket.
   The server only ever sends data up to the viewed day; this file never asks for more. */
"use strict";

const $ = (id) => document.getElementById(id);
const SPEEDS = [1, 2, 5, 10, 20];
const COLORS = ["#2f6fde", "#e08a1e", "#7a5bd6", "#1f9d6b", "#d6455d", "#3aa6b9"];
const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();

const S = {
  ws: null, state: "idle", names: [], dates: [], cursor: -1, frontier: 0,
  charts: new Map(),            // ticker -> chart state
  equity: new Map(),            // name -> [{time, value}]
  eqSeries: new Map(), ddSeries: new Map(),
  last: null, fills: [], journal: [], dirty: false, scrubbing: false,
};

/* ------------------------------------------------------------------ helpers */
const fmtPct = (x) => (x == null || !isFinite(x)) ? "—" : (100 * x).toFixed(2) + "%";
const fmtNum = (x, d = 2) => (x == null || !isFinite(x)) ? "—" : Number(x).toFixed(d);
function chartOpts(height) {
  return {
    height, autoSize: true,
    layout: { background: { color: "transparent" }, textColor: css("--muted"), fontSize: 11 },
    grid: { vertLines: { color: css("--line") }, horzLines: { color: css("--line") } },
    rightPriceScale: { borderColor: css("--line") }, timeScale: { borderColor: css("--line") },
    crosshair: { mode: 0 },
  };
}
function send(m) { if (S.ws && S.ws.readyState === 1) S.ws.send(JSON.stringify(m)); }
function showError(msg) {
  const e = $("error"); e.textContent = msg; e.hidden = false;
  clearTimeout(showError.t); showError.t = setTimeout(() => (e.hidden = true), 8000);
}
function tickers() { return $("tickers").value.split(",").map((t) => t.trim().toUpperCase()).filter(Boolean); }

/* ------------------------------------------------------------------ ticker charts */
function ensureChart(t) {
  if (S.charts.has(t)) return S.charts.get(t);
  const box = document.createElement("div");
  box.className = "chart-box";
  box.innerHTML = `<div class="label">${t}</div><div class="chart"></div>`;
  $("chartGrid").appendChild(box);
  const chart = LightweightCharts.createChart(box.querySelector(".chart"), chartOpts(260));
  const candles = chart.addCandlestickSeries({
    upColor: css("--up"), downColor: css("--down"), borderVisible: false,
    wickUpColor: css("--up"), wickDownColor: css("--down"),
  });
  const c = { t, box, chart, candles, markers: [], zones: new Map(), zoneSeries: new Map(), legLines: [], lastTime: null };
  chart.subscribeCrosshairMove((p) => hover(c, p));
  S.charts.set(t, c);
  renderTabs();
  return c;
}
function removeChart(t) {
  const c = S.charts.get(t);
  if (!c) return;
  c.chart.remove(); c.box.remove(); S.charts.delete(t);
  renderTabs();
}
function renderTabs() {
  const el = $("tabs"); el.innerHTML = "";
  for (const t of S.charts.keys()) {
    const s = document.createElement("span");
    s.className = "tab"; s.textContent = t;
    const x = document.createElement("button"); x.textContent = "×"; x.title = "remove";
    x.onclick = () => { removeChart(t); send({ cmd: "subscribe", tickers: [...S.charts.keys()] }); };
    s.appendChild(x); el.appendChild(s);
  }
}
function markerFrom(kind, rec) {
  if (kind === "entry") return { time: rec.date, position: "belowBar", color: css("--up"), shape: "arrowUp",
    text: "", _d: `entry ${fmtNum(rec.qty, 2)} @ ${fmtNum(rec.price)}` };
  if (kind === "exit") return { time: rec.exit_date, position: "aboveBar", color: css("--down"), shape: "arrowDown",
    text: rec.exit_reason, _d: `exit ${rec.exit_reason} @ ${fmtNum(rec.exit_price)} · R ${fmtNum(rec.r_multiple)} · ${fmtPct(rec.net_return_pct)}` };
  return { time: rec.date, position: "inBar", color: css("--accent"), shape: "circle", text: rec.label || "",
    _d: `${rec.kind}: ${rec.label || ""} @ ${fmtNum(rec.price)}` };
}
function addMarkers(c, fills, trades, marks) {
  for (const f of fills) if (f.side === "buy") c.markers.push(markerFrom("entry", f));
  for (const tr of trades) c.markers.push(markerFrom("exit", tr));
  for (const m of marks) c.markers.push(markerFrom("mark", m));
  c.markers.sort((a, b) => (a.time < b.time ? -1 : a.time > b.time ? 1 : 0));
  c.candles.setMarkers(c.markers.map(({ _d, ...m }) => m));
}
/* zones: one stepped pair of dotted lines per zone id, carried forward day by day while fresh */
function zoneSeries(c, id) {
  if (!c.zoneSeries.has(id)) {
    const o = { color: css("--zone"), lineWidth: 1, lineStyle: 1, lineType: 1, priceLineVisible: false,
      lastValueVisible: false, crosshairMarkerVisible: false };
    c.zoneSeries.set(id, { lo: c.chart.addLineSeries(o), hi: c.chart.addLineSeries(o), data: [] });
  }
  return c.zoneSeries.get(id);
}
function setZone(c, z) { c.zones.set(z.zone_id, { low: z.low, high: z.high, since: z.date }); }
function extendZones(c, time) {
  for (const [id, z] of c.zones) {
    const s = zoneSeries(c, id);
    const last = s.data[s.data.length - 1];
    if (last && last.time >= time) continue;
    s.data.push({ time, lo: z.low, hi: z.high });
    s.lo.update({ time, value: z.low }); s.hi.update({ time, value: z.high });
  }
  pruneZones(c, time);
}
function pruneZones(c, time) {
  const keep = 12;                      // draw at most the 12 most recently changed zones
  if (c.zones.size <= keep) return;
  const ids = [...c.zones.entries()].sort((a, b) => (a[1].since < b[1].since ? 1 : -1)).slice(keep).map((x) => x[0]);
  for (const id of ids) {
    c.zones.delete(id);
    const s = c.zoneSeries.get(id);
    if (s) { c.chart.removeSeries(s.lo); c.chart.removeSeries(s.hi); c.zoneSeries.delete(id); }
  }
}
function setLegs(c, legs) {
  for (const l of c.legLines) c.candles.removePriceLine(l);
  c.legLines = legs.map((l) => c.candles.createPriceLine({
    price: l.price, color: l.kind === "stop" ? css("--down") : css("--up"), lineWidth: 1, lineStyle: 2,
    axisLabelVisible: true, title: l.kind,
  }));
}
function loadHistory(h) {
  const c = ensureChart(h.ticker);
  for (const s of c.zoneSeries.values()) { c.chart.removeSeries(s.lo); c.chart.removeSeries(s.hi); }
  c.zoneSeries.clear(); c.zones.clear(); c.markers = [];
  const bars = h.bars.map((b) => ({ time: b.date, open: b.o, high: b.h, low: b.l, close: b.c }));
  c.candles.setData(bars);
  c.lastTime = bars.length ? bars[bars.length - 1].time : null;
  const zonesByDate = new Map();
  for (const z of h.zones) { if (!zonesByDate.has(z.date)) zonesByDate.set(z.date, []); zonesByDate.get(z.date).push(z); }
  for (const b of bars) {
    for (const z of zonesByDate.get(b.time) || []) setZone(c, z);
    if (c.zones.size) extendZones(c, b.time);
  }
  addMarkers(c, h.fills, h.trades, h.marks);
  setLegs(c, []);
  c.chart.timeScale().scrollToRealTime();
}
function dayToChart(c, m) {
  const bar = m.bars[c.t];
  if (c.lastTime && m.date <= c.lastTime) return;    // after a seek the history message redraws
  if (bar) {
    c.candles.update({ time: m.date, open: bar.o, high: bar.h, low: bar.l, close: bar.c });
    c.lastTime = m.date;
    for (const z of m.zones.filter((z) => z.ticker === c.t)) setZone(c, z);
    if (c.zones.size) extendZones(c, m.date);
  }
  const fills = m.fills.filter((f) => f.ticker === c.t), trades = m.trades.filter((x) => x.ticker === c.t),
    marks = m.marks.filter((x) => x.ticker === c.t);
  if (fills.length || trades.length || marks.length) addMarkers(c, fills, trades, marks);
  setLegs(c, m.legs.filter((l) => l.ticker === c.t));
}
function hover(c, p) {
  const tip = $("tooltip");
  if (!p || !p.time || !p.point) { tip.hidden = true; return; }
  const ms = c.markers.filter((m) => m.time === p.time);
  if (!ms.length) { tip.hidden = true; return; }
  tip.innerHTML = `<b>${c.t} ${p.time}</b><br>` + ms.map((m) => m._d).join("<br>");
  const r = c.box.getBoundingClientRect();
  tip.style.left = Math.min(window.innerWidth - 290, r.left + p.point.x + 12) + "px";
  tip.style.top = r.top + p.point.y + 12 + "px";
  tip.hidden = false;
}

/* ------------------------------------------------------------------ portfolio */
let eqChart, ddChart;
function initPortfolio() {
  eqChart = LightweightCharts.createChart($("equityChart"), chartOpts(260));
  ddChart = LightweightCharts.createChart($("ddChart"), chartOpts(120));
  eqChart.priceScale("right").applyOptions({ mode: $("logScale").checked ? 1 : 0 });
  $("logScale").onchange = () => eqChart.priceScale("right").applyOptions({ mode: $("logScale").checked ? 1 : 0 });
  eqChart.timeScale().subscribeVisibleLogicalRangeChange((r) => r && ddChart.timeScale().setVisibleLogicalRange(r));
}
function resetPortfolio(names) {
  for (const s of S.eqSeries.values()) eqChart.removeSeries(s);
  for (const s of S.ddSeries.values()) ddChart.removeSeries(s);
  S.eqSeries.clear(); S.ddSeries.clear(); S.equity.clear();
  names.forEach((n, i) => {
    const color = COLORS[i % COLORS.length];
    S.eqSeries.set(n, eqChart.addLineSeries({ color, lineWidth: i ? 1 : 2, title: n, priceLineVisible: false }));
    S.ddSeries.set(n, ddChart.addLineSeries({ color, lineWidth: 1, priceLineVisible: false, lastValueVisible: false,
      priceFormat: { type: "percent" } }));
    S.equity.set(n, []);
  });
}
function equityToCharts(m) {
  for (const [n, arr] of S.equity) {
    let rewound = false;
    while (arr.length && arr[arr.length - 1].time >= m.date) { arr.pop(); rewound = true; }
    const p = { time: m.date, value: m.equity[n] };
    arr.push(p);
    if (rewound || arr.length === 1) {          // redraw everything up to the viewed day
      let peak = -Infinity;
      const dd = arr.map((x) => { peak = Math.max(peak, x.value); return { time: x.time, value: 100 * (x.value / peak - 1) }; });
      arr.peak = peak;
      S.eqSeries.get(n).setData(arr.slice());
      S.ddSeries.get(n).setData(dd);
    } else {
      arr.peak = Math.max(arr.peak, p.value);
      S.eqSeries.get(n).update(p);
      S.ddSeries.get(n).update({ time: p.time, value: 100 * (p.value / arr.peak - 1) });
    }
  }
}

/* ------------------------------------------------------------------ tables (throttled) */
const STATS = [["total_return", "Total return", fmtPct], ["cagr", "CAGR", fmtPct], ["max_drawdown", "Max drawdown", fmtPct],
  ["sharpe", "Sharpe", (x) => fmtNum(x)], ["trades", "Trades", (x) => x ?? "—"], ["win_rate", "Win rate", fmtPct],
  ["avg_r", "Average R", (x) => fmtNum(x)], ["exposure", "Exposure", fmtPct]];
function rows(el, head, data) {
  el.innerHTML = `<tr>${head.map((h) => `<th>${h}</th>`).join("")}</tr>` +
    data.map((r) => `<tr>${r.map((v, i) => `<td${i === 1 && head[1] === "Kind" ? ` class="kind-${v}"` : ""}>${v ?? ""}</td>`).join("")}</tr>`).join("");
}
function render() {
  S.dirty = false;
  const m = S.last;
  if (!m) return;
  $("date").textContent = m.date;
  if (!S.scrubbing) { $("scrub").max = Math.max(0, S.frontier - 1); $("scrub").value = S.cursor; }
  rows($("stats"), ["", ...S.names], STATS.map(([k, label, f]) => [label, ...S.names.map((n) => f((m.stats[n] || {})[k]))]));
  rows($("positions"), ["Ticker", "Qty", "Avg", "Value"], m.positions.map((p) => [p.ticker, fmtNum(p.qty), fmtNum(p.avg_price), fmtNum(p.market_value)]));
  rows($("orders"), ["Id", "Ticker", "Type", "Qty", "Price", "Until"], m.orders.map((o) => [o.order_id, o.ticker, o.type, fmtNum(o.qty), fmtNum(o.limit_price ?? o.stop_price), o.tif_days ?? ""]));
  rows($("fills"), ["Date", "Ticker", "Side", "Qty", "Price"], S.fills.slice(-200).reverse().map((f) => [f.date, f.ticker, f.side, fmtNum(f.qty), fmtNum(f.price)]));
  const q = $("journalFilter").value.trim().toLowerCase();
  const j = S.journal.filter((r) => !q || `${r.kind} ${r.ticker} ${r.message} ${r.fields}`.toLowerCase().includes(q));
  rows($("journal"), ["Date", "Kind", "Ticker", "Message", "Details"], j.slice(-300).reverse().map((r) => [r.date, r.kind, r.ticker ?? "", r.message, r.fields === "{}" ? "" : r.fields]));
}
function schedule() { if (!S.dirty) { S.dirty = true; requestAnimationFrame(render); } }

/* ------------------------------------------------------------------ messages */
function onDay(m) {
  S.cursor = m.cursor; S.frontier = m.frontier; S.dates[m.cursor] = m.date;
  const rewound = S.last && m.date <= S.last.date;
  if (rewound) {
    S.fills = S.fills.filter((f) => f.date < m.date);
    S.journal = S.journal.filter((r) => r.date < m.date);
  }
  S.fills.push(...m.fills); S.journal.push(...m.journal);
  if (S.fills.length > 2000) S.fills = S.fills.slice(-1000);
  if (S.journal.length > 4000) S.journal = S.journal.slice(-2000);
  S.last = m;
  for (const c of S.charts.values()) dayToChart(c, m);
  equityToCharts(m);
  schedule();
}
function onStatus(m) {
  S.state = m.state;
  $("state").textContent = m.state;
  if (m.names && m.names.join() !== S.names.join()) { S.names = m.names; resetPortfolio(m.names); }
  $("rate").textContent = m.state === "playing" ? `${m.days_per_sec ?? 0} days/s` : "";
  const ready = m.state !== "idle" && m.state !== "loading";
  for (const id of ["play", "step", "max"]) $(id).disabled = !ready || m.state === "finished";
  $("scrub").disabled = !ready;
  $("play").textContent = m.state === "playing" ? "Pause" : "Play";
  $("max").classList.toggle("on", m.speed === "max");
  if (m.date) $("date").textContent = m.date;
}
function connect() {
  const ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
  ws.onmessage = (ev) => {
    const m = JSON.parse(ev.data);
    if (m.type === "day") onDay(m);
    else if (m.type === "history") loadHistory(m);
    else if (m.type === "status") onStatus(m);
    else if (m.type === "error") showError(m.message);
  };
  ws.onclose = () => { $("state").textContent = "disconnected"; setTimeout(connect, 2000); };
  S.ws = ws;
}

/* ------------------------------------------------------------------ controls */
async function loadChoices() {
  try {
    const r = await (await fetch("/api/choices")).json();
    const fill = (el, items, pref) => {
      el.innerHTML = items.map((x) => `<option${x.includes(pref) ? " selected" : ""}>${x}</option>`).join("");
    };
    fill($("strategy"), r.strategies, "demo_v1");
    fill($("config"), r.configs, "synthetic.example");
  } catch (e) { showError("could not load strategy and config lists"); }
}
function wire() {
  $("start").onclick = () => {
    for (const t of [...S.charts.keys()]) removeChart(t);
    S.fills = []; S.journal = []; S.last = null; S.dates = []; S.names = [];
    for (const t of tickers()) ensureChart(t);
    send({ cmd: "start", strategy: $("strategy").value, config: $("config").value, tickers: tickers(),
      start_date: $("from").value || null, end_date: $("to").value || null,
      data: $("datafolder").value.trim() || null });
  };
  $("play").onclick = () => send({ cmd: S.state === "playing" ? "pause" : "play" });
  $("step").onclick = () => send({ cmd: "step" });
  $("speed").oninput = () => {
    const v = SPEEDS[+$("speed").value]; $("speedLabel").textContent = `${v}/s`;
    send({ cmd: "speed", days_per_sec: v });
  };
  $("max").onclick = () => send({ cmd: "speed", days_per_sec: "max" });
  $("scrub").oninput = () => { S.scrubbing = true; const d = S.dates[+$("scrub").value]; if (d) $("date").textContent = d; };
  $("scrub").onchange = () => {
    S.scrubbing = false;
    const d = S.dates[+$("scrub").value];
    if (d) send({ cmd: "seek", date: d });
  };
  $("addTicker").onkeydown = (e) => {
    if (e.key !== "Enter") return;
    const t = e.target.value.trim().toUpperCase(); e.target.value = "";
    if (t && !S.charts.has(t)) { ensureChart(t); send({ cmd: "subscribe", tickers: [...S.charts.keys()] }); }
  };
  $("journalFilter").oninput = schedule;
  $("speedLabel").textContent = `${SPEEDS[+$("speed").value]}/s`;
}

initPortfolio();
wire();
loadChoices();
connect();
