// A Session folds the stream of training events (contract 9.5) into the state the Training screen draws.
// The same class serves a live run and the replay of a past run.
import { api, openRunSocket } from './api.js';

export class Session {
  constructor(kind = 'live') { this.kind = kind; this.listeners = new Set(); this.reset(); }
  reset() {
    Object.assign(this, {
      events: [], runId: null, status: 'idle', windows: [], models: [], trials: [], fraction: 0, stage: '',
      done: new Map(), evals: {}, current: null, startedAt: null, error: null, summary: null, config: null, datasetHash: null, endedAt: null,
    });
    this.emit('reset');
  }
  push(ev) {
    this.events.push(ev);
    switch (ev.type) {
      case 'run_started':
        Object.assign(this, { runId: ev.run_id, status: 'running', windows: ev.windows || [], models: ev.models || [], config: ev.config, datasetHash: ev.dataset_hash, startedAt: Date.parse(ev.ts) });
        break;
      case 'progress': this.fraction = ev.fraction; this.stage = ev.stage; break;
      case 'window_started': this.current = { window: ev.window, model: ev.model }; break;
      case 'trial': this.trials.push(ev); break;
      case 'window_finished': this.done.set(`${ev.window}|${ev.model}`, ev); break;
      case 'evaluation_finished': this.evals[ev.model] = ev; break;
      case 'error': this.error = ev; break;
      case 'run_finished': this.status = ev.status; this.summary = ev.summary; this.endedAt = Date.parse(ev.ts); if (ev.status === 'completed') this.fraction = 1; break;
      default: break;
    }
    this.emit(ev.type, ev);
  }
  get running() { return this.status === 'running'; }
  windowDone(w) { return this.models.length > 0 && this.models.every((m) => this.done.has(`${w}|${m}`)); }
  ringFraction(w, i) {
    if (this.windowDone(w)) return 1;
    if (!this.running && this.status !== 'idle') return 0;
    return Math.max(0, Math.min(1, this.fraction * this.windows.length - i));
  }
  on(fn) { this.listeners.add(fn); return () => this.listeners.delete(fn); }
  emit(type, ev) { this.listeners.forEach((fn) => fn(type, ev, this)); }
}

export const live = new Session('live');
export const replay = new Session('replay');
let socket = null;

/** Follow a run that the server is training (replays what was already emitted, then streams). */
export function follow(runId) {
  if (socket) { socket.onclose = null; socket.close(); }
  live.reset();
  live.runId = runId;
  socket = openRunSocket(runId, (ev) => live.push(ev), async () => {
    socket = null;
    if (live.runId === runId && live.running) {         // the socket dropped mid-run: fetch what we missed
      try { const all = await api.events(runId); all.slice(live.events.length).forEach((ev) => live.push(ev)); } catch { /* the run may still be going; user can reload */ }
    }
  });
}

/** Re-play a past run's events with their original rhythm, compressed into about `seconds`. */
export async function startReplay(runId, seconds = 18) {
  stopReplay();
  const events = await api.events(runId);
  replay.reset();
  replay.runId = runId;
  const t0 = Date.parse(events[0]?.ts), t1 = Date.parse(events.at(-1)?.ts);
  const scale = Math.min(1, (seconds * 1000) / Math.max(t1 - t0, 1));
  const start = performance.now();
  let i = 0;
  const tick = () => {
    const elapsed = performance.now() - start;
    while (i < events.length && (Date.parse(events[i].ts) - t0) * scale <= elapsed) replay.push(events[i++]);
    replay._timer = i < events.length ? requestAnimationFrame(tick) : null;
  };
  tick();
}
export function stopReplay() { if (replay._timer) cancelAnimationFrame(replay._timer); replay._timer = null; }
