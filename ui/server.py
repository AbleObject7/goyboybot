"""Live simulation server (ENGINE_SPEC M3): python -m ui.server, then open http://localhost:8000

One WebSocket connection drives one Session. Client -> server commands:
  {"cmd":"start", "strategy":path, "config":path, "tickers":[...], "start_date":?, "end_date":?, "data":?}
  ("data": optional bars path or ticker folder, overriding the config's data.bars_path)
  {"cmd":"play"} / {"cmd":"pause"} / {"cmd":"step"}
  {"cmd":"speed", "days_per_sec": n | "max"}
  {"cmd":"seek", "date": d}
  {"cmd":"subscribe", "tickers":[...]}
Server -> client: "day" messages (one per simulated day), "history" messages (chart back-fill on
subscribe), "status" messages and "error" messages.

Speed only changes the wait between days; every day passes through the full pipeline. Max = no
wait. The status message reports the measured days/sec.
"""
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from ui.session import Session

ROOT = Path(__file__).resolve().parents[1]
WEB = Path(__file__).resolve().parent / "web"
PORT = 8000

app = FastAPI(title="tradinbot engine")
app.mount("/static", StaticFiles(directory=WEB), name="static")


@app.middleware("http")
async def no_cache(request, call_next):
    """The UI files change while we develop; never let the browser serve a stale copy."""
    resp = await call_next(request)
    resp.headers["Cache-Control"] = "no-store"
    return resp


@app.get("/")
def index():
    return FileResponse(WEB / "index.html")


@app.get("/api/choices")
def choices():
    """Strategy files and configs the session setup can pick from."""
    strategies = sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "strategies").glob("*.py")
                        if p.name != "__init__.py")
    configs = sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "configs").glob("*.yaml")
                     if not p.name.startswith("splits"))
    return JSONResponse({"strategies": strategies, "configs": configs})


class Controller:
    """State machine for one connection: idle -> paused <-> playing -> finished."""

    def __init__(self, send):
        self.send = send
        self.session: Session | None = None
        self.state = "idle"
        self.delay = 0.2            # seconds between days (5 days/sec)
        self.task: asyncio.Task | None = None

    async def status(self):
        if self.session is None:
            await self.send({"type": "status", "state": self.state})
            return
        st = self.session.status(self.state)
        st["days_per_sec"] = round(self.session.days_per_sec(), 1)
        st["speed"] = "max" if self.delay == 0 else round(1 / self.delay, 2)
        await self.send(st)

    async def handle(self, msg: dict):
        cmd = msg.get("cmd")
        if cmd == "start":
            await self.stop_playing()
            if self.session is not None:
                self.session.close()
            overrides = {"run": {k2: msg[k] for k, k2 in (("start_date", "start_date"), ("end_date", "end_date"))
                                 if msg.get(k)}}
            if msg.get("data"):
                overrides["data"] = {"bars_path": msg["data"]}
            await self.send({"type": "status", "state": "loading"})     # a big data folder takes ~1 min
            self.session = await asyncio.to_thread(
                Session, ROOT / msg["strategy"], str(ROOT / msg["config"]) if not Path(msg["config"]).is_absolute()
                else msg["config"], msg.get("tickers") or [], None, overrides)
            self.state = "paused"
            for h in self.session.subscribe(self.session.tickers):
                await self.send(h)
            await self.status()
        elif self.session is None:
            raise ValueError("start a session first")
        elif cmd == "play":
            if self.state != "finished":
                self.state = "playing"
                self.session.reset_rate()
                if self.task is None or self.task.done():
                    self.task = asyncio.create_task(self.play_loop())
            await self.status()
        elif cmd == "pause":
            await self.stop_playing()
            await self.status()
        elif cmd == "step":
            await self.stop_playing()
            await self.one_day()
            await self.status()
        elif cmd == "speed":
            v = msg.get("days_per_sec")
            self.delay = 0.0 if v == "max" else 1.0 / max(0.1, min(float(v), 1000.0))
            self.session.reset_rate()
            await self.status()
        elif cmd == "seek":
            await self.stop_playing()
            await self.send(self.session.seek(msg["date"]))
            for h in self.session.subscribe(self.session.tickers):
                await self.send(h)
            self.state = "paused"
            await self.status()
        elif cmd == "subscribe":
            for h in self.session.subscribe(msg.get("tickers") or []):
                await self.send(h)
        else:
            raise ValueError(f"unknown command {cmd!r}")

    async def one_day(self):
        m = self.session.step()
        if m is None:
            self.state = "finished"
            return False
        await self.send(m)
        if self.session.at_end():
            self.state = "finished"
            return False
        return True

    async def play_loop(self):
        n = 0
        try:
            while self.state == "playing":
                if not await self.one_day():
                    await self.status()
                    return
                n += 1
                if self.delay:
                    await asyncio.sleep(self.delay)
                else:
                    await asyncio.sleep(0)
                if n % 20 == 0:
                    await self.status()
        except Exception as exc:  # report instead of dying silently
            self.state = "paused"
            await self.send({"type": "error", "message": f"{type(exc).__name__}: {exc}"})

    async def stop_playing(self):
        if self.state == "playing":
            self.state = "paused"
        if self.task is not None and not self.task.done():
            await self.task
        self.task = None

    async def close(self):
        await self.stop_playing()
        if self.session is not None:
            self.session.close()


@app.websocket("/ws")
async def ws(websocket: WebSocket):
    await websocket.accept()

    async def send(m):
        await websocket.send_text(json.dumps(m, default=str))

    ctl = Controller(send)
    await ctl.status()
    try:
        while True:
            raw = await websocket.receive_text()
            try:
                await ctl.handle(json.loads(raw))
            except WebSocketDisconnect:
                raise
            except Exception as exc:
                await send({"type": "error", "message": f"{type(exc).__name__}: {exc}"})
    except WebSocketDisconnect:
        await ctl.close()


def main(argv=None):
    import uvicorn
    ap = argparse.ArgumentParser(prog="python -m ui.server")
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--host", default="127.0.0.1")
    a = ap.parse_args(argv)
    print(f"open http://localhost:{a.port}")
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
