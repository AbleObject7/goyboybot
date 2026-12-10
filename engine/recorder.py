"""Recorder: buffered writes of a run to runs/<run_id>/ (README section 11).

Daily tables are buffered and flushed once per simulated year as Parquet row
groups. The orders table is written once at the end with final statuses
(DEVLOG D11).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

S, F, I, D = pa.string(), pa.float64(), pa.int64(), pa.date32()

SCHEMAS = {
    "equity": [("date", D), ("cash", F), ("positions_value", F), ("equity", F)],
    "orders": [("order_id", I), ("date_submitted", D), ("ticker", S), ("side", S), ("type", S),
               ("qty", F), ("limit_price", F), ("stop_price", F), ("tif_days", I), ("parent_id", I),
               ("status", S), ("status_date", D), ("reject_reason", S)],
    "fills": [("fill_id", I), ("order_id", I), ("date", D), ("ticker", S), ("side", S), ("qty", F),
              ("price", F), ("commission", F), ("slippage", F)],
    "trades": [("trade_id", I), ("ticker", S), ("entry_date", D), ("entry_price", F), ("exit_date", D),
               ("exit_price", F), ("qty", F), ("exit_reason", S), ("r_multiple", F), ("pnl", F),
               ("net_return_pct", F)],
    "positions": [("date", D), ("ticker", S), ("qty", F), ("avg_price", F), ("market_value", F)],
    "journal": [("date", D), ("kind", S), ("ticker", S), ("message", S), ("fields", S)],
    "marks": [("date", D), ("ticker", S), ("kind", S), ("price", F), ("label", S)],
    "zones": [("date", D), ("ticker", S), ("zone_id", S), ("low", F), ("high", F)],
}


def _clean(v):
    if isinstance(v, float) and math.isnan(v):
        return None
    return v


def json_dump(obj, path: Path):
    """Deterministic JSON: sorted keys, NaN -> null, dates as ISO strings."""
    def fix(o):
        if isinstance(o, dict):
            return {str(k): fix(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [fix(v) for v in o]
        if isinstance(o, float) and not math.isfinite(o):
            return None
        if hasattr(o, "isoformat"):
            return o.isoformat()
        return o
    path.write_text(json.dumps(fix(obj), sort_keys=True, indent=2), encoding="utf-8")


class Recorder:
    def __init__(self, run_dir: Path, extra_equity_columns=()):
        """extra_equity_columns: one equity column per baseline (README 11)."""
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=False)
        schemas = dict(SCHEMAS)
        schemas["equity"] = SCHEMAS["equity"] + [(c, F) for c in extra_equity_columns]
        self._schemas = {k: pa.schema(v) for k, v in schemas.items()}
        self._buf = {k: [] for k in SCHEMAS if k != "orders"}
        self._writers = {}
        self._year = None

    def add(self, table: str, rows: list[dict]) -> None:
        self._buf[table].extend(rows)

    def end_day(self, date) -> None:
        """Flush when the simulated year changes."""
        if self._year is not None and date.year != self._year:
            self.flush()
        self._year = date.year

    def flush(self) -> None:
        for name, rows in self._buf.items():
            if not rows:
                continue
            schema = self._schemas[name]
            cols = {f.name: [_clean(r.get(f.name)) for r in rows] for f in schema}
            table = pa.table(cols, schema=schema)
            w = self._writers.get(name)
            if w is None:
                w = self._writers[name] = pq.ParquetWriter(self.run_dir / f"{name}.parquet", schema)
            w.write_table(table)
            rows.clear()

    def write_orders(self, records: list[dict]) -> None:
        schema = self._schemas["orders"]
        cols = {f.name: [_clean(r.get(f.name)) for r in records] for f in schema}
        pq.write_table(pa.table(cols, schema=schema), self.run_dir / "orders.parquet")

    def close(self) -> None:
        self.flush()
        for w in self._writers.values():
            w.close()
        for name in self._buf:  # empty tables still get a file with the right columns
            p = self.run_dir / f"{name}.parquet"
            if not p.exists():
                pq.write_table(self._schemas[name].empty_table(), p)
