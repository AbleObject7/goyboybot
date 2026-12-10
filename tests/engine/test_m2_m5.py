"""M2 (strategy loader, fingerprints, versions, baselines, multi-strategy) and M5 (split guard,
trial registry) acceptance tests."""
import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from engine.feed_temp import DataFeed, generate_synthetic
from engine.run import build_runner, main as run_main
from engine.safeguards import SplitError
from engine.strategy_loader import StrategyLoadError, fingerprints, load_strategy
from tests.engine.test_runner import test_splits as splits_file

ROOT = Path(__file__).resolve().parents[2]
DEMO1, DEMO2 = ROOT / "strategies" / "demo_v1.py", ROOT / "strategies" / "demo_v2.py"
SPY, UNI = "strategies/buy_and_hold_spy.py", "strategies/buy_and_hold_universe.py"


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    out = tmp_path_factory.mktemp("syn_m2")
    generate_synthetic(out, tickers=12, start="2018-01-01", end="2019-12-31", seed=21)
    return out


def config(tmp_path, data, start="2018-03-01", end="2019-06-28", baselines=(), split="development", **extra):
    c = {"run": {"start_date": start, "end_date": end, "split": split, "final_evaluation": False, "seed": 3},
         "costs": {"commission_bps": 1, "slippage_bps": 4},
         "data": {"bars_path": str(data / "bars"), "warmup": 60},
         "baselines": list(baselines), "strategy_overrides": {},
         "paths": {"runs": str(tmp_path / "runs"), "splits": str(splits_file(tmp_path))}}
    for k, v in extra.items():
        c[k] = {**c.get(k, {}), **v} if isinstance(v, dict) else v
    p = tmp_path / f"cfg_{len(list(tmp_path.glob('cfg_*')))}.yaml"
    p.write_text(yaml.safe_dump(c))
    return p


# ------------------------------------------------------------------ loader
@pytest.mark.parametrize("missing,msg", [("STRATEGY", "STRATEGY"), ("PARAMS", "PARAMS"),
                                         ("Strategy", "Strategy class"), ("on_bar", "on_bar")])
def test_loader_rejects_incomplete_strategies(tmp_path, missing, msg):
    parts = {"STRATEGY": 'STRATEGY = {"name": "x", "version": 1, "description": "", "parent": None}\n',
             "PARAMS": "PARAMS = {}\n",
             "Strategy": "class Strategy:\n    def on_bar(self, ctx):\n        pass\n"}
    if missing == "on_bar":
        parts["Strategy"] = "class Strategy:\n    pass\n"
    else:
        parts.pop(missing)
    f = tmp_path / "bad.py"
    f.write_text("".join(parts.values()))
    with pytest.raises(StrategyLoadError, match=msg):
        load_strategy(f)


def test_loader_overrides_and_unknown_keys():
    s = load_strategy(DEMO1, {"lookback": 25})
    assert s.params["lookback"] == 25 and s.meta["name"] == "demo" and s.meta["file"] == "demo_v1.py"
    with pytest.raises(StrategyLoadError, match="unknown"):
        load_strategy(DEMO1, {"lookbak": 25})


def test_fingerprint_follows_imported_layers(tmp_path):
    root = tmp_path / "proj"
    (root / "layers" / "a").mkdir(parents=True)
    (root / "layers" / "common").mkdir(parents=True)
    (root / "strategies").mkdir()
    (root / "layers" / "a" / "zones_v1.py").write_text("from layers.common.ind import f\n")
    (root / "layers" / "common" / "ind.py").write_text("def f(): return 1\n")
    (root / "layers" / "a" / "other_v1.py").write_text("x = 1\n")
    s = root / "strategies" / "s_v1.py"
    s.write_text("import numpy\nfrom layers.a.zones_v1 import x\n")
    fp, files = fingerprints(s, root)
    assert set(files) == {"layers/a/zones_v1.py", "layers/common/ind.py"}
    (root / "layers" / "a" / "other_v1.py").write_text("x = 2\n")         # unrelated file
    assert fingerprints(s, root)[0] == fp
    (root / "layers" / "common" / "ind.py").write_text("def f(): return 2\n")  # imported transitively
    assert fingerprints(s, root)[0] != fp


def test_demo_v2_derives_from_v1_in_its_fingerprint():
    v2 = load_strategy(DEMO2)
    assert "strategies/demo_v1.py" in v2.layer_fingerprints
    assert "layers/common/indicators.py" in v2.layer_fingerprints
    assert v2.params["lookback"] == 30 and load_strategy(DEMO1).params["lookback"] == 20


# ------------------------------------------------------------------ versions and baselines
def test_v2_runs_and_v1_results_unchanged(tmp_path, data):
    cfg = config(tmp_path, data)
    a = Path(run_main(["--strategy", str(DEMO1), "--config", str(cfg), "--run-id", "v1a"]))
    b = Path(run_main(["--strategy", str(DEMO2), "--config", str(cfg), "--run-id", "v2"]))
    c = Path(run_main(["--strategy", str(DEMO1), "--config", str(cfg), "--run-id", "v1b"]))
    pd.testing.assert_frame_equal(pd.read_parquet(a / "equity.parquet"), pd.read_parquet(c / "equity.parquet"))
    assert not pd.read_parquet(a / "fills.parquet").equals(pd.read_parquet(b / "fills.parquet"))
    assert len(pd.read_parquet(a / "trades.parquet")) > 5
    assert len(pd.read_parquet(a / "zones.parquet")) > 0 and len(pd.read_parquet(a / "marks.parquet")) > 0
    m1, m2 = (json.loads((d / "meta.json").read_text()) for d in (a, b))
    assert m1["strategy_fingerprint"] != m2["strategy_fingerprint"] and m1["strategy"]["version"] == 1


def test_baselines_match_hand_calculation(tmp_path, data):
    cfg = config(tmp_path, data, baselines=[SPY, UNI])
    d = Path(run_main(["--strategy", str(DEMO1), "--config", str(cfg), "--run-id", "multi"]))
    eq = pd.read_parquet(d / "equity.parquet")
    assert {"equity", "buy_and_hold_spy", "buy_and_hold_universe"} <= set(eq.columns)
    stats = json.loads((d / "stats.json").read_text())
    assert set(stats) == {"demo", "buy_and_hold_spy", "buy_and_hold_universe"}

    feed = DataFeed(data / "bars", start="2018-03-01", end="2019-06-28", warmup=60)
    cal = feed.calendar()
    c = 5 / 1e4
    feed.set_today(cal[0])
    tickers = [t for t in sorted(feed.universe()) if t != "SPY"]
    first = {t: feed.bar(t)["close"] for t in feed.universe()}
    feed.set_today(cal[1])
    opens = {t: feed.bar(t)["open"] for t in first}
    for d in cal[2:]:
        feed.set_today(d)
    last = {t: feed.history(t, 1)["close"].iloc[-1] for t in first}
    # SPY: qty = 98% of cash at day 1's close, filled at day 2's open with costs
    q = 10000 * 0.98 / first["SPY"]
    spy = 10000 - q * opens["SPY"] * (1 + c) + q * last["SPY"]
    assert eq["buy_and_hold_spy"].iloc[-1] == pytest.approx(spy, rel=1e-9)
    budget = 10000 * 0.98 / len(tickers)
    cash = 10000 - sum(budget / first[t] * opens[t] * (1 + c) for t in tickers)
    uni = cash + sum(budget / first[t] * last[t] for t in tickers)
    assert eq["buy_and_hold_universe"].iloc[-1] == pytest.approx(uni, rel=1e-9)
    assert stats["buy_and_hold_spy"]["total_return"] == pytest.approx(spy / 10000 - 1, rel=1e-9)


def test_baselines_do_not_change_the_strategy(tmp_path, data):
    a = Path(run_main(["--strategy", str(DEMO1), "--config", str(config(tmp_path, data)), "--run-id", "alone"]))
    b = Path(run_main(["--strategy", str(DEMO1), "--config", str(config(tmp_path, data, baselines=[SPY, UNI])),
                       "--run-id", "with"]))
    ea, eb = pd.read_parquet(a / "equity.parquet"), pd.read_parquet(b / "equity.parquet")
    pd.testing.assert_frame_equal(ea, eb[ea.columns])
    pd.testing.assert_frame_equal(pd.read_parquet(a / "fills.parquet"), pd.read_parquet(b / "fills.parquet"))


# ------------------------------------------------------------------ M5: split guard and registry
def test_test_period_refused_without_final_evaluation(tmp_path, data):
    sp = tmp_path / "splits_strict.yaml"
    sp.write_text("status: provisional\ndevelopment: [2000-01-01, 2018-12-31]\n"
                  "validation: [2019-01-01, 2019-06-30]\ntest: [2019-07-01, 2029-12-31]\n")
    cfg = config(tmp_path, data, start="2019-07-01", end="2019-12-31", split="test",
                 paths={"splits": str(sp)})
    with pytest.raises(SplitError, match="final_evaluation"):
        run_main(["--strategy", str(DEMO1), "--config", str(cfg), "--run-id", "t"])
    cfg = config(tmp_path, data, start="2019-07-01", end="2019-12-31", split="test",
                 paths={"splits": str(sp)}, run={"final_evaluation": True})
    run_main(["--strategy", str(DEMO1), "--config", str(cfg), "--run-id", "t1"])
    with pytest.raises(SplitError, match="already"):            # used once
        run_main(["--strategy", str(DEMO1), "--config", str(cfg), "--run-id", "t2"])


def test_declared_split_must_match_dates(tmp_path, data):
    cfg = config(tmp_path, data, split="validation")
    with pytest.raises(SplitError, match="config says"):
        run_main(["--strategy", str(DEMO1), "--config", str(cfg), "--run-id", "x"])


def test_every_batch_run_is_registered_including_failures(tmp_path, data):
    cfg = config(tmp_path, data, end="2018-06-29")
    run_main(["--strategy", str(DEMO1), "--config", str(cfg), "--run-id", "ok1", "--notes", "first"])
    bad = tmp_path / "crash_v1.py"
    bad.write_text('STRATEGY = {"name": "crash", "version": 1, "description": "", "parent": None}\n'
                   "PARAMS = {}\nclass Strategy:\n    def on_bar(self, ctx):\n"
                   "        if ctx.today.month == 4:\n            raise RuntimeError('boom')\n")
    with pytest.raises(RuntimeError, match="boom"):
        run_main(["--strategy", str(bad), "--config", str(cfg), "--run-id", "bad1"])
    reg = pd.read_parquet(tmp_path / "runs" / "registry.parquet")
    assert list(reg["run_id"]) == ["ok1", "bad1"] and list(reg["status"]) == ["ok", "failed"]
    assert reg["notes"].iloc[0] == "first" and reg["strategy_fingerprint"].notna().all()
    assert reg["data_version"].str.startswith("files:").all() and "boom" in reg["error"].iloc[1]
    assert '"demo"' in reg["headline"].iloc[0]


def test_build_runner_with_in_memory_feed(tmp_path, data):
    feed = DataFeed(data / "bars", start="2018-03-01", end="2018-04-30", warmup=60)
    r = build_runner(yaml.safe_load(config(tmp_path, data).read_text()), DEMO1, run_id="mem", feed=feed)
    r.run()
    assert set(r.final_stats) == {"demo"}
