"""M3 acceptance: live session == batch run, rewind replays exactly, no future bar is ever sent,
subscribing mid-run back-fills only up to the current day."""
import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from engine.feed_temp import generate_synthetic
from engine.run import main as run_main
from tests.engine.test_runner import test_splits as splits_file
from ui.session import Session

ROOT = Path(__file__).resolve().parents[2]
DEMO = ROOT / "strategies" / "demo_v1.py"
BASE = ["strategies/buy_and_hold_spy.py", "strategies/buy_and_hold_universe.py"]
TIMELESS = {"start_time", "end_time", "run_id"}


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    out = tmp_path_factory.mktemp("syn_ui")
    generate_synthetic(out, tickers=8, start="2018-01-01", end="2018-12-31", seed=31)
    return out


def cfg(tmp_path, data, end="2018-09-28"):
    c = {"run": {"start_date": "2018-04-02", "end_date": end, "split": "development", "seed": 9},
         "data": {"bars_path": str(data / "bars"), "warmup": 60}, "baselines": BASE,
         "paths": {"runs": str(tmp_path / "runs"), "splits": str(splits_file(tmp_path))}}
    p = tmp_path / "cfg.yaml"
    p.write_text(yaml.safe_dump(c))
    return p


def test_live_session_equals_batch_run(tmp_path, data):
    c = cfg(tmp_path, data)
    batch = Path(run_main(["--strategy", str(DEMO), "--config", str(c), "--run-id", "batch"]))
    s = Session(DEMO, str(c), tickers=["T001"], run_id="live")
    while s.step() is not None:
        pass
    assert s.finished and s.run_dir.name == "live"
    for f in sorted(p.name for p in batch.iterdir()):
        if f.endswith(".parquet"):
            pd.testing.assert_frame_equal(pd.read_parquet(batch / f), pd.read_parquet(s.run_dir / f), obj=f)
        elif f == "meta.json":
            a, b = (json.loads((d / f).read_text()) for d in (batch, s.run_dir))
            assert {k: v for k, v in a.items() if k not in TIMELESS} == {k: v for k, v in b.items() if k not in TIMELESS}
        else:
            assert (batch / f).read_text() == (s.run_dir / f).read_text(), f
    reg = pd.read_parquet(tmp_path / "runs" / "registry.parquet")
    assert list(reg["run_id"]) == ["batch", "live"] and reg["mode"].iloc[1] == "live"


def test_seek_back_and_replay_reproduces_days(tmp_path, data):
    s = Session(DEMO, str(cfg(tmp_path, data)), tickers=["T001", "SPY"])
    first = [s.step() for _ in range(60)]
    s.seek(first[19]["date"])
    assert s.cursor == 19 and s.frontier == 60
    replay = [s.step() for _ in range(40)]
    strip = lambda ms: [{k: v for k, v in m.items() if k != "frontier"} for m in ms]
    assert strip(replay) == strip(first[20:60])
    more = s.step()                                 # past the frontier: computed live again
    assert s.frontier == 61 and more["date"] > first[-1]["date"]


def test_no_future_bar_is_ever_sent(tmp_path, data):
    s = Session(DEMO, str(cfg(tmp_path, data)), tickers=["T001", "T002"])
    sent = []
    for _ in range(50):
        sent.append(s.step())
    sent.append(s.seek(sent[10]["date"]))
    sent += s.subscribe(["T001", "T003", "SPY"])
    for _ in range(5):
        sent.append(s.step())
    src = pd.read_parquet(data / "bars")
    src["date"] = pd.to_datetime(src["date"]).dt.date.astype(str)
    close = {(r.ticker, r.date): r.close for r in src.itertuples()}
    viewed = None
    for m in sent:
        if m["type"] == "day":
            viewed = m["date"]
            for t, b in m["bars"].items():                # each bar is the viewed day's own bar
                assert b["c"] == pytest.approx(close[(t, m["date"])])
            for x in m["marks"] + m["zones"]:
                assert x["date"] <= m["date"]
        else:
            assert m["bars"] and all(b["date"] <= m["date"] for b in m["bars"])
            assert m["date"] == viewed
            for x in m["marks"] + m["zones"] + m["fills"]:
                assert x["date"] <= m["date"]


def test_subscribe_mid_run_backfills_up_to_current_day(tmp_path, data):
    s = Session(DEMO, str(cfg(tmp_path, data)), tickers=[])
    for _ in range(30):
        last = s.step()
    (h,) = s.subscribe(["T004"])
    assert h["bars"][-1]["date"] == last["date"]
    assert len(h["bars"]) > 30                         # includes warm-up history
    nxt = s.step()
    assert set(nxt["bars"]) == {"T004"}


def test_day_message_shape(tmp_path, data):
    s = Session(DEMO, str(cfg(tmp_path, data)), tickers=["SPY"])
    m = s.step()
    assert m["type"] == "day" and set(m["equity"]) == {"demo", "buy_and_hold_spy", "buy_and_hold_universe"}
    assert set(m["bars"]["SPY"]) == {"o", "h", "l", "c", "v"}
    for k in ("marks", "zones", "fills", "orders", "positions", "stats", "journal", "legs"):
        assert k in m
    json.dumps(m)                                      # serializable as sent


def test_session_refuses_test_split(tmp_path, data):
    from engine.safeguards import SplitError
    sp = tmp_path / "strict.yaml"
    sp.write_text("status: provisional\ndevelopment: [2000-01-01, 2017-12-31]\n"
                  "validation: [2018-01-01, 2018-03-31]\ntest: [2018-04-01, 2029-12-31]\n")
    c = yaml.safe_load(cfg(tmp_path, data).read_text())
    c["paths"]["splits"] = str(sp)
    c["run"]["split"] = None
    with pytest.raises(SplitError, match="final_evaluation"):
        Session(DEMO, c)
