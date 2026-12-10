"""The synthetic generator: deterministic, realistic, and its planted / null signal is what it claims."""
import numpy as np
import pandas as pd

from ml.synthetic import PLANTED_FEATURES, generate


def _frame(signal, seed=1, rows=20000, **kw):
    t, meta = generate(rows, "2010-01-01", "2020-12-31", signal, seed, **kw)
    for c in ("signal_date", "entry_date", "exit_date"):
        t[c] = pd.to_datetime(t[c])
    return t, meta


def test_deterministic_per_seed():
    a, _ = generate(2000, "2010-01-01", "2014-12-31", "planted", 5)
    b, _ = generate(2000, "2010-01-01", "2014-12-31", "planted", 5)
    c, _ = generate(2000, "2010-01-01", "2014-12-31", "planted", 6)
    pd.testing.assert_frame_equal(a, b)
    assert not a["f_zone_width"].equals(c["f_zone_width"])


def test_structure_matches_the_brief():
    t, meta = _frame("planted")
    feats = [c for c in t.columns if c.startswith("f_")]
    assert len(feats) == 20
    mix = t["label"].value_counts(normalize=True)
    assert abs(mix["target"] - 0.30) < 0.02 and abs(mix["stop"] - 0.45) < 0.02 and abs(mix["timeout"] - 0.25) < 0.02
    assert 0.03 < t[feats].isna().to_numpy().mean() < 0.07            # about 5% missing
    assert t["signal_id"].is_unique
    per_day = t.groupby("signal_date").size()
    assert per_day.max() >= 3 * per_day.median()                        # busy days
    gap = np.busday_count(t["entry_date"].values.astype("datetime64[D]"), t["exit_date"].values.astype("datetime64[D]"))
    assert gap.min() >= 0 and gap.max() <= 4                            # exits 1-5 sessions after entry (entry = session 1)
    assert (gap[t["label"] == "timeout"] == 4).all()
    assert (t["entry_date"] > t["signal_date"]).all() and (t["exit_date"] >= t["entry_date"]).all()


def test_r_realized_follows_the_label():
    t, _ = _frame("planted", rows=5000)
    assert np.allclose(t.loc[t.label == "target", "r_realized"], 2 - t.loc[t.label == "target", "cost_r"])
    assert np.allclose(t.loc[t.label == "stop", "r_realized"], -1 - t.loc[t.label == "stop", "cost_r"])
    to = t[t.label == "timeout"]
    assert ((to["r_realized"] + to["cost_r"]).between(-1, 2)).all()


def test_planted_features_predict_the_label_and_null_ones_do_not():
    planted, meta = _frame("planted")
    null, _ = _frame("none")
    assert meta["planted_features"] == PLANTED_FEATURES

    def spread(t, col):  # target rate in top vs bottom third of a feature
        x = t[col]
        lo, hi = x.quantile([1 / 3, 2 / 3])
        return abs((t.label[x >= hi] == "target").mean() - (t.label[x <= lo] == "target").mean())

    assert spread(planted, "f_approach_speed") > 0.08
    assert spread(planted, "f_dist_next_zone") > 0.05
    for col in [c for c in null.columns if c.startswith("f_")]:
        assert spread(null, col) < 0.04, col                           # nothing is predictive in the null table
    assert abs((null.label[null.setup == "S1"] == "target").mean() - (null.label[null.setup == "S2"] == "target").mean()) < 0.03
    assert null["cost_r"].nunique() == 1                                # constant cost, or the null would have an exploitable edge


def test_drifting_effect_changes_sign_over_the_years():
    t, _ = _frame("planted", rows=60000)
    early, late = t[t.signal_date.dt.year <= 2011], t[t.signal_date.dt.year >= 2019]

    def corr(d):
        d = d.dropna(subset=["f_market_trend"])
        return np.corrcoef(d["f_market_trend"], (d.label == "target").astype(float))[0, 1]

    assert corr(early) > 0.05 and corr(late) < corr(early) - 0.05


def test_alt_schema_has_other_names_and_count():
    t, meta = generate(3000, "2012-03-01", "2022-06-30", "planted", 2, "alt")
    assert "date_signal" in t.columns and "signal_date" not in t.columns
    feats = [c for c in t.columns if c.startswith("f_")]
    assert len(feats) == 14 and "f_zone_width" not in feats and "f_width" in feats
    assert meta["column_map_for_config"]["date_signal"] == "signal_date"
