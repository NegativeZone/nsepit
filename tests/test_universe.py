import numpy as np
import pandas as pd

from nsepit.universe import liquidity_universe, universe_summary


def make_long():
    """30 trading days, fabricated symbols. DODO stops trading on day 15
    (the delisting case the bhavcopy uniquely preserves). FAKEETF carries an
    INF ISIN. SMALL sits below the liquidity floor."""
    cal = pd.bdate_range("2021-01-01", periods=30)
    rows = []
    spec = {
        "LIQA": (1e9, "INE0TEST0001", None),
        "DODO": (6e8, "INE0TEST0002", 15),
        "LIQB": (5e8, "INE0TEST0003", None),
        "SMALL": (1e6, "INE0TEST0004", None),
        "FAKEETF": (9e8, "INF0TEST0001", None),
    }
    for i, d in enumerate(cal):
        for sym, (val, isin, dies) in spec.items():
            if dies is not None and i >= dies:
                continue
            rows.append({"date": d, "sym": sym, "open": 100.0, "high": 101.0,
                         "low": 99.0, "close": 100.0, "prevclose": 100.0,
                         "vol": 1000.0, "val": val, "isin": isin})
    return pd.DataFrame(rows)


KW = dict(top_n=2, adv_window=3, adv_floor=1e7, min_history=5, min_periods=2)


def test_survivorship_free_and_ranked():
    uni = liquidity_universe(make_long(), **KW)
    # while DODO trades it outranks LIQB for the second slot
    d_alive = uni.index[10]
    assert set(uni.columns[uni.loc[d_alive]]) == {"LIQA", "DODO"}
    # after DODO's delisting the trailing median runs dry and LIQB re-enters
    d_after = uni.index[-1]
    assert set(uni.columns[uni.loc[d_after]]) == {"LIQA", "LIQB"}
    # membership history preserves the dead name: that is the whole point
    assert uni["DODO"].any()
    assert not uni["DODO"].iloc[-1]


def test_floor_and_etf_and_history():
    uni = liquidity_universe(make_long(), **KW)
    assert not uni["SMALL"].any()          # below floor and rank
    assert "FAKEETF" not in uni.columns or not uni["FAKEETF"].any()
    # warmup: nobody qualifies before min_history observations
    assert not uni.iloc[:4].any().any()


def test_etf_kept_when_equities_only_off():
    uni = liquidity_universe(make_long(), equities_only=False, **KW)
    assert uni["FAKEETF"].any()


def test_short_window_clamps_the_warmup_guard():
    # a window shorter than min_periods used to raise out of pandas, which
    # made every --adv-window below 20 unreachable from the CLI
    long_df = make_long()
    kw = dict(top_n=2, adv_floor=1e7, min_history=5)
    for w in (3, 5, 19):                       # all below the default 20
        got = liquidity_universe(long_df, adv_window=w, **kw)
        # clamped to the window, so identical to asking for it explicitly
        want = liquidity_universe(long_df, adv_window=w, min_periods=w, **kw)
        pd.testing.assert_frame_equal(got, want)
        assert got["LIQA"].any()                                 # not all-False
    # a window at or above min_periods is left alone by the clamp
    wide = liquidity_universe(long_df, adv_window=25, min_periods=20, **kw)
    pd.testing.assert_frame_equal(
        wide, liquidity_universe(long_df, adv_window=25, **kw))


def test_summary_columns():
    long_df = make_long()
    uni = liquidity_universe(long_df, **KW)
    s = universe_summary(uni, long_df)
    assert list(s.columns) == ["year", "n_universe", "n_traded"]
    assert (s["n_universe"] <= 2).all()
