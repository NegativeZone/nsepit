import numpy as np
import pandas as pd

from nsepit.prices import closes_from_long, volumes_from_long


def make_long():
    """20 trading days, two fabricated symbols. SPLITCO has a clean 1:1
    bonus on day 10 (close and open both halve); PLAINCO has no events."""
    cal = pd.bdate_range("2021-01-01", periods=20)
    rows = []
    for i, d in enumerate(cal):
        plain = 100.0 + i * 0.1
        split = 200.0 + i * 0.1 if i < 10 else (200.0 + i * 0.1) / 2
        for sym, px in (("PLAINCO", plain), ("SPLITCO", split)):
            rows.append({"date": d, "sym": sym, "open": px, "high": px * 1.01,
                         "low": px * 0.99, "close": px, "prevclose": px,
                         "vol": 1000.0 + i, "val": px * 1000,
                         "isin": "INE0TEST0001"})
    return pd.DataFrame(rows)


def test_raw_closes_keep_the_gap():
    closes, events = closes_from_long(make_long(), adjust=False,
                                      log=lambda *a: None)
    assert events.empty
    assert closes["SPLITCO"].pct_change().abs().max() > 0.4


def test_adjusted_closes_snap_the_split_and_log_it():
    closes, events = closes_from_long(make_long(), log=lambda *a: None)
    assert closes["SPLITCO"].pct_change().abs().max() < 0.05
    assert closes["PLAINCO"].pct_change().abs().max() < 0.05
    assert len(events) == 1
    ev = events.iloc[0]
    assert ev["symbol"] == "SPLITCO" and ev["snapped"] == 2.0
    # untouched symbol comes through bit-identical
    raw, _ = closes_from_long(make_long(), adjust=False, log=lambda *a: None)
    pd.testing.assert_series_equal(closes["PLAINCO"], raw["PLAINCO"])


def test_all_nan_opens_do_not_crash():
    long_df = make_long()
    long_df.loc[long_df["sym"] == "SPLITCO", "open"] = np.nan
    closes, events = closes_from_long(long_df, log=lambda *a: None)
    # snapper falls back to the close leg; the split still snaps
    assert "SPLITCO" in closes.columns
    assert len(events) == 1 and events.iloc[0]["snapped"] == 2.0


def test_rename_splices_old_ticker_onto_new_symbol():
    long_df = make_long()
    # relabel PLAINCO's first 10 days as its pre-rename ticker OLDCO
    cal = sorted(long_df["date"].unique())
    early = long_df["date"].isin(cal[:10]) & (long_df["sym"] == "PLAINCO")
    long_df.loc[early, "sym"] = "OLDCO"
    closes, _ = closes_from_long(long_df, adjust=False,
                                 renames={"OLDCO": "PLAINCO"},
                                 log=lambda *a: None)
    assert "OLDCO" not in closes.columns
    assert closes["PLAINCO"].notna().sum() == 20      # full spliced history


def test_rename_refuses_overlapping_series():
    import pytest

    long_df = make_long()                             # both trade all 20 days
    with pytest.raises(ValueError, match="overlap"):
        closes_from_long(long_df, adjust=False,
                         renames={"SPLITCO": "PLAINCO"}, log=lambda *a: None)


def test_volumes_from_long():
    vols = volumes_from_long(make_long())
    assert vols.shape == (20, 2)
    assert vols.iloc[0]["PLAINCO"] == 1000.0
