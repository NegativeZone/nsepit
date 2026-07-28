import numpy as np
import pandas as pd
import pytest

from nsepit import integrity as it


def ohlcv(close, open_=None):
    close = pd.Series(close) if not isinstance(close, pd.Series) else close
    o = close if open_ is None else open_
    return pd.DataFrame({"Open": o, "High": np.maximum(o, close) * 1.001,
                         "Low": np.minimum(o, close) * 0.999,
                         "Close": close, "Volume": 1000.0}, index=close.index)


def smooth(n=300, start=100.0, g=0.001):
    cal = pd.bdate_range("2020-01-01", periods=n)
    t = np.arange(n, dtype=float)
    rate = g + 0.0005 * np.sin(t / 5)
    return pd.Series(start * np.cumprod(1 + rate), index=cal)


# ---------------------------------------------------------------- check_frame

def test_check_frame_clean():
    rec = it.check_frame(ohlcv(smooth()))
    assert rec["clean"] and rec["dup_dates"] == 0 and rec["n_extreme"] == 0


def test_check_frame_planted_defects():
    s = smooth()
    dup = pd.concat([s, s.iloc[[50]]]).sort_index()
    assert not it.check_frame(ohlcv(dup))["clean"]

    rec = it.check_frame(ohlcv(s.iloc[::-1]))
    assert not rec["monotonic"] and not rec["clean"]

    s2 = s.copy()
    s2.iloc[10] = np.nan
    assert it.check_frame(ohlcv(s2))["nan_close"] == 1

    df = ohlcv(s)
    df.iloc[20, df.columns.get_loc("High")] = df.iloc[20]["Low"] - 1
    rec = it.check_frame(df)
    assert rec["ohlc_viol"] >= 1 and not rec["clean"]

    s3 = s.copy()
    s3.iloc[100:] *= 0.7                     # -30% single day
    rec = it.check_frame(ohlcv(s3))
    assert rec["n_extreme"] == 1 and rec["clean"]   # extreme = review, not fail
    assert rec["biggest_move"]["move"] == pytest.approx(-0.3, abs=0.02)


# ---------------------------------------------------------------- snap_series

def test_snapper_recovers_clean_split():
    s = smooth()
    raw = s.copy()
    raw.iloc[150:] /= 2                      # 1:1 bonus / 2-for-1 split
    adj, events = it.snap_series(raw, open_=raw)
    assert len(events) == 1
    d, obs, g = events[0]
    assert g == 2.0 and obs == pytest.approx(2.0, rel=0.02)
    assert adj.pct_change().abs().max() < 0.05


def test_snapper_refuses_crash_with_normal_open():
    cal = pd.bdate_range("2020-01-01", periods=120)
    close = pd.Series(100.0, index=cal)
    close.iloc[60:] = 63.0                   # -37%: crash-sized, grid-adjacent
    open_ = close.copy()
    open_.iloc[60] = 95.0                    # traded down during the day
    adj, events = it.snap_series(close, open_=open_)
    assert events == []
    assert adj.pct_change().abs().max() > 0.3   # the crash stays a real move


def test_snapper_refuses_clean_ratio_after_trading_gap():
    # a relisting after a suspension can land exactly on a clean ratio;
    # that is a repricing, not a corporate action, and must not snap
    cal = list(pd.bdate_range("2020-01-01", periods=15)) + \
          list(pd.bdate_range("2020-08-03", periods=15))
    close = pd.Series([200.0] * 15 + [100.0] * 15, index=pd.DatetimeIndex(cal))
    adj, events = it.snap_series(close, open_=close)
    assert events == []
    assert adj.iloc[0] == 200.0                      # history not rewritten
    # same ratio with no gap does snap
    tight = pd.Series([200.0] * 15 + [100.0] * 15,
                      index=pd.bdate_range("2020-01-01", periods=30))
    _, events = it.snap_series(tight, open_=tight)
    assert len(events) == 1


def test_snapper_small_factor_needs_calm_tape():
    cal = pd.bdate_range("2020-01-01", periods=120)
    idx_ret = pd.Series(0.0, index=cal)

    calm = pd.Series(100.0, index=cal)
    calm.iloc[60:] = 75.0                    # exact 4:3 bonus, both legs
    adj, events = it.snap_series(calm, open_=calm, index_returns=idx_ret)
    assert len(events) == 1 and events[0][2] == pytest.approx(4 / 3, rel=1e-3)

    stressed = calm.copy()
    for i in range(50, 60):                  # violent tape just before
        stressed.iloc[i] = 100.0 * (1.03 if i % 2 else 0.97)
    adj, events = it.snap_series(stressed, open_=stressed, index_returns=idx_ret)
    assert all(e[2] != pytest.approx(4 / 3, rel=1e-3) for e in events)


# ------------------------------------------------------- trimmed_correlation

def test_trimmed_correlation_classifies_vendor_adjustment():
    vendor = smooth()                        # adjusted, continuous
    raw = vendor.copy()
    raw.iloc[:150] *= 2                      # exchange as-traded, pre-split
    tc = it.trimmed_correlation(vendor, raw)
    assert tc.corr > 0.999
    assert tc.n_divergent == 1 and tc.n_ca_like == 1     # benign divergence


def test_trimmed_correlation_flags_fabricated_gap():
    vendor = smooth()
    fabricated = vendor.copy()
    fabricated.iloc[200:] *= 1.45            # gap the exchange never saw
    tc = it.trimmed_correlation(fabricated, vendor)
    assert tc.n_divergent - tc.n_ca_like >= 1


# ---------------------------------------------------- scan_calm_index_moves

def test_scan_separates_ca_candidate_from_market_crash():
    cal = pd.bdate_range("2020-01-01", periods=300)
    crasher = pd.Series(100.0, index=cal)
    crasher.iloc[250:] = 70.0                # -30% while the index was calm
    mktdrop = pd.Series(100.0, index=cal)
    mktdrop.iloc[260:] = 70.0                # -30% on a -6% index day
    idx = pd.Series(100.0, index=cal)
    idx.iloc[260:] = 94.0
    closes = pd.DataFrame({"CRASHER": crasher, "MKTDROP": mktdrop})
    flags = it.scan_calm_index_moves(closes, idx)
    assert [f["symbol"] for f in flags] == ["CRASHER"]
    # without the index every large move flags: still a useful review list
    assert len(it.scan_calm_index_moves(closes)) == 2


# ---------------------------------------------------------- ground truth

def test_ground_truth_pass_and_fail():
    trusted_good = smooth()
    raw_good = trusted_good.copy()
    raw_good.iloc[:150] *= 2                 # snapper must recover this split

    raw_bad = smooth(g=0.0012)               # no CA at all...
    trusted_bad = smooth(g=-0.0012)          # ...and a trusted series it can't match

    raw = pd.DataFrame({"GOOD": raw_good, "BAD": raw_bad})
    trusted = pd.DataFrame({"GOOD": trusted_good, "BAD": trusted_bad})

    rep = it.ground_truth_test(raw[["GOOD"]], trusted[["GOOD"]])
    assert rep["rate"] == 1.0 and rep["n_events"] == 1

    rep = it.ground_truth_test(raw, trusted, raise_on_fail=False)
    assert rep["n_tested"] == 2 and rep["n_passed"] == 1
    assert rep["failures"][0][0] == "BAD"
    with pytest.raises(it.IntegrityError):
        it.ground_truth_test(raw, trusted)


def test_ground_truth_thin_overlap_counts_against_rate():
    trusted_good = smooth()
    raw_good = trusted_good.copy()
    raw_good.iloc[:150] *= 2
    thin = smooth(n=50)                      # below min_overlap
    raw = pd.DataFrame({"GOOD": raw_good, "THIN": thin})
    trusted = pd.DataFrame({"GOOD": trusted_good, "THIN": thin})
    rep = it.ground_truth_test(raw, trusted, raise_on_fail=False)
    # the thin name is not scored, but it cannot shrink the denominator
    assert rep["n_skipped"] == 1 and rep["n_tested"] == 1
    assert rep["rate"] == 0.5
    with pytest.raises(it.IntegrityError):
        it.ground_truth_test(raw, trusted)


def test_apply_repairs():
    df = ohlcv(pd.Series(100.0, index=pd.bdate_range("2020-01-01", periods=10)))
    cutoff = df.index[5]
    it.apply_repairs(df, [(cutoff, 0.5)])
    assert (df["Close"].iloc[:5] == 50.0).all()
    assert (df["Close"].iloc[5:] == 100.0).all()
