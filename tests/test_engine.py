import numpy as np
import pandas as pd
import pytest

from nsepit.engine import month_ends, run_portfolio, topk_selector

CAL = pd.bdate_range("2021-01-01", "2022-12-30")


def flat_prices(**series):
    return pd.DataFrame(series, index=CAL)


def test_flat_price_no_cost_is_flat():
    prices = flat_prices(AAA=100.0)
    m = run_portfolio(prices, lambda d: ["AAA"], eval_start="2021-02-01",
                      cost_bps=0, rf_annual=0.0)
    assert m["FinalValue"] == pytest.approx(100000.0)
    assert m["CAGR"] == pytest.approx(0.0, abs=1e-9)


def test_cost_charged_once_on_stable_holdings():
    prices = flat_prices(AAA=100.0)
    m = run_portfolio(prices, lambda d: ["AAA"], eval_start="2021-02-01",
                      cost_bps=100, rf_annual=0.0)
    # first execution trades the full notional (1% fee); every later
    # rebalance targets what is already held, so no further fees
    assert m["FinalValue"] == pytest.approx(99000.0)


def test_no_lookahead_on_decision_day_jump():
    jump = pd.Series(100.0, index=CAL)
    jump[CAL > "2021-06-30"] = 200.0         # doubles AFTER the June decision
    prices = flat_prices(JUMPY=jump.values)
    picked = lambda d: ["JUMPY"] if d >= pd.Timestamp("2021-06-30") else []
    m = run_portfolio(prices, picked, eval_start="2021-02-01",
                      cost_bps=0, rf_annual=0.0)
    # the June month-end decision executes at the NEXT day's close (200),
    # so none of the jump is captured; a lookahead engine would show ~2x
    assert m["FinalValue"] == pytest.approx(100000.0)
    # and the trade really did execute (an engine that dropped the pending
    # order would also land on 100000)
    assert m["final_holdings"] == ["JUMPY"]
    assert m["AvgNames"] > 0


def test_empty_selection_earns_risk_free():
    prices = flat_prices(AAA=100.0)
    m = run_portfolio(prices, lambda d: [], eval_start="2021-01-04",
                      cost_bps=0, rf_annual=0.065)
    assert m["AvgNames"] == 0.0
    assert m["CAGR"] == pytest.approx(0.065, abs=0.005)


def test_rebalance_once_decides_only_once():
    prices = flat_prices(AAA=100.0, BBB=100.0)
    calls = []

    def select(d):
        calls.append(d)
        return ["AAA"]

    m = run_portfolio(prices, select, eval_start="2021-03-01",
                      cost_bps=0, rf_annual=0.0, rebalance_once=True)
    assert len(calls) == 1                   # the standing decision only
    assert m["final_holdings"] == ["AAA"]


def test_topk_selector_respects_eligibility():
    prices = flat_prices(AAA=100.0, BBB=100.0, CCC=100.0)
    score = pd.DataFrame(
        {"AAA": 3.0, "BBB": 2.0, "CCC": 1.0}, index=CAL)
    elig = pd.DataFrame(True, index=CAL, columns=["AAA", "BBB", "CCC"])
    elig["AAA"] = False                      # best score, not eligible
    sel = topk_selector(score, elig, 2)
    assert sel(CAL[10]) == ["BBB", "CCC"]


def test_month_ends():
    mes = month_ends(CAL)
    assert mes[0] == pd.Timestamp("2021-01-29")
    assert all(d in CAL for d in mes)
    assert len(mes) == 24
