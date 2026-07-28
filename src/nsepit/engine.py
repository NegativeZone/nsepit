"""Monthly portfolio rotation simulator.

Decisions at month-end close, executed at the NEXT trading day's close (no
lookahead). Holdings are equal-weighted across the selected stocks and drift
between rebalances. Costs are charged on traded notional; idle cash earns
the risk-free rate. A selector returning ``[]`` means go fully to cash.

This engine exists so the bias harness can run a strategy callable twice on
identical mechanics. It is deliberately small: monthly cadence, equal
weights, long-only. If you need more, you probably want your own engine,
and the harness only needs ``select(date) -> list[str]`` to work.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def month_ends(index):
    """Last trading day of each month in a DatetimeIndex."""
    return list(index.to_series().groupby(index.to_period("M")).last())


def eligibility(prices, min_obs=252):
    """Tradeable today and enough observed history to compute signals on."""
    return prices.notna() & (prices.notna().cumsum() >= min_obs)


def topk_selector(score_df, elig, k, largest=True):
    """Selector picking the top (or bottom) k eligible names by score."""
    def select(d):
        s = score_df.loc[d].where(elig.loc[d]).dropna()
        if s.empty:
            return []
        picks = s.nlargest(k) if largest else s.nsmallest(k)
        return list(picks.index)
    return select


def all_eligible_selector(elig):
    """Selector holding every eligible name, equal-weighted."""
    return lambda d: list(elig.loc[d][elig.loc[d]].index)


def run_portfolio(prices, select, *, eval_start, cost_bps=15.0, rf_annual=0.065,
                  initial=100000.0, rebalance_once=False, rebal_dates=None):
    """Simulate monthly rotation of ``select`` over a close-price frame.

    ``select(decision_date) -> list[str]`` is called at each month-end from
    ``eval_start`` on; the resulting target list is bought at the next
    trading day's close. ``rebalance_once=True`` executes only the decision
    standing at ``eval_start`` and then holds (buy-and-hold of the initial
    selection). ``rebal_dates`` overrides the month-end schedule.

    Returns a metrics dict (CAGR, Vol, Sharpe, MaxDD, TurnoverPY, AvgNames,
    FinalValue) plus ``equity_curve`` and ``final_holdings``. Defaults
    (15 bps per side, 6.5% risk-free) are conventions, not recommendations;
    set your own.
    """
    px = prices.ffill()
    cal = px.index
    rf_d = (1.0 + rf_annual) ** (1.0 / TRADING_DAYS) - 1.0
    cost = cost_bps / 1e4
    eval_start = pd.Timestamp(eval_start)

    mes = month_ends(cal) if rebal_dates is None else sorted(rebal_dates)
    prior = [d for d in mes if d < eval_start]
    decision_set = set() if rebalance_once else {d for d in mes if d >= eval_start}
    pending = select(prior[-1]) if prior else None

    sim_idx = cal[cal.searchsorted(eval_start):]
    if len(sim_idx) == 0:
        raise ValueError(f"eval_start {eval_start.date()} is beyond the price index")

    shares = {}
    cash = initial
    values = np.empty(len(sim_idx))
    traded_total = 0.0
    names_held = []
    last_targets = []

    for i, d in enumerate(sim_idx):
        cash *= 1.0 + rf_d
        row = px.loc[d]
        value = cash + sum(sh * row[t] for t, sh in shares.items())

        if pending is not None:
            targets = [t for t in pending if pd.notna(row.get(t, np.nan))]
            n = len(targets)
            tgt_each = value / n if n else 0.0
            traded = 0.0
            for t in set(shares) | set(targets):
                cur = shares.get(t, 0.0) * row[t] if t in shares else 0.0
                traded += abs((tgt_each if t in targets else 0.0) - cur)
            fee = traded * cost
            invest = value - fee
            tgt_each = invest / n if n else 0.0
            shares = {t: tgt_each / row[t] for t in targets}
            cash = invest - tgt_each * n
            traded_total += traded
            last_targets = targets
            value = cash + tgt_each * n
            pending = None

        if d in decision_set:
            pending = select(d)
        names_held.append(len(shares))
        values[i] = value

    eq = pd.Series(values, index=sim_idx, name="equity")
    ret = eq.pct_change().fillna(0.0)
    years = len(eq) / TRADING_DAYS
    excess = ret - rf_d
    sd = excess.std()
    return {
        "CAGR": (eq.iloc[-1] / initial) ** (1.0 / years) - 1.0,
        "Vol": float(ret.std() * np.sqrt(TRADING_DAYS)),
        "Sharpe": float(np.sqrt(TRADING_DAYS) * excess.mean() / sd) if sd > 0 else np.nan,
        "MaxDD": float((eq / eq.cummax() - 1.0).min()),
        "TurnoverPY": traded_total / 2.0 / eq.mean() / years,
        "AvgNames": float(np.mean(names_held)),
        "FinalValue": float(eq.iloc[-1]),
        "equity_curve": eq,
        "final_holdings": last_targets,
    }
