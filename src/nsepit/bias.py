"""Measure survivorship bias per strategy, instead of asserting it exists.

Most retail backtests run on today's index members, so every historical
portfolio in them quietly excludes the companies that died. Everyone knows
this is bad; this module checks how bad, for YOUR strategy, because the bias
is not a constant you can subtract. It varies several-fold across strategy
families and is worst for the ones that concentrate in names heading for
trouble.

The measurement: run the same strategy, same prices, same engine, twice.

* **pit**: selection restricted to index members as of each decision date
  (the reconstructed point-in-time membership).
* **retro**: the CURRENT members applied retroactively across all history
  (the standard naive-backtest universe).

The per-strategy pit-minus-retro delta is the survivorship bias, measured.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from .engine import run_portfolio
from .strategies import random_topk


def daily_eligibility(prices, membership_monthend, *, volumes=None,
                      min_obs=252, traded_window=5):
    """Build the two eligibility masks the comparison runs on.

    Common gates for both: at least ``min_obs`` observed prices (late
    listings join the pool when ready, as a live tool would see them) and a
    print within the last ``traded_window`` sessions (with ``volumes``
    given, nonzero volume too). On top of those:

    * pit: month-end membership forward-filled to daily;
    * retro: the last row's members, broadcast across all of history.

    Returns ``(elig_pit, elig_retro)`` as boolean date x symbol frames.
    """
    cal = prices.index
    mask_me = membership_monthend
    missing = [s for s in mask_me.columns if s not in prices.columns]
    if missing:
        warnings.warn(f"membership symbols missing from prices: {missing}",
                      stacklevel=2)
        mask_me = mask_me[[s for s in mask_me.columns if s in prices.columns]]

    member_daily = (mask_me.reindex(cal, method="ffill").fillna(False).astype(bool)
                    .reindex(columns=prices.columns, fill_value=False))

    enough_history = prices.notna().cumsum() >= min_obs
    traded = prices.notna().rolling(traded_window, min_periods=1).max().astype(bool)
    if volumes is not None:
        # align to the price panel first: pandas logical ops would otherwise
        # silently fill missing labels as untraded
        missing_cols = [c for c in prices.columns if c not in volumes.columns]
        missing_days = len(cal.difference(volumes.index))
        if missing_cols or missing_days:
            warnings.warn(
                f"volumes not aligned with prices ({len(missing_cols)} missing "
                f"symbols, {missing_days} missing dates); missing entries "
                f"count as untraded", stacklevel=2)
        volumes = volumes.reindex(index=cal, columns=prices.columns)
        traded &= ((volumes.fillna(0) > 0)
                   .rolling(traded_window, min_periods=1).max().astype(bool))

    elig_pit = member_daily & enough_history & traded

    last = mask_me.iloc[-1]
    current_set = set(last[last.astype(bool)].index)
    retro_cols = np.array([s in current_set for s in prices.columns])
    elig_retro = (enough_history & traded) & np.broadcast_to(
        retro_cols, (len(cal), len(prices.columns)))
    return elig_pit, elig_retro


def measure_bias(prices, membership_monthend, strategies, *, eval_start,
                 volumes=None, min_obs=252, traded_window=5,
                 cost_bps=15.0, rf_annual=0.065, initial=100000.0,
                 return_curves=False):
    """Run each strategy on both universes and report the difference.

    ``strategies`` is ``{name: factory}`` where
    ``factory(prices, elig) -> select`` and
    ``select(decision_date) -> list[str]`` (see :mod:`nsepit.strategies`
    for working examples). Everything else is held identical between the
    two runs: prices, engine, costs, calendar, evaluation window.

    Returns a DataFrame indexed by strategy name with ``*_pit``,
    ``*_retro`` and ``*_bias`` columns (bias = pit minus retro; a negative
    CAGR_bias means the naive universe was flattering the strategy).
    With ``return_curves=True`` also returns ``{(name, universe): equity}``.
    """
    elig_pit, elig_retro = daily_eligibility(
        prices, membership_monthend, volumes=volumes,
        min_obs=min_obs, traded_window=traded_window)

    rows = {}
    curves = {}
    for name, factory in strategies.items():
        rec = {}
        for label, elig in (("pit", elig_pit), ("retro", elig_retro)):
            select = factory(prices, elig)
            m = run_portfolio(prices, select, eval_start=eval_start,
                              cost_bps=cost_bps, rf_annual=rf_annual,
                              initial=initial)
            curves[(name, label)] = m.pop("equity_curve")
            m.pop("final_holdings")
            for k in ("CAGR", "Vol", "Sharpe", "MaxDD", "TurnoverPY",
                      "AvgNames", "FinalValue"):
                rec[f"{k}_{label}"] = m[k]
        for k in ("CAGR", "Sharpe", "MaxDD"):
            rec[f"{k}_bias"] = rec[f"{k}_pit"] - rec[f"{k}_retro"]
        rows[name] = rec

    report = pd.DataFrame(rows).T
    return (report, curves) if return_curves else report


def random_baseline(prices, membership_monthend, *, eval_start, k=10,
                    n_seeds=100, volumes=None, min_obs=252, traded_window=5,
                    **engine_kwargs):
    """No-skill baseline: random top-k selections on the pit universe.

    A selection rule only counts as skill if it sits in the tail of this
    distribution; it shares the same universe, calendar, and cost model as
    the strategies under test. Returns one row per seed (CAGR, Sharpe,
    MaxDD).
    """
    elig_pit, _ = daily_eligibility(prices, membership_monthend,
                                    volumes=volumes, min_obs=min_obs,
                                    traded_window=traded_window)
    stats = []
    for seed in range(n_seeds):
        select = random_topk(k=k, seed=seed)(prices, elig_pit)
        m = run_portfolio(prices, select, eval_start=eval_start, **engine_kwargs)
        stats.append({"seed": seed, "CAGR": m["CAGR"], "Sharpe": m["Sharpe"],
                      "MaxDD": m["MaxDD"]})
    return pd.DataFrame(stats)


def format_report(report):
    """One line per strategy, human-readable."""
    lines = []
    for name, r in report.iterrows():
        lines.append(
            f"{name:<24} CAGR {r['CAGR_pit']:>7.1%} (pit) vs {r['CAGR_retro']:>7.1%} "
            f"(retro)  bias {r['CAGR_bias']:>+7.1%}/yr   "
            f"Sharpe {r['Sharpe_pit']:.2f} vs {r['Sharpe_retro']:.2f}")
    return "\n".join(lines)
