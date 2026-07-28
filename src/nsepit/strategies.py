"""Toy strategies for the bias harness. Toys on purpose.

These exist so :func:`nsepit.bias.measure_bias` has something to run out of
the box and so the strategy-factory contract has working examples. They are
textbook constructions, not recommendations, and certainly not anything
anyone trades.

The contract: a strategy factory is ``factory(prices, elig) -> select``
where ``select(decision_date) -> list[str]``. The harness calls the factory
twice, once per eligibility mask (point-in-time and retroactive), which is
the entire trick: same strategy, same prices, same engine, only the
universe differs.
"""
from __future__ import annotations

import numpy as np

from .engine import all_eligible_selector, topk_selector


def equal_weight():
    """Hold every eligible name, equal-weighted, rebalanced monthly."""
    def build(prices, elig):
        return all_eligible_selector(elig)
    return build


def momentum_topk(k=10, skip=21, lookback=252):
    """Classic 12-1 momentum: trailing return skipping the last month,
    top ``k`` names. The single most common retail backtest, which is
    exactly why it belongs in a bias demo."""
    def build(prices, elig):
        px = prices.ffill()
        score = px.shift(skip) / px.shift(lookback) - 1
        return topk_selector(score, elig, k)
    return build


def random_topk(k=10, seed=0):
    """Uniform random ``k`` names from the eligible pool each month.

    The generator is re-seeded from (seed, decision date), so a given date's
    draw depends only on the seed and the date, never on how many earlier
    decisions ran or how big their pools were. That keeps the pit and retro
    runs comparable and the whole thing reproducible. A fleet of these
    (vary the seed) gives the no-skill baseline distribution."""
    def build(prices, elig):
        def select(d):
            pool = list(elig.loc[d][elig.loc[d]].index)
            if len(pool) <= k:
                return pool
            rng = np.random.default_rng((seed, d.toordinal()))
            return list(rng.choice(pool, size=k, replace=False))
        return select
    return build
