"""End-to-end survivorship-bias measurement on synthetic data.

Builds a small fake market with one planted delisting, then runs the same
toy strategies twice: once on point-in-time membership, once on current
membership applied retroactively (the naive-backtest universe). The
per-strategy difference is the survivorship bias.

Everything here is fabricated: symbols, prices, the index. No network, no
market data, runs in seconds:

    python examples/survivorship_bias_demo.py
"""
import numpy as np
import pandas as pd

from nsepit import equal_weight, format_report, measure_bias, momentum_topk, random_topk
from nsepit.bias import random_baseline


def make_market():
    """Six fabricated names, 2018-2023. LOSER collapses through 2020-21 and
    delists; NEWCO lists in 2019 and takes its index slot. DUD survives but
    never makes the index. The index holds four names at a time."""
    cal = pd.bdate_range("2018-01-01", "2023-12-29")
    n = len(cal)
    t = np.arange(n, dtype=float)
    wig = 1 + 0.01 * np.sin(t / 7)

    prices = pd.DataFrame(index=cal)
    prices["WINNER"] = 100 * 1.0009 ** t * wig
    prices["STEADY"] = 100 * 1.0003 ** t * wig
    prices["MEH"] = 100 * 1.0001 ** t * wig
    prices["DUD"] = 100 * 0.9998 ** t * wig

    i_collapse = cal.searchsorted(pd.Timestamp("2020-01-01"))
    i_death = cal.searchsorted(pd.Timestamp("2021-07-01"))
    loser = np.full(n, np.nan)
    loser[:i_collapse] = 100 * 1.0004 ** t[:i_collapse]
    k = np.arange(i_death - i_collapse, dtype=float)
    loser[i_collapse:i_death] = loser[i_collapse - 1] * 0.997 ** (k + 1)
    prices["LOSER"] = loser * wig

    i_list = cal.searchsorted(pd.Timestamp("2019-01-02"))
    newco = np.full(n, np.nan)
    newco[i_list:] = 50 * 1.0006 ** np.arange(n - i_list, dtype=float)
    prices["NEWCO"] = newco * wig

    volumes = prices.notna().astype(float) * 1000.0

    mes = pd.date_range("2018-01-31", "2023-12-31", freq="ME")
    switch = pd.Timestamp("2021-06-30")
    old = ["WINNER", "STEADY", "MEH", "LOSER"]
    new = ["WINNER", "STEADY", "MEH", "NEWCO"]
    cols = ["WINNER", "STEADY", "MEH", "LOSER", "NEWCO"]
    mask = pd.DataFrame(
        {s: [s in (old if d < switch else new) for d in mes] for s in cols},
        index=mes)
    return prices, volumes, mask


def main():
    prices, volumes, membership = make_market()
    strategies = {
        "Equal weight": equal_weight(),
        "Momentum 12-1 top2": momentum_topk(k=2),
        "Random top2": random_topk(k=2, seed=7),
    }
    report = measure_bias(prices, membership, strategies,
                          eval_start="2019-07-31", volumes=volumes)

    print("Survivorship bias, measured (pit minus retro, same prices, same engine):\n")
    print(format_report(report))
    print("\nA negative bias means the naive current-members universe was")
    print("flattering the strategy: it never held the name that died.")

    base = random_baseline(prices, membership, eval_start="2019-07-31",
                           k=2, n_seeds=20)
    print(f"\nRandom top-2 baseline on the pit universe, 20 seeds: "
          f"CAGR median {base['CAGR'].median():.1%} "
          f"[{base['CAGR'].quantile(0.05):.1%} .. {base['CAGR'].quantile(0.95):.1%}]")
    print("A selection rule only counts as skill if it beats this distribution,")
    print("not just the index.")


if __name__ == "__main__":
    main()
