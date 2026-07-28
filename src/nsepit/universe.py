"""Liquidity-ranked point-in-time universe from the bhavcopy long table.

No index committee involved: "traded, and liquid enough, on date d" IS the
membership rule, ranked by trailing median traded value. Because the
bhavcopy lists every name that traded that day, including ones later
delisted, the resulting universe is survivorship-free by construction.

Liquidity ranking uses RAW traded value, which is fine: traded value is
corporate-action-neutral in aggregate. This module deliberately does not
corporate-action-adjust close prices; see :mod:`nsepit.integrity` for the
tools that handle that question.
"""
from __future__ import annotations

import pandas as pd


def _drop_non_equity(long_df):
    """Drop symbols whose latest ISIN is not an INE (equity) code; symbols
    with no ISIN at all pass through."""
    isin_last = (long_df.dropna(subset=["isin"])
                 .groupby("sym", observed=True)["isin"].last())
    non_eq = set(isin_last[~isin_last.astype(str).str.startswith("INE")].index)
    return long_df[~long_df["sym"].isin(non_eq)]


def liquidity_universe(long_df, *, top_n=250, adv_window=63, adv_floor=5e7,
                       min_history=252, min_periods=20, equities_only=True):
    """Boolean date x symbol membership mask by trailing liquidity rank.

    A symbol is in the universe on date ``d`` when all of:

    * its trailing ``adv_window``-day median traded value ranks in the top
      ``top_n`` across all symbols that day;
    * that trailing median is at least ``adv_floor`` (rupees per day);
    * it has at least ``min_history`` observed trading days by ``d``.

    The defaults (top 250 names, 63-day window, Rs 5 crore/day floor, one
    year of history) define a "mid-cap and over" universe. They are universe
    definition choices, not tuned parameters; change them to taste.

    ``min_periods`` is the warm-up guard on the trailing median: how many
    observations the window needs before it reports anything. It is clamped
    to ``adv_window``, so shortening the window below it means "need the
    whole window" rather than an error. Clamping only ever tightens the
    guard relative to the window, never loosens it.

    ``equities_only`` drops symbols whose latest ISIN does not start with
    "INE" (equity shares). Commodity ETFs trade in the EQ series under
    stock-like tickers, so ticker patterns alone cannot exclude them; the
    ISIN can. Symbols with no ISIN at all (oldest files) pass through as
    equities.
    """
    big = _drop_non_equity(long_df) if equities_only else long_df

    val = big.pivot_table(index="date", columns="sym", values="val",
                          aggfunc="last", observed=True).sort_index()
    close = big.pivot_table(index="date", columns="sym", values="close",
                            aggfunc="last", observed=True).sort_index()

    adv = val.rolling(adv_window,
                      min_periods=min(min_periods, adv_window)).median()
    rank = adv.rank(axis=1, ascending=False)          # 1 = most liquid
    has_hist = close.notna().cumsum() >= min_history
    universe = (rank <= top_n) & (adv >= adv_floor) & has_hist
    return universe.fillna(False)


def universe_summary(mask, long_df):
    """Per-year sizing: universe count vs equity names traded, at each
    year's end. The traded count applies the same ISIN equity filter as the
    default mask, so ETFs don't inflate it."""
    val = _drop_non_equity(long_df).pivot_table(
        index="date", columns="sym", values="val",
        aggfunc="last", observed=True).sort_index()
    cal = mask.index
    rows = []
    for y in sorted(set(cal.year)):
        days = cal[cal.year == y]
        if len(days) == 0:
            continue
        d = days[-1]
        members = mask.columns[mask.loc[d]]
        rows.append({"year": y,
                     "n_universe": int(len(members)),
                     "n_traded": int((val.loc[d] > 0).sum()) if d in val.index else None})
    return pd.DataFrame(rows)
