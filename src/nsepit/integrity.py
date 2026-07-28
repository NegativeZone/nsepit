"""Price and universe integrity checks: the build-refusing kind.

Every check here treats price data as hostile until proven otherwise. The
tools split into three groups:

* **Frame audits** (:func:`check_frame`, :func:`check_directory`): schema
  and sanity on one OHLCV series. Duplicate dates, non-monotonic index, NaN
  or non-positive closes, OHLC violations, extreme single-day moves.

* **Cross-source checks** (:func:`trimmed_correlation`): compare two series
  for the same instrument on mutually quiet days, and classify the divergent
  days. A divergence where the raw series shows a clean corporate-action
  ratio means the other source correctly adjusted a split: benign. A
  divergence with no such ratio is a fabricated gap: hard failure territory.

* **Corporate-action heuristics** (:func:`snap_series`,
  :func:`scan_calm_index_moves`, :func:`ground_truth_test`): detect and undo
  splits/bonuses in raw exchange prices, but only when the evidence is
  overwhelming. A large single-day move is also what a genuine crash looks
  like, so the snapper demands both the close-implied and open-implied
  factors agree with the same standard ratio, and small factors additionally
  require a calm trailing tape and a calm index. Anything ambiguous stays a
  real move. :func:`scan_calm_index_moves` exists for the blind spot
  correlation cannot see (both sources agreeing on a real as-traded gap) and
  is review-only by design: it reports, it never auto-excludes, because a
  heuristic that cannot tell a split from a disaster does not get to act
  alone.
"""
from __future__ import annotations

import glob
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd


class IntegrityError(RuntimeError):
    """A hard integrity gate failed; the build should stop."""


# ---------------------------------------------------------------- frame audit

def check_frame(df, *, extreme=0.22, severe=0.40):
    """Audit one OHLCV frame (datetime index). Returns a dict of findings.

    ``clean`` is True only when there are no duplicate dates, the index is
    monotonic, and there are no NaN closes, non-positive closes, or OHLC
    violations. Extreme moves do not fail ``clean`` on their own: they are
    corporate-action / data-error candidates that need eyes, listed under
    ``extremes``.
    """
    c = df["Close"] if "Close" in df else pd.Series(dtype=float)
    o, h, low = (df.get(x) for x in ["Open", "High", "Low"])
    ret = c.pct_change()
    dates = df.index
    ohlc_viol = 0
    if all(x is not None for x in (o, h, low)) and len(df):
        ok = (o > 0) & (h > 0) & (low > 0) & (c > 0)
        viol = ok & ((h < low) | (h < o - 1e-6) | (h < c - 1e-6) |
                     (low > o + 1e-6) | (low > c + 1e-6))
        ohlc_viol = int(viol.sum())
    biggest = None
    if ret.notna().any():
        d = ret.abs().idxmax()
        biggest = {"date": str(d.date()), "move": round(float(ret.loc[d]), 4)}
    rec = {
        "rows": int(len(df)),
        "date_min": str(dates.min().date()) if len(df) else None,
        "date_max": str(dates.max().date()) if len(df) else None,
        "dup_dates": int(dates.duplicated().sum()),
        "monotonic": bool(dates.is_monotonic_increasing),
        "nan_close": int(c.isna().sum()),
        "nonpos_close": int((c <= 0).sum()),
        "zero_vol_bars": int((df["Volume"] == 0).sum()) if "Volume" in df else 0,
        "ohlc_viol": ohlc_viol,
        "n_extreme": int((ret.abs() > extreme).sum()),
        "n_severe": int((ret.abs() > severe).sum()),
        "biggest_move": biggest,
        "extremes": [{"date": str(d.date()), "move": round(float(r), 4)}
                     for d, r in ret[ret.abs() > extreme].items()],
    }
    rec["clean"] = (rec["dup_dates"] == 0 and rec["monotonic"] and
                    rec["nan_close"] == 0 and rec["nonpos_close"] == 0 and
                    rec["ohlc_viol"] == 0)
    return rec


def load_price_csv(path):
    """Read a Date,Open,High,Low,Close,Volume CSV (first column = dates)."""
    df = pd.read_csv(path)
    df = df.rename(columns={df.columns[0]: "Date"})
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"]).set_index("Date").sort_index()
    for c in ["Open", "High", "Low", "Close", "Volume"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def check_directory(path, **kwargs):
    """Run :func:`check_frame` over every ``*.csv`` in a directory."""
    out = []
    for fp in sorted(glob.glob(os.path.join(path, "*.csv"))):
        name = os.path.basename(fp)[:-4]
        try:
            rec = check_frame(load_price_csv(fp), **kwargs)
            rec["name"] = name
        except Exception as e:                                # noqa: BLE001
            rec = {"name": name, "error": str(e), "clean": False}
        out.append(rec)
    return out


# ------------------------------------------------------- cross-source check

@dataclass
class TrimmedCorr:
    corr: float          # return correlation on mutually quiet days
    n_divergent: int     # days where the two sources' returns differ > 10%
    n_ca_like: int       # divergent days explained by a clean CA ratio


def trimmed_correlation(a, b, *, quiet=0.15, divergence=0.10):
    """Compare two close series for one instrument, ``a`` adjusted (vendor),
    ``b`` raw (exchange).

    Plain correlation is crushed by a single split day even when the series
    is perfect, so the correlation is computed on mutually quiet days only.
    Divergent days are then classified: if the raw series shows a
    clean-ratio drop that day, the vendor adjusted a real corporate action
    (benign, counted in ``n_ca_like``). Divergences beyond those are the
    suspicious ones; ``n_divergent - n_ca_like`` is the number to gate on.
    """
    j = pd.concat([a, b], axis=1, keys=["a", "b"]).dropna()
    if len(j) < 120:
        return TrimmedCorr(np.nan, 0, 0)
    ra, rb = j["a"].pct_change(), j["b"].pct_change()
    quiet_days = (ra.abs() < quiet) & (rb.abs() < quiet)
    corr = ra[quiet_days].corr(rb[quiet_days])
    div_days = j.index[(ra - rb).abs() > divergence]
    fb = (1 + rb).rdiv(1)                 # 1/(1+rb): close-implied factor
    ca_like = sum(1 for d in div_days
                  if np.isfinite(fb.get(d, np.nan)) and fb[d] > 1.1 and
                  min(abs(fb[d] / g - 1) for g in GRID) < 0.10)
    return TrimmedCorr(float(corr), int(len(div_days)), int(ca_like))


# -------------------------------------------- corporate-action heuristics

# Clean CA ratio grid: bonus (m+n)/n, splits, and compound (split x bonus).
_BONUS = {round((m + n) / n, 4) for m in range(1, 11) for n in range(1, 11)}
_SPLIT = {2.0, 2.5, 5.0, 10.0}
_COMPOUND = {round(s * b, 4) for s in _SPLIT for b in (1.5, 2.0, 3.0)}
GRID = sorted(g for g in _BONUS | _SPLIT | _COMPOUND if 1.08 <= g <= 25)
CONSOL = [2.0, 2.5, 4.0, 5.0, 10.0]       # reverse splits (price rises)
THRESH = 1.18                             # close-implied factor to even consider


def _accept(g, fc, fo, distressed, idx_move):
    """Asymmetric acceptance: the ex-date open gap is the clean CA signal
    but either leg can drift with the day's trading. Small factors (<1.5)
    collide with crash sizes, so they need BOTH legs tight, a calm trailing
    tape, and a calm index: a scheduled bonus is not announced into a
    collapse."""
    ec, eo = abs(fc / g - 1), abs(fo / g - 1)
    if g >= 1.5:
        return (ec <= 0.04 and eo <= 0.15) or (eo <= 0.04 and ec <= 0.15)
    return (ec <= 0.035 and eo <= 0.035 and not distressed and abs(idx_move) <= 0.035)


def snap_series(close, open_=None, index_returns=None, max_gap_days=7):
    """Detect and undo clean-ratio corporate actions in a raw price series.

    Returns ``(adjusted_close, events)`` where events is a list of
    ``(date, observed_factor, snapped_factor)``. Pass ``index_returns`` to
    arm the index-crash guard for small factors; without it, small factors
    are judged as if the index were calm. Pass ``open_`` for the two-leg
    test; without it the close leg stands in for both (weaker, still bounded
    by the trailing-tape and grid conditions).

    A candidate whose previous print is more than ``max_gap_days`` calendar
    days back is never snapped: a relisting after a suspension can land
    near a clean ratio, and a repriced relisting is not a corporate action
    this heuristic can verify. The break stays in the series for the review
    scans to flag. ``max_gap_days=None`` disables the guard.
    """
    close = close.dropna()
    gap_days = close.index.to_series().diff().dt.days
    prev = close.shift(1)
    f_c = prev / close
    if open_ is not None:
        f_o = (prev / open_.reindex(close.index))
    else:
        f_o = pd.Series(np.nan, index=close.index)
    ret = close.pct_change()
    distress = ret.abs().rolling(10).sum().shift(1) > 0.15
    fac = pd.Series(1.0, index=close.index)
    events = []
    cand = f_c[(f_c >= THRESH) | (f_c <= 1 / THRESH)].dropna()
    for d, fc in cand.items():
        if max_gap_days is not None and gap_days.get(d, 1) > max_gap_days:
            continue
        fo = f_o.get(d, np.nan)
        if not np.isfinite(fo) or fo <= 0:
            fo = fc                       # bad/missing open: close leg only
        # a NaN index return fails the calm test, so small factors are
        # rejected on days the index print is missing: the conservative side
        ir = index_returns.get(d, 0.0) if index_returns is not None else 0.0
        dis = bool(distress.get(d, False))
        if fc >= THRESH:                  # split/bonus candidate
            ok = [g for g in GRID if _accept(g, fc, fo, dis, ir)]
            if ok:
                g = min(ok, key=lambda x: abs(fc / x - 1) + abs(fo / x - 1))
                fac.loc[d] = g
                events.append((d, round(float(fc), 4), g))
        else:                             # consolidation candidate (price rose)
            inv, invo = 1 / fc, 1 / fo
            ok = [g for g in CONSOL if _accept(g, inv, invo, dis, ir)]
            if ok:
                g = min(ok, key=lambda x: abs(inv / x - 1) + abs(invo / x - 1))
                fac.loc[d] = 1.0 / g
                events.append((d, round(float(fc), 4), round(1 / g, 4)))
    cp = fac[::-1].cumprod()[::-1]
    div = cp / fac
    return close / div, events


def scan_calm_index_moves(closes, index_close=None, *, window=252,
                          move=0.22, calm=0.05):
    """Flag large single-day moves that happened while the index was calm.

    This is the check for correlation's blind spot: when both sources agree
    on a real as-traded gap (a demerger, say), nothing diverges, and only an
    absolute move scan can see it. Flags are REVIEW items, never automatic
    exclusions: a large single-day move on a calm index day is a
    corporate-action candidate, but it is also exactly what a genuine
    single-name disaster looks like. Promotion to an exclusion is a human
    decision.

    ``closes`` is a date x symbol frame (last ``window`` sessions are
    scanned). With ``index_close`` given, a move only flags if the index
    moved less than ``calm`` that day; without it, every large move flags.
    Returns flag dicts sorted worst-first.
    """
    idx_ret = None
    if index_close is not None and len(index_close):
        idx_ret = pd.to_numeric(index_close, errors="coerce").ffill().pct_change()
    tail = closes.tail(window)
    rets = tail.ffill().pct_change()
    flags = []
    for sym in rets.columns:
        r = rets[sym].dropna()
        for d, rv in r[r.abs() > move].items():
            iv = None
            if idx_ret is not None and d in idx_ret.index and pd.notna(idx_ret.loc[d]):
                iv = float(idx_ret.loc[d])
            if iv is not None and abs(iv) >= calm:
                continue    # whole market moved: not a CA artifact
            flags.append({"symbol": sym, "date": str(pd.Timestamp(d).date()),
                          "move": round(float(rv), 3),
                          "idx_move": (round(iv, 3) if iv is not None else None)})
    flags.sort(key=lambda f: abs(f["move"]), reverse=True)
    return flags


def ground_truth_test(raw_close, trusted_close, *, raw_open=None,
                      index_returns=None, pass_corr=0.985, min_rate=0.85,
                      min_overlap=200, raise_on_fail=True):
    """Test the snapper against names with known-correct adjusted series.

    For each symbol present in both ``raw_close`` and ``trusted_close``
    (date x symbol frames), snap the raw series and compare monthly returns
    with the trusted series. The snapper must recover the real events
    without inventing events on crash days: a symbol passes when the monthly
    return correlation is at least ``pass_corr``. If fewer than ``min_rate``
    of candidate symbols pass, the heuristic itself is broken and the build
    must stop (raises :class:`IntegrityError` unless ``raise_on_fail`` is
    False). Symbols with less than ``min_overlap`` shared days are not
    scored, but they stay in the rate's denominator: a thin archive cannot
    pass the gate by shrinking the test set.

    Returns ``{"n_tested", "n_skipped", "n_passed", "rate", "failures",
    "n_events"}`` where failures is ``[(symbol, corr, n_events), ...]``
    worst-first.
    """
    syms = [s for s in trusted_close.columns if s in raw_close.columns]
    n_tested = 0
    n_skipped = 0
    passed = 0
    failures = []
    n_events = 0
    for s in syms:
        raw = raw_close[s].dropna()
        op = raw_open[s] if raw_open is not None and s in raw_open.columns else None
        adj, ev = snap_series(raw, op, index_returns)
        n_events += len(ev)
        j = pd.concat([adj, trusted_close[s].dropna()], axis=1,
                      keys=["snap", "true"]).dropna()
        if len(j) < min_overlap:
            n_skipped += 1
            continue
        n_tested += 1
        rm = j.resample("ME").last().pct_change().dropna()
        corr = rm["snap"].corr(rm["true"])
        if corr >= pass_corr:
            passed += 1
        else:
            failures.append((s, round(float(corr), 4), len(ev)))
    rate = passed / len(syms) if syms else np.nan
    report = {"n_tested": n_tested, "n_skipped": n_skipped, "n_passed": passed,
              "rate": rate, "failures": sorted(failures, key=lambda x: x[1]),
              "n_events": n_events}
    if raise_on_fail and (n_tested == 0 or rate < min_rate):
        raise IntegrityError(f"snapper failed ground truth: {report}")
    return report


def apply_repairs(df, repairs):
    """Apply manual corporate-action repairs to an OHLC frame.

    ``repairs`` is ``[(cutoff_date, factor), ...]``: each factor multiplies
    all OHLC rows strictly BEFORE its cutoff. This is the mechanism for the
    handful of actions a vendor handles wrongly and a human has verified;
    the table itself is yours to maintain. Mutates and returns ``df``.
    """
    cols = [c for c in ["Open", "High", "Low", "Close"] if c in df.columns]
    for cutoff, factor in repairs:
        before = df.index < pd.Timestamp(cutoff)
        df.loc[before, cols] = df.loc[before, cols] * factor
    return df
