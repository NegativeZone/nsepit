"""Price panels out of the bhavcopy long table.

The long table already contains every close the exchange printed, including
for companies that later delisted. That makes it the one free price source
for Indian equities with no survivorship hole: vendors erase dead names,
the exchange's own settlement files cannot. What the raw closes lack is
corporate-action adjustment; :func:`nsepit.integrity.snap_series` supplies
it where the evidence clears its bar, and leaves everything ambiguous as a
real move.

After building a panel, run :func:`nsepit.integrity.check_frame` and
:func:`nsepit.integrity.scan_calm_index_moves` over it. The scans exist for
exactly the gaps the snapper refuses to touch.
"""
from __future__ import annotations

import logging

import pandas as pd

from .integrity import snap_series

EVENT_COLUMNS = ["symbol", "date", "observed", "snapped"]

log = logging.getLogger(__name__)


def _pivot(long_df, value):
    return long_df.pivot_table(index="date", columns="sym", values=value,
                               aggfunc="last", observed=True).sort_index()


def volumes_from_long(long_df, *, renames=None):
    """Date x symbol traded-quantity frame from the long table.

    ``renames`` as in :func:`closes_from_long`, and pass the SAME map: a
    volume panel that is not column-aligned with its close panel silently
    truncates history in :func:`nsepit.bias.daily_eligibility`.
    """
    vols = _pivot(long_df, "vol")
    return _apply_renames(vols, renames) if renames else vols


def _apply_renames(frame, renames):
    """Merge each old ticker's column into its new symbol. Refuses when the
    two series overlap in time (that is two different listings, not a
    rename)."""
    frame = frame.copy()
    for old, new in renames.items():
        if old not in frame.columns:
            continue
        if new in frame.columns:
            both = frame[old].notna() & frame[new].notna()
            if both.any():
                raise ValueError(
                    f"rename {old} -> {new}: series overlap on "
                    f"{int(both.sum())} day(s); not a rename")
            frame[new] = frame[new].combine_first(frame[old])
        else:
            frame[new] = frame[old]
        frame = frame.drop(columns=old)
    return frame


def closes_from_long(long_df, *, adjust=True, index_close=None, renames=None):
    """Date x symbol close frame from the long table.

    With ``adjust=True`` (default) each symbol's series goes through the
    corporate-action snapper, using the open leg for the two-leg test. Pass
    ``index_close`` (any close series for a broad index) to arm the
    calm-index guard; without it, small-ratio candidates are judged as if
    the index were calm, which is the permissive direction.

    ``renames`` is an optional ``{old_ticker: new_symbol}`` map that splices
    a company's pre-rename prints onto its current symbol (Tata Motors
    traded as TATAMOTORS before it became TMPV; the membership mask only
    knows TMPV). No default map ships: a rename that rides on a demerger
    carries a real price break at the boundary, and deciding what that
    break means needs a human. The snapper judges the spliced boundary like
    any other gap, and refuses it entirely when the prints are more than a
    few sessions apart.

    Returns ``(closes, events)`` where events is one row per snapped
    corporate action (symbol, date, observed factor, snapped factor). Keep
    the events frame with your panel: it is the record of every price your
    pipeline changed. The returned frame is the record; the one-line summary
    goes to this module's logger at INFO, which a library caller sees only
    after ``logging.basicConfig(level="INFO")``.
    """
    raw_c = _pivot(long_df, "close")
    if renames:
        raw_c = _apply_renames(raw_c, renames)
    if not adjust:
        return raw_c, pd.DataFrame(columns=EVENT_COLUMNS)
    # pivot drops all-NaN columns, so reindex keeps symbols whose opens are
    # entirely missing (snap_series falls back to the close leg for those)
    raw_o = _pivot(long_df, "open")
    if renames:
        raw_o = _apply_renames(raw_o, renames)
    raw_o = raw_o.reindex(columns=raw_c.columns)
    idx_ret = None
    if index_close is not None:
        idx_ret = pd.to_numeric(index_close, errors="coerce").ffill().pct_change()
    out = {}
    events = []
    for sym in raw_c.columns:
        adj, ev = snap_series(raw_c[sym].dropna(), raw_o[sym], idx_ret)
        out[sym] = adj
        events += [(sym, d.date(), obs, g) for d, obs, g in ev]
    closes = pd.DataFrame(out).reindex(raw_c.index)
    events = pd.DataFrame(events, columns=EVENT_COLUMNS)
    log.info("%d symbols; %d corporate-action event(s) snapped",
             closes.shape[1], len(events))
    return closes, events
