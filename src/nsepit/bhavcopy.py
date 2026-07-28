"""Download and parse NSE daily bhavcopy (settlement) files.

The bhavcopy is the exchange's end-of-day file listing every security that
traded that day, including companies that were later delisted. That property
is what makes a universe built from it survivorship-free by construction: no
index committee, no vendor curation, just "did it trade".

Two filename/format vintages:

* old:  ``cmDDMMMYYYYbhav.csv.zip`` (through early July 2024)
* new:  ``BhavCopy_NSE_CM_0_0_0_YYYYMMDD_F_0000.csv.zip`` (UDiFF, from
  2024-07-08)

This package ships no market data. :func:`download` fetches files from NSE's
own archive endpoints to a local directory on your machine; see the README
for the redistribution note.
"""
from __future__ import annotations

import datetime as dt
import os
import re
import time
import warnings

import numpy as np
import pandas as pd

UDIFF_FROM = dt.date(2024, 7, 1)  # NSE's UDiFF cutover was 2024-07-08
OLD_RE = re.compile(r"^cm(\d{2})([A-Z]{3})(\d{4})bhav\.csv\.zip$")
NEW_RE = re.compile(r"^BhavCopy_NSE_CM_0_0_0_(\d{8})_F_0000\.csv\.zip$")

# Long-table column order produced by parse_file / build_long.
LONG_COLUMNS = ["sym", "open", "high", "low", "close", "prevclose", "vol", "val", "isin"]


def default_session():
    """A requests session with the headers NSE's archive host expects."""
    import requests

    s = requests.Session()
    s.headers.update({
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                      "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36",
        "Referer": "https://www.nseindia.com/",
    })
    return s


def file_date(filename):
    """Trading date encoded in a bhavcopy filename, or None if unrecognized."""
    m = NEW_RE.match(filename)
    if m:
        return dt.datetime.strptime(m.group(1), "%Y%m%d").date()
    m = OLD_RE.match(filename)
    if m:
        return dt.datetime.strptime(
            f"{m.group(1)}{m.group(2)}{m.group(3)}", "%d%b%Y").date()
    return None


def paths_for(d):
    """(old_filename, old_url), (new_filename, new_url) for date ``d``."""
    mmm = d.strftime("%b").upper()  # C-locale %b, same assumption as strptime above
    old_fn = f"cm{d:%d}{mmm}{d:%Y}bhav.csv.zip"
    new_fn = f"BhavCopy_NSE_CM_0_0_0_{d:%Y%m%d}_F_0000.csv.zip"
    old_url = (f"https://nsearchives.nseindia.com/content/historical/EQUITIES/"
               f"{d:%Y}/{mmm}/{old_fn}")
    new_url = f"https://nsearchives.nseindia.com/content/cm/{new_fn}"
    return (old_fn, old_url), (new_fn, new_url)


def last_on_disk(raw_dir):
    """Most recent bhavcopy date present in ``raw_dir``, or None."""
    latest = None
    for fn in os.listdir(raw_dir):
        d = file_date(fn)
        if d is not None and (latest is None or d > latest):
            latest = d
    return latest


def _have(path):
    return os.path.exists(path) and os.path.getsize(path) > 2000


def _get(session, url, path, retries=3):
    for attempt in range(retries):
        try:
            r = session.get(url, timeout=30)
        except Exception:
            time.sleep(3)
            continue
        if r.status_code == 200 and r.content[:2] == b"PK":
            with open(path, "wb") as f:
                f.write(r.content)
            return "ok"
        if r.status_code == 404:
            return "404"
        time.sleep(2 * (attempt + 1))
    return "fail"


def download(raw_dir, start=None, end=None, *, session=None, delay=0.35,
             include_weekends=False, log=print):
    """Fetch every weekday's bhavcopy from ``start`` through ``end``.

    * ``start`` defaults to the day after the last file already in ``raw_dir``
      (raises if the directory is empty and no start is given).
    * ``end`` defaults to today.
    * A 404 on a weekday means market holiday: NSE publishes nothing, so it
      is recorded as a holiday and skipped. The current day's file appears
      only after market close, so a trailing 404 for today is "pending",
      not a failure.
    * Weekends are skipped by default. NSE has held a handful of special
      Saturday sessions (Budget Saturdays, disaster-recovery drills) with
      published bhavcopies; pass ``include_weekends=True`` to fetch those
      too at the cost of mostly-404 weekend requests.
    * Files are validated by zip magic before being written. Existing valid
      files are skipped, so the crawl is resumable and safe to re-run.

    Returns ``{"ok", "have", "holiday", "fail", "failures"}`` where
    ``failures`` is a list of ISO dates that could not be fetched. A single
    trailing failure equal to ``end`` is usually just today's file not being
    published yet.
    """
    os.makedirs(raw_dir, exist_ok=True)
    if start is None:
        prev = last_on_disk(raw_dir)
        if prev is None:
            raise ValueError("empty archive: pass start= explicitly")
        start = prev + dt.timedelta(days=1)
    if end is None:
        end = dt.date.today()
    if session is None:
        session = default_session()

    counts = {"ok": 0, "have": 0, "holiday": 0, "fail": 0}
    failures = []
    d = start
    while d <= end:
        if d.weekday() < 5 or include_weekends:
            (old_fn, old_url), (new_fn, new_url) = paths_for(d)
            old_p, new_p = os.path.join(raw_dir, old_fn), os.path.join(raw_dir, new_fn)
            if _have(old_p) or _have(new_p):
                counts["have"] += 1
            else:
                if d >= UDIFF_FROM:
                    s = _get(session, new_url, new_p)
                else:
                    # legacy format first; a 404 near the cutover may just
                    # mean the file only exists under the new name
                    s = _get(session, old_url, old_p)
                    if s == "404":
                        s = _get(session, new_url, new_p)
                key = "ok" if s == "ok" else ("holiday" if s == "404" else "fail")
                counts[key] += 1
                if key == "fail":
                    failures.append(str(d))
                if delay:
                    time.sleep(delay)
        d += dt.timedelta(days=1)
    log(f"crawl {start} -> {end}: {counts}")
    counts["failures"] = failures
    return counts


def parse_file(path):
    """Parse one bhavcopy zip (either vintage) into a normalized frame.

    Keeps EQ-series equities only. Columns: :data:`LONG_COLUMNS`. ``val`` is
    total traded value in rupees, the input to trailing-liquidity ranking.
    """
    if os.path.basename(path).startswith("cm"):
        want = {"SYMBOL", "SERIES", "OPEN", "HIGH", "LOW", "CLOSE",
                "PREVCLOSE", "TOTTRDQTY", "TOTTRDVAL", "ISIN"}
        d = pd.read_csv(path, usecols=lambda c: c.strip() in want)
        d.columns = [c.strip() for c in d.columns]
        d = d[d["SERIES"] == "EQ"]
        isin = d["ISIN"] if "ISIN" in d.columns else pd.Series(np.nan, index=d.index)
        return pd.DataFrame({"sym": d["SYMBOL"].values, "open": d["OPEN"].values,
                             "high": d["HIGH"].values, "low": d["LOW"].values,
                             "close": d["CLOSE"].values, "prevclose": d["PREVCLOSE"].values,
                             "vol": d["TOTTRDQTY"].values, "val": d["TOTTRDVAL"].values,
                             "isin": isin.values})
    d = pd.read_csv(path, usecols=["TckrSymb", "SctySrs", "FinInstrmTp", "ISIN",
                                   "OpnPric", "HghPric", "LwPric", "ClsPric",
                                   "PrvsClsgPric", "TtlTradgVol", "TtlTrfVal"])
    d = d[(d["SctySrs"] == "EQ") & (d["FinInstrmTp"] == "STK")]
    return pd.DataFrame({"sym": d["TckrSymb"].values, "open": d["OpnPric"].values,
                         "high": d["HghPric"].values, "low": d["LwPric"].values,
                         "close": d["ClsPric"].values, "prevclose": d["PrvsClsgPric"].values,
                         "vol": d["TtlTradgVol"].values, "val": d["TtlTrfVal"].values,
                         "isin": d["ISIN"].values})


def _parse_files(raw_dir, files, log=print):
    t0 = time.time()
    frames = []
    for i, (d, f) in enumerate(files):
        t = parse_file(os.path.join(raw_dir, f))
        t["date"] = pd.Timestamp(d)
        frames.append(t)
        if (i + 1) % 800 == 0:
            log(f"  {i + 1}/{len(files)}  ({time.time() - t0:.0f}s)")
    big = pd.concat(frames, ignore_index=True)
    for c in ["open", "high", "low", "close", "prevclose", "vol", "val"]:
        big[c] = pd.to_numeric(big[c], errors="coerce").astype("float32")
    big["isin"] = big["isin"].astype("category")
    big = big.dropna(subset=["close"])
    log(f"parsed {len(big):,} rows from {len(files)} files in {time.time() - t0:.0f}s")
    return big


def build_long(raw_dir, cache_path=None, *, log=print):
    """Parse every bhavcopy in ``raw_dir`` into one long table.

    Columns: date + :data:`LONG_COLUMNS`, one row per (date, symbol).
    With ``cache_path`` set, the full parse happens once; later calls extend
    the cached table with only the files newer than its last date (the
    periodic-refresh path). ~17 years of files is a few minutes of parsing,
    so you want the cache for anything interactive.

    The extension path only looks FORWARD: a file backfilled for a date at
    or before the cache's last date is not picked up (a warning is emitted
    when this is detected). Delete the cache and rebuild after backfilling
    holes.
    """
    files = sorted((fd, f) for f in os.listdir(raw_dir)
                   if (fd := file_date(f)) is not None)
    if not files:
        raise ValueError(f"no bhavcopy files found in {raw_dir}")
    if cache_path and os.path.exists(cache_path):
        log(f"loading cache {cache_path} ...")
        big = pd.read_pickle(cache_path)
        last = big["date"].max()
        cached_dates = set(big["date"].unique())
        holes = [d for d, _ in files
                 if pd.Timestamp(d) <= last and pd.Timestamp(d) not in cached_dates]
        if holes:
            warnings.warn(
                f"{len(holes)} on-disk bhavcopy file(s) at or before the cache's "
                f"last date ({last.date()}) are missing from the cache (first: "
                f"{holes[0]}); the forward-only extension will not pick them up. "
                f"Delete {cache_path} to rebuild with the backfilled dates.",
                stacklevel=2)
        new = [(d, f) for d, f in files if pd.Timestamp(d) > last]
        if not new:
            return big
        log(f"extending cache past {last.date()} with {len(new)} new files ...")
        add = _parse_files(raw_dir, new, log=log)
        big = pd.concat([big[add.columns], add], ignore_index=True)
        big["isin"] = big["isin"].astype("category")
    else:
        big = _parse_files(raw_dir, files, log=log)
    big["sym"] = big["sym"].astype("category")
    if cache_path:
        big.to_pickle(cache_path)
        log(f"cache -> {cache_path} ({len(big):,} rows)")
    return big
