"""Point-in-time index membership by walking replacement history backwards.

Method: take the current constituent set (known), then undo every dated
change that happened after the as-of date. ``membership(d)`` = current set
with each change dated after ``d`` reversed. Company identities are
normalized through an alias table before any set arithmetic, so a renamed
company (Sesa Goa becoming Vedanta, say) cannot double-count.

The build refuses to emit output unless its invariants hold: a changes
table carrying the columns it claims to, exactly ``index_size`` members at
every month-end, no duplicate symbols after name-to-symbol mapping, every
name mapped to a traded symbol. On top of the
invariants sit hard-coded spot checks against known index events; see
:data:`NIFTY50_SPOT_CHECKS`. Any failure raises :class:`InvariantError`.

The replacement history for NIFTY 50 comes from Wikipedia's constituent and
changes tables (facts under CC BY-SA). :func:`fetch_wikipedia_tables` pulls
them live; :func:`load_tables` reads previously saved CSVs so the build also
works offline and reproducibly.
"""
from __future__ import annotations

import io
import re
from dataclasses import dataclass

import pandas as pd

NIFTY50_WIKI_URL = "https://en.wikipedia.org/wiki/NIFTY_50"

# The package bundles a snapshot of the constituent and changes tables
# (facts about a public index, derived from the Wikipedia page above,
# CC BY-SA) so the reconstruction works offline out of the box. Spot
# checks pin the snapshot through 2026-05-31; the end date below is the
# last month-end the snapshot's tables cover. For anything later, refresh
# via fetch_wikipedia_tables or your own CSVs.
BUNDLED_SNAPSHOT_END = "2026-06-30"

# Entity aliases: map every historical name to ONE canonical name before any
# set arithmetic. Critical for renamed companies that appear in the changes
# table under different names.
ALIASES = {
    "Sesa Goa": "Vedanta",
    "Jaiprakash Associates": "JP Associates",
}

# Canonical company name -> NSE symbol. Ex-members MUST be here: they are
# gone from the constituents table and nothing else can map them.
#
# Current constituents are listed too, and look redundant because
# build_membership overrides them from the constituents table's own Symbol
# column. They are not: the moment a name exits, it leaves that table and
# falls through to this dict. Pre-staging every current member is what lets
# fetch_wikipedia_tables survive the next index reshuffle without a source
# edit. Delete them and the next --fetch refuses with "unmapped names".
NAME2SYM = {
    "Suzlon": "SUZLON",
    "Reliance Capital": "RELCAPITAL",
    "Reliance Communications": "RCOM",
    "Reliance Power": "RPOWER",
    "Steel Authority of India": "SAIL",
    "Sterlite Industries": "STER",
    "Siemens India": "SIEMENS",
    "Reliance Infrastructure": "RELINFRA",
    "JP Associates": "JPASSOCIAT",
    "Ranbaxy Laboratories": "RANBAXY",
    "United Spirits": "UNITDSPR",
    "DLF": "DLF",
    "Jindal Steel & Power": "JINDALSTEL",
    "IDFC": "IDFC",
    "NMDC": "NMDC",
    "Cairn India": "CAIRN",
    "Punjab National Bank": "PNB",
    "Vedanta": "VEDL",
    "BHEL": "BHEL",
    "Idea Cellular": "IDEA",
    "ACC": "ACC",
    "Bank of Baroda": "BANKBARODA",
    "Tata Power": "TATAPOWER",
    "Ambuja Cements": "AMBUJACEM",
    "Aurobindo Pharma": "AUROPHARMA",
    "Bosch India": "BOSCHLTD",
    "Lupin": "LUPIN",
    "Hindustan Petroleum": "HINDPETRO",
    "Indiabulls Housing Finance": "IBULHSGFIN",
    "Yes Bank": "YESBANK",
    "Zee Entertainment Enterprises": "ZEEL",
    "Bharti Infratel": "INDUSTOWER",
    "GAIL": "GAIL",
    "Indian Oil Corporation": "IOC",
    "Shree Cement": "SHREECEM",
    "HDFC": "HDFC",
    "UPL": "UPL",
    "Divi's Laboratories": "DIVISLAB",
    "LTIMindtree": "LTIM",
    "Bharat Petroleum": "BPCL",
    "Britannia Industries": "BRITANNIA",
    "Hero MotoCorp": "HEROMOTOCO",
    "IndusInd Bank": "INDUSINDBK",
    "Grasim Industries": "GRASIM",
    "Wipro": "WIPRO",
    "Idea": "IDEA",
    # pre-2011 exits: identity needed for rollback, prices rarely needed
    "Unitech": "UNITECH",
    "ABB India": "ABB",
    "Tata Communications": "TATACOMM",
    "NALCO": "NATIONALUM",
    "Satyam Computer Services": "SATYAMCOMP",
    "Reliance Petroleum": "RPL",
    "MTNL": "MTNL",
    "Dabur": "DABUR",
    "IPCL": "IPCL",
    "Oriental Bank of Commerce": "ORIENTBANK",
    "Tata Tea": "TATATEA",
    "Tata Chemicals": "TATACHEM",
    "Jet Airways": "JETAIRWAYS",
    "Colgate-Palmolive India": "COLPAL",
    "Shipping Corporation of India": "SCI",
    "Indian Hotels Company": "INDHOTEL",
    "GlaxoSmithKline Pharmaceuticals": "GLAXO",
    "Dr. Reddy's Laboratories": "DRREDDY",
    "Bajaj Auto": "BAJAJ-AUTO",
    "Kotak Mahindra Bank": "KOTAKBANK",
    "Axis Bank": "AXISBANK",
    "NTPC": "NTPC",
    "Power Grid": "POWERGRID",
    "Coal India": "COALINDIA",
    "Asian Paints": "ASIANPAINT",
    "UltraTech Cement": "ULTRACEMCO",
    "IndusInd": "INDUSINDBK",
    "Tech Mahindra": "TECHM",
    "Tata Consultancy Services": "TCS",
    "Eicher Motors": "EICHERMOT",
    "Adani Ports & SEZ": "ADANIPORTS",
    "Bajaj Finance": "BAJFINANCE",
    "Bajaj Finserv": "BAJAJFINSV",
    "Titan Company": "TITAN",
    "JSW Steel": "JSWSTEEL",
    "Nestlé India": "NESTLEIND",
    "HDFC Life": "HDFCLIFE",
    "SBI Life Insurance Company": "SBILIFE",
    "Tata Consumer Products": "TATACONSUM",
    "Apollo Hospitals": "APOLLOHOSP",
    "Adani Enterprises": "ADANIENT",
    "Shriram Finance": "SHRIRAMFIN",
    "Bharat Electronics": "BEL",
    "Trent": "TRENT",
    "Jio Financial Services": "JIOFIN",
    "Eternal": "ETERNAL",
    "IndiGo": "INDIGO",
    "Max Healthcare": "MAXHEALTH",
}

# Spot checks against known NIFTY 50 events: (as-of date, company, expected
# membership). These are public index facts; if the reconstruction disagrees
# with any of them, the build refuses to emit output.
NIFTY50_SPOT_CHECKS = [
    ("2012-06-30", "Ranbaxy Laboratories", True),
    ("2015-06-30", "Ranbaxy Laboratories", False),
    ("2014-06-30", "HDFC", True),
    ("2023-08-31", "HDFC", False),
    ("2014-06-30", "Cairn India", True),
    ("2016-06-30", "Cairn India", False),
    ("2012-06-30", "IDFC", True),
    ("2015-06-30", "IDFC", False),
    ("2016-06-30", "Yes Bank", True),
    ("2020-06-30", "Yes Bank", False),
    ("2011-06-30", "Vedanta", True),        # as Sesa Goa
    ("2016-12-31", "Vedanta", False),       # between its two spells
    ("2018-06-30", "Vedanta", True),
    ("2010-06-30", "Kotak Mahindra Bank", True),
    ("2024-12-31", "Trent", True),
    ("2012-06-30", "Sterlite Industries", True),
    ("2025-06-30", "Hero MotoCorp", True),
    ("2025-12-31", "Hero MotoCorp", False),
    ("2025-12-31", "IndiGo", True),
    ("2026-05-31", "Max Healthcare", True),
]


class InvariantError(RuntimeError):
    """A membership invariant or spot check failed; output was refused."""


@dataclass
class MembershipResult:
    monthend_mask: pd.DataFrame   # month-end index x symbol, boolean
    spells: pd.DataFrame          # symbol, first_monthend, gone_by
    name2sym: dict                # resolved name -> symbol map actually used


def normalize(name, aliases=None):
    """Strip footnote markers and resolve the name through the alias table."""
    aliases = ALIASES if aliases is None else aliases
    name = re.sub(r"\[.*?\]", "", str(name)).strip()
    return aliases.get(name, name)


def _canonical_changes(changes, aliases):
    """Normalize a changes table's excluded/included/date columns."""
    chg = changes.copy()
    missing = {"excluded", "included", "date"} - set(chg.columns)
    if missing:
        # refuse rather than guess by position: a mis-assigned column would
        # move membership boundaries without tripping the count invariant
        raise InvariantError(f"changes table missing column(s): {sorted(missing)}")
    if not pd.api.types.is_datetime64_any_dtype(chg["date"]):
        raw = chg["date"].map(lambda s: re.sub(r"\[.*?\]", "", str(s)).strip())
        # explicit formats only: a lenient parser would silently mis-date
        # ambiguous strings and move membership boundaries without tripping
        # the count invariant
        parsed = pd.Series(pd.NaT, index=raw.index)
        for fmt in ("%d %B %Y", "%d %b %Y", "%Y-%m-%d"):
            parsed = parsed.fillna(pd.to_datetime(raw, format=fmt, errors="coerce"))
        if parsed.isna().any():
            bad = chg.loc[parsed.isna(), "date"].tolist()[:5]
            raise InvariantError(f"unparseable change dates: {bad}")
        chg["date"] = parsed
    chg["excluded"] = chg["excluded"].map(lambda n: normalize(n, aliases))
    chg["included"] = chg["included"].map(lambda n: normalize(n, aliases))
    # stable sort: same-date changes must keep source order or a chained
    # same-date replacement would un-walk in the wrong order
    return chg.sort_values("date", kind="stable").reset_index(drop=True)


def _pick_tables(tables):
    """From a list of scraped tables, find (constituents, changes)."""
    cons = chg = None
    for t in tables:
        cols = [str(c).strip().lower() for c in t.columns]
        if cons is None and any("company" in c for c in cols) and any("symbol" in c for c in cols):
            cons = t
        if chg is None and any(k in c for c in cols for k in ("exclud", "remov")) \
                and any(k in c for c in cols for k in ("includ", "add")):
            chg = t
    if cons is None or chg is None:
        raise InvariantError("could not locate constituents/changes tables in page")

    def _find(t, *keys):
        for c in t.columns:
            if any(k in str(c).strip().lower() for k in keys):
                return c
        return None

    cons = cons.rename(columns={_find(cons, "company"): "Company",
                                _find(cons, "symbol"): "Symbol"})
    date_col = _find(chg, "date")
    if date_col is None:
        raise InvariantError("changes table has no date column")
    out = pd.DataFrame({
        "excluded": chg[_find(chg, "exclud", "remov")],
        "included": chg[_find(chg, "includ", "add")],
        "date": chg[date_col],
    })
    return cons[["Company", "Symbol"]], out


def fetch_wikipedia_tables(url=NIFTY50_WIKI_URL, session=None):
    """Fetch (constituents, changes) tables from Wikipedia.

    Needs the ``net`` extra (``pip install 'nsepit[net]'``) for requests and
    lxml; the bundled snapshot and :func:`load_tables` need neither.

    Wikipedia's page layout can drift. If this breaks, save the two tables as
    CSVs yourself and use :func:`load_tables`; the rest of the build is
    identical. Raw column names are handled tolerantly either way.
    """
    if session is None:
        try:
            import requests
        except ImportError as e:                              # pragma: no cover
            raise ImportError("fetching needs requests: "
                              "pip install 'nsepit[net]'") from e

        session = requests.Session()
        session.headers["User-Agent"] = "nsepit (point-in-time universe builder)"
    r = session.get(url, timeout=30)
    r.raise_for_status()
    try:
        tables = pd.read_html(io.StringIO(r.text))
    except ImportError as e:                                  # pragma: no cover
        raise ImportError("parsing the page needs lxml: "
                          "pip install 'nsepit[net]'") from e
    return _pick_tables(tables)


def load_tables(constituents_csv, changes_csv):
    """Offline path: read previously saved constituents/changes CSVs."""
    cons = pd.read_csv(constituents_csv)
    chg = pd.read_csv(changes_csv)
    return _pick_tables([cons, chg])


def load_bundled_tables():
    """The bundled NIFTY 50 snapshot (see :data:`BUNDLED_SNAPSHOT_END`).

    Works offline. Do not reconstruct membership past the snapshot date
    with these tables: changes after it are simply absent, and the count
    invariant cannot notice a change that is not in the table.
    """
    from importlib.resources import files

    d = files("nsepit") / "data"
    return load_tables(
        io.StringIO((d / "nifty50_constituents.csv").read_text(encoding="utf-8")),
        io.StringIO((d / "nifty50_changes.csv").read_text(encoding="utf-8")))


def membership_at(date, current, changes):
    """Membership set at ``date``: current set with later changes undone.

    ``changes`` must be date-sorted with normalized names (see
    :func:`build_membership`, which prepares it). Walking newest-first, each
    change after ``date`` is reversed: drop the name it added, restore the
    name it removed.
    """
    s = set(current)
    for _, row in changes[changes["date"] > date].iloc[::-1].iterrows():
        s.discard(row["included"])
        s.add(row["excluded"])
    return s


def build_membership(constituents, changes, *, start, end, index_size=50,
                     name2sym=None, aliases=None, spot_checks=()):
    """Reconstruct month-end membership and validate it, or refuse.

    Returns a :class:`MembershipResult` whose ``monthend_mask`` is a
    month-end x symbol boolean frame and whose ``spells`` lists one row per
    membership spell (symbol, first month-end in, first month-end out).

    Raises :class:`InvariantError` if ``changes`` lacks an excluded,
    included or date column, any month-end has the wrong member count, any
    name has no symbol mapping, two names collapse to one symbol on the same
    date, or any spot check disagrees. No partial output.
    """
    aliases = ALIASES if aliases is None else aliases
    base = dict(NAME2SYM) if name2sym is None else dict(name2sym)
    chg = _canonical_changes(changes, aliases)

    cons = constituents.copy()
    cons["Company"] = cons["Company"].map(lambda n: normalize(n, aliases))
    current = set(cons["Company"])
    if len(current) != index_size:
        raise InvariantError(f"current constituent set has {len(current)}, "
                             f"expected {index_size}")

    resolved = dict(base)
    for _, r in cons.iterrows():
        resolved[r["Company"]] = str(r["Symbol"]).strip()

    dates = pd.date_range(start, end, freq="ME")
    if len(dates) == 0:
        raise InvariantError(f"no month-ends between {start} and {end}")

    # ---- invariants: member count, mapping coverage, symbol collisions ----
    bad_counts, unmapped, collisions = [], set(), []
    sets = {}
    for d in dates:
        s = membership_at(d, current, chg)
        sets[d] = s
        if len(s) != index_size:
            bad_counts.append((d.date(), len(s)))
        missing = {n for n in s if n not in resolved}
        unmapped |= missing
        syms = {resolved[n] for n in s if n in resolved}
        if len(syms) != len(s) - len(missing):
            collisions.append(d.date())
    problems = []
    if bad_counts:
        problems.append(f"{len(bad_counts)} month-ends with wrong member count "
                        f"(first: {bad_counts[0]})")
    if unmapped:
        problems.append(f"unmapped names: {sorted(unmapped)}")
    if collisions:
        problems.append(f"symbol collisions on {collisions[:3]}")
    if problems:
        raise InvariantError("; ".join(problems))

    # ---- spot checks against known index events ----
    failures = []
    for d, name, expect in spot_checks:
        got = normalize(name, aliases) in membership_at(pd.Timestamp(d), current, chg)
        if got != expect:
            failures.append(f"{name} @ {d}: expected {expect}, got {got}")
    if failures:
        raise InvariantError("spot checks failed: " + "; ".join(failures))

    # ---- emit month-end mask and membership spells, as symbols ----
    sym_sets = {d: {resolved[n] for n in sets[d]} for d in dates}
    all_syms = sorted(set().union(*sym_sets.values()))
    mask = pd.DataFrame({s: [s in sym_sets[d] for d in dates] for s in all_syms},
                        index=dates)

    spells = []
    for sym in all_syms:
        m = mask[sym]
        in_spell, first = False, None
        for d in dates:
            if m[d] and not in_spell:
                in_spell, first = True, d
            elif not m[d] and in_spell:
                spells.append((sym, first.date(), d.date()))
                in_spell = False
        if in_spell:
            spells.append((sym, first.date(), None))
    spells = pd.DataFrame(spells, columns=["symbol", "first_monthend", "gone_by"])

    return MembershipResult(monthend_mask=mask, spells=spells, name2sym=resolved)
