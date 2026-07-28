"""Command-line entry points. Thin wrappers over the library; every command
that validates something exits nonzero on failure so it can gate a build."""
from __future__ import annotations

import argparse
import datetime as dt
import os
import sys

import pandas as pd

from . import bhavcopy, integrity, membership, universe


def _cmd_crawl(args):
    start = dt.date.fromisoformat(args.start) if args.start else None
    end = dt.date.fromisoformat(args.end) if args.end else None
    counts = bhavcopy.download(args.out, start, end)
    failures = counts["failures"]
    if failures and failures != [str(end or dt.date.today())]:
        print(f"failed dates ({len(failures)}): {', '.join(failures)}")
        return 1
    return 0


def _cmd_parse(args):
    big = bhavcopy.build_long(args.raw, cache_path=args.cache)
    print(f"long table: {len(big):,} rows | {big['sym'].nunique():,} symbols | "
          f"{big['date'].min().date()} -> {big['date'].max().date()}")
    return 0


def _cmd_universe(args):
    big = bhavcopy.build_long(args.raw, cache_path=args.cache)
    mask = universe.liquidity_universe(
        big, top_n=args.top_n, adv_window=args.adv_window,
        adv_floor=args.adv_floor, min_history=args.min_history)
    mask.to_csv(args.out)
    summary = universe.universe_summary(mask, big)
    print(summary.to_string(index=False))
    print(f"universe mask -> {args.out}")
    return 0


def _cmd_membership(args):
    if args.constituents and args.changes:
        cons, chg = membership.load_tables(args.constituents, args.changes)
    else:
        print(f"fetching tables from {membership.NIFTY50_WIKI_URL} ...")
        cons, chg = membership.fetch_wikipedia_tables()
    try:
        res = membership.build_membership(
            cons, chg, start=args.start, end=args.end,
            index_size=args.index_size,
            spot_checks=membership.NIFTY50_SPOT_CHECKS if args.index_size == 50 else ())
    except membership.InvariantError as e:
        print(f"REFUSED: {e}")
        return 2
    os.makedirs(args.out_dir, exist_ok=True)
    mask_fp = os.path.join(args.out_dir, "membership_monthend.csv")
    spells_fp = os.path.join(args.out_dir, "membership_spells.csv")
    res.monthend_mask.to_csv(mask_fp)
    res.spells.to_csv(spells_fp, index=False)
    print(f"{res.monthend_mask.shape[0]} month-ends x "
          f"{res.monthend_mask.shape[1]} symbols; "
          f"{res.spot_checks_passed} spot checks passed")
    print(f"-> {mask_fp}\n-> {spells_fp}")
    return 0


def _cmd_verify(args):
    recs = integrity.check_directory(args.dir)
    bad = [r for r in recs if not r.get("clean")]
    for r in recs:
        if "error" in r:
            print(f"{r['name']}: PARSE ERROR {r['error']}")
        elif not r["clean"]:
            print(f"{r['name']}: dup={r['dup_dates']} monotonic={r['monotonic']} "
                  f"nan={r['nan_close']} nonpos={r['nonpos_close']} "
                  f"ohlc_viol={r['ohlc_viol']}")
        elif r["n_extreme"]:
            print(f"{r['name']}: clean, {r['n_extreme']} extreme move(s) to review: "
                  f"{r['extremes'][:3]}")
    print(f"{len(recs)} files, {len(bad)} failed hard checks")
    return 1 if bad else 0


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="nsepit",
        description="Point-in-time NSE universes and survivorship-bias measurement.")
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("crawl", help="download bhavcopy files from NSE")
    c.add_argument("--out", required=True, help="directory for the raw zips")
    c.add_argument("--start", help="YYYY-MM-DD (default: day after last on disk)")
    c.add_argument("--end", help="YYYY-MM-DD (default: today)")
    c.set_defaults(fn=_cmd_crawl)

    c = sub.add_parser("parse", help="parse raw zips into the long-table cache")
    c.add_argument("--raw", required=True)
    c.add_argument("--cache", required=True, help="pickle path for the long table")
    c.set_defaults(fn=_cmd_parse)

    c = sub.add_parser("universe", help="build the liquidity-ranked universe mask")
    c.add_argument("--raw", required=True)
    c.add_argument("--cache", required=True)
    c.add_argument("--out", required=True, help="CSV path for the mask")
    c.add_argument("--top-n", type=int, default=250)
    c.add_argument("--adv-window", type=int, default=63)
    c.add_argument("--adv-floor", type=float, default=5e7)
    c.add_argument("--min-history", type=int, default=252)
    c.set_defaults(fn=_cmd_universe)

    c = sub.add_parser("membership",
                       help="reconstruct point-in-time index membership")
    c.add_argument("--out-dir", required=True)
    c.add_argument("--constituents", help="saved constituents CSV (offline)")
    c.add_argument("--changes", help="saved changes CSV (offline)")
    c.add_argument("--start", default="2009-09-30")
    c.add_argument("--end", default=str(dt.date.today()))
    c.add_argument("--index-size", type=int, default=50)
    c.set_defaults(fn=_cmd_membership)

    c = sub.add_parser("verify", help="integrity-audit a directory of price CSVs")
    c.add_argument("--dir", required=True)
    c.set_defaults(fn=_cmd_verify)

    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
