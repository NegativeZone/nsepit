"""Command-line entry points. Thin wrappers over the library; every command
that validates something exits nonzero on failure so it can gate a build."""
from __future__ import annotations

import argparse
import datetime as dt
import logging
import os
import sys

import pandas as pd

from . import bhavcopy, bias, integrity, membership, prices, strategies, universe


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
    end = args.end
    if end is not None:
        try:
            end_ts = pd.Timestamp(end)
        except (ValueError, TypeError):
            print(f"REFUSED: unparseable --end {end!r}")
            return 2
    if bool(args.constituents) != bool(args.changes):
        print("REFUSED: pass both --constituents and --changes, or neither")
        return 2
    if args.constituents:
        cons, chg = membership.load_tables(args.constituents, args.changes)
    elif args.fetch:
        print(f"fetching tables from {membership.NIFTY50_WIKI_URL} ...")
        cons, chg = membership.fetch_wikipedia_tables()
    else:
        cons, chg = membership.load_bundled_tables()
        snapshot_ts = pd.Timestamp(membership.BUNDLED_SNAPSHOT_END)
        if end is None:
            end = membership.BUNDLED_SNAPSHOT_END
        elif end_ts > snapshot_ts:
            print(f"REFUSED: bundled snapshot ends {membership.BUNDLED_SNAPSHOT_END}; "
                  f"pass --fetch (or your own CSVs) to build through {end}")
            return 2
        print(f"using bundled snapshot (through {membership.BUNDLED_SNAPSHOT_END}); "
              f"--fetch pulls the live tables")
    if end is None:
        end = str(dt.date.today())
    spot_checks = (membership.NIFTY50_SPOT_CHECKS if args.index_size == 50
                   else ())
    try:
        res = membership.build_membership(
            cons, chg, start=args.start, end=end,
            index_size=args.index_size, spot_checks=spot_checks)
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
          f"{len(spot_checks)} spot checks passed")
    print(f"-> {mask_fp}\n-> {spells_fp}")
    return 0


def _cmd_prices(args):
    big = bhavcopy.build_long(args.raw, cache_path=args.cache)
    index_close = None
    if args.index_csv:
        idx = pd.read_csv(args.index_csv, index_col=0, parse_dates=True)
        index_close = idx["Close"] if "Close" in idx.columns else idx.iloc[:, 0]
    closes, events = prices.closes_from_long(
        big, adjust=not args.no_adjust, index_close=index_close)
    closes.to_csv(args.out)
    print(f"close panel -> {args.out}")
    if not args.no_adjust:
        events_out = args.events_out or f"{args.out}.events.csv"
        events.to_csv(events_out, index=False)
        print(f"snapped events -> {events_out}")
        if index_close is None:
            print("note: no --index-csv, so the calm-index guard was unarmed "
                  "for small-ratio candidates")
    return 0


def _read_panel(path):
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    return df.apply(pd.to_numeric, errors="coerce")


def _cmd_bias(args):
    px = _read_panel(args.prices)
    mask_raw = pd.read_csv(args.membership, index_col=0, parse_dates=True)
    # refuse rather than guess: astype(bool) would turn a blank cell into a
    # member, the anti-conservative direction for a bias measurement
    if mask_raw.isna().any().any() or \
            not mask_raw.isin([True, False, 0, 1]).all().all():
        print("REFUSED: membership mask has missing or non-boolean cells; "
              "a blank would silently count as a member")
        return 2
    mask = mask_raw.astype(bool)
    volumes = _read_panel(args.volumes) if args.volumes else None
    strats = {
        "Equal weight": strategies.equal_weight(),
        f"Momentum 12-1 top{args.k}": strategies.momentum_topk(k=args.k),
        f"Random top{args.k}": strategies.random_topk(k=args.k),
    }
    report = bias.measure_bias(px, mask, strats, eval_start=args.eval_start,
                               volumes=volumes)
    print("Survivorship bias, measured (pit minus retro, same panel, "
          "same engine):\n")
    print(bias.format_report(report))
    if args.baseline:
        base = bias.random_baseline(px, mask, eval_start=args.eval_start,
                                    k=args.k, n_seeds=args.baseline)
        print(f"\nrandom top-{args.k} baseline ({args.baseline} seeds): "
              f"CAGR median {base['CAGR'].median():.1%} "
              f"[{base['CAGR'].quantile(0.05):.1%} .. "
              f"{base['CAGR'].quantile(0.95):.1%}]")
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
                       help="reconstruct point-in-time index membership "
                            "(bundled snapshot by default)")
    c.add_argument("--out-dir", required=True)
    c.add_argument("--fetch", action="store_true",
                   help="fetch live tables from Wikipedia instead of the "
                        "bundled snapshot")
    c.add_argument("--constituents", help="saved constituents CSV (offline)")
    c.add_argument("--changes", help="saved changes CSV (offline)")
    c.add_argument("--start", default="2009-09-30")
    c.add_argument("--end", help="last month-end (default: snapshot end, "
                                 "or today with --fetch)")
    c.add_argument("--index-size", type=int, default=50)
    c.set_defaults(fn=_cmd_membership)

    c = sub.add_parser("prices",
                       help="build a survivorship-free close panel from the "
                            "long-table cache")
    c.add_argument("--raw", required=True)
    c.add_argument("--cache", required=True)
    c.add_argument("--out", required=True, help="CSV path for the close panel")
    c.add_argument("--events-out", help="CSV path for snapped CA events "
                                        "(default: <out>.events.csv)")
    c.add_argument("--no-adjust", action="store_true",
                   help="raw closes, no corporate-action snapping")
    c.add_argument("--index-csv", help="index close CSV (Date,Close) to arm "
                                       "the calm-index guard")
    c.set_defaults(fn=_cmd_prices)

    c = sub.add_parser("bias",
                       help="measure survivorship bias of the toy strategies "
                            "on your panel")
    c.add_argument("--prices", required=True, help="close panel CSV (date x symbol)")
    c.add_argument("--membership", required=True,
                   help="month-end membership mask CSV")
    c.add_argument("--eval-start", required=True)
    c.add_argument("--volumes", help="volume panel CSV (date x symbol)")
    c.add_argument("--k", type=int, default=10)
    c.add_argument("--baseline", type=int, default=0, metavar="N",
                   help="also run an N-seed random baseline on the pit universe")
    c.set_defaults(fn=_cmd_bias)

    c = sub.add_parser("verify", help="integrity-audit a directory of price CSVs")
    c.add_argument("--dir", required=True)
    c.set_defaults(fn=_cmd_verify)

    args = p.parse_args(argv)
    # stdout, not logging's stderr default: progress belongs in the same
    # stream as the results, so `nsepit parse ... > run.log` keeps both
    logging.basicConfig(level=logging.INFO, format="%(message)s",
                        stream=sys.stdout)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
