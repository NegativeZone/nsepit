# nsepit

Point-in-time NSE universes, and survivorship bias you can measure.

Most retail backtests on Indian equities run on today's index members. Every
historical portfolio inside them quietly excludes the companies that died.
Everyone knows this is bad. Fewer people check how bad, and the answer turns
out to depend heavily on the strategy: the bias is not a constant you can
subtract. This package rebuilds the universe as it actually was, and then
measures the bias for whatever strategy you hand it.

Methodology background: [the write-up this code was extracted from](https://negativezone.github.io/2026/07/28/market_heuristics.html).

## What it does

**Point-in-time index membership** (`nsepit.membership`). Start from the
current NIFTY 50 constituents, walk the dated replacement history backwards,
undo each change. Renames and mergers are resolved through an alias table
before any set arithmetic, so Sesa Goa and Vedanta count as one company, not
two. The build refuses to emit output unless its invariants hold: exactly 50
members at every month-end, no duplicate symbols, every name mapped to a
traded symbol. Twenty hard-coded spot checks against known index events sit
on top. Any failure raises; there is no partial output.

**A survivorship-free liquidity universe** (`nsepit.bhavcopy`,
`nsepit.universe`). The exchange's own daily settlement file (the bhavcopy)
lists every security that traded that day, including names that later
delisted. Membership is trailing liquidity rank: top N by 63-day median
traded value, above a floor, with a year of history. A company that delisted
in 2013 is in the 2012 universe because it traded in 2012. No committee and
no vendor curation involved.

**Integrity checks that stop the build** (`nsepit.integrity`). Frame audits
(duplicate dates, OHLC violations, non-positive closes, extreme moves), a
cross-source check that classifies divergent days instead of averaging over
them, and a corporate-action snapper that only undoes a price gap when the
close-implied and open-implied factors both point at the same standard
ratio, with tighter demands the smaller (more crash-like) the ratio gets.
Ambiguous gaps stay real moves, because a large single-day drop is also what
a genuine disaster looks like. The scan for correlation's blind spot (both
sources agreeing on a real as-traded gap) is review-only by design: it
reports, it never auto-excludes.

**The bias harness** (`nsepit.bias`). Run any strategy callable twice, same
prices, same engine, same costs: once restricted to members as of each
decision date, once with current members applied retroactively. The
per-strategy delta is the survivorship bias, measured. Ships with toy
strategies (equal weight, textbook 12-1 momentum, random picks) and a
random-selection baseline. The toys are toys; bring your own strategy as a
factory returning `select(date) -> list[str]`.

## Why measure it instead of hand-waving at it

Because the number moves. Run the harness over a few strategy families and
the bias varies several-fold, and it is worst for exactly the families that
concentrate in names heading for trouble. A momentum screen and a low-vol
screen sitting on the same survivor-only universe are not lying to you by
the same amount. "We acknowledge survivorship bias" tells you nothing about
whether your particular backtest is off by half a percent or by half its
edge. Running the harness answers the question for the strategy you
actually trade.

## Quickstart

```bash
pip install -e .
```

Measure bias on synthetic data first (no downloads, runs in seconds):

```bash
python examples/survivorship_bias_demo.py
```

Real data. Fetch the bhavcopy archive from NSE (one file per trading day,
about 4,300 files since 2009; the first crawl takes a while at a polite
request rate):

```bash
nsepit crawl --out data/bhavcopy_raw --start 2009-01-01
nsepit parse --raw data/bhavcopy_raw --cache data/bhav_long.pkl
nsepit universe --raw data/bhavcopy_raw --cache data/bhav_long.pkl --out data/universe_mask.csv
```

Reconstruct NIFTY 50 point-in-time membership (from Wikipedia's constituent
and changes tables, or from your own saved CSVs with `--constituents` and
`--changes`):

```bash
nsepit membership --out-dir data/membership
```

Then, in Python:

```python
import pandas as pd
from nsepit import measure_bias, momentum_topk, equal_weight, format_report

membership = pd.read_csv("data/membership/membership_monthend.csv",
                         index_col=0, parse_dates=True)
# prices: your own date x symbol close frame for the member symbols
report = measure_bias(prices, membership,
                      {"EW": equal_weight(), "MOM": momentum_topk(k=10)},
                      eval_start="2012-01-01")
print(format_report(report))
```

`pip install -e .[test]` and `pytest` runs the test suite. Every test runs
on synthetic fixtures: fabricated symbols, fabricated prices, planted
defects. No network, no market data.

## Where the data comes from, and what you may do with it

This package ships no market data, and that is deliberate.

* **Bhavcopy files** are downloaded by your machine directly from NSE's own
  archive endpoints. NSE's [terms of use](https://www.nseindia.com/static/nse-terms-of-use)
  and [data policy](https://www.nseindia.com/static/market-data/nse-data-policy)
  restrict reproduction and redistribution of its data; licensed
  redistribution goes through NSE Data & Analytics. I could not find a
  plain-language yes for re-sharing downloaded bhavcopy files, so assume no:
  keep them on your disk, don't commit them, don't republish them. Read the
  current terms yourself; they change, and this README does not track them.
* **Index constituent and change tables** come from Wikipedia (CC BY-SA,
  facts about a public index). Wikipedia's page layout drifts; when the
  fetcher breaks, save the two tables as CSVs and use the offline path.

## What it deliberately does not do

* No strategies beyond the toys. Nothing in here is a signal. The point is
  the universe and the measurement.
* No dividends and no total-return series. Price-only. If your holding
  periods are long, the gap matters and you should know it is there.
* No fundamentals, no intraday, no derivatives.
* No automatic exclusion of flagged names. The corporate-action scans
  produce review lists for a human. A heuristic that cannot tell a 1:2
  bonus from a 50% disaster does not get to act alone, and there is a
  pharma company in the historical record that makes this point vividly.
* No guarantee the snapper catches everything. There is a ground-truth
  harness: point it at names with known-correct adjusted series and it
  refuses the build when the snapper fails to recover their real events, or
  invents events on crash days. A real disaster that gaps exactly like a
  clean ratio on both legs will still fool it; the harness measures that
  failure rate, it does not abolish it.

## License

MIT.
