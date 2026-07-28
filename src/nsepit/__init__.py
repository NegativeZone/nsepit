"""nsepit: point-in-time NSE universes, and survivorship bias you can measure.

Three layers:

* data: :mod:`nsepit.bhavcopy` (download/parse NSE daily settlement files),
  :mod:`nsepit.membership` (point-in-time index membership reconstruction),
  :mod:`nsepit.universe` (liquidity-ranked survivorship-free universe);
* checks: :mod:`nsepit.integrity` (build-refusing invariants, cross-source
  checks, corporate-action heuristics);
* measurement: :mod:`nsepit.bias` (run a strategy on point-in-time vs
  retroactive membership; the delta is the survivorship bias), with toy
  strategies in :mod:`nsepit.strategies` and the small engine in
  :mod:`nsepit.engine`.
"""
from .bhavcopy import build_long, download, parse_file
from .bias import daily_eligibility, format_report, measure_bias, random_baseline
from .engine import run_portfolio
from .integrity import (IntegrityError, check_directory, check_frame,
                        ground_truth_test, scan_calm_index_moves, snap_series,
                        trimmed_correlation)
from .membership import (ALIASES, BUNDLED_SNAPSHOT_END, NAME2SYM,
                         NIFTY50_SPOT_CHECKS, InvariantError, MembershipResult,
                         build_membership, fetch_wikipedia_tables,
                         load_bundled_tables, load_tables, membership_at)
from .prices import closes_from_long, volumes_from_long
from .strategies import equal_weight, momentum_topk, random_topk
from .universe import liquidity_universe, universe_summary

__version__ = "0.1.0"

# Also the re-export marker: without it every import above reads as an
# unused import to linters, and `from nsepit import *` leaks the submodules.
__all__ = [
    "ALIASES", "BUNDLED_SNAPSHOT_END", "NAME2SYM", "NIFTY50_SPOT_CHECKS",
    "IntegrityError", "InvariantError", "MembershipResult",
    "build_long", "build_membership", "check_directory", "check_frame",
    "closes_from_long", "daily_eligibility", "download", "equal_weight",
    "fetch_wikipedia_tables", "format_report", "ground_truth_test",
    "liquidity_universe", "load_bundled_tables", "load_tables",
    "measure_bias", "membership_at", "momentum_topk", "parse_file",
    "random_baseline", "random_topk", "run_portfolio", "scan_calm_index_moves",
    "snap_series", "trimmed_correlation", "universe_summary",
    "volumes_from_long",
]
