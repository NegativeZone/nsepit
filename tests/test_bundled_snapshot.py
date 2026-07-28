"""The one test that runs on real (public, factual) data: the bundled
NIFTY 50 constituent/changes snapshot must satisfy every invariant and all
twenty spot checks. No prices, no market data, no network."""
import pandas as pd
import pytest

from nsepit import membership as ms


def test_bundled_snapshot_passes_all_invariants_and_spot_checks():
    cons, chg = ms.load_bundled_tables()
    res = ms.build_membership(cons, chg, start="2009-09-30",
                              end=ms.BUNDLED_SNAPSHOT_END, index_size=50,
                              spot_checks=ms.NIFTY50_SPOT_CHECKS)
    mask = res.monthend_mask
    assert (mask.sum(axis=1) == 50).all()
    assert len(ms.NIFTY50_SPOT_CHECKS) == 20
    # and the checks really gate the build rather than being accepted:
    # invert any one of them and the same tables must be refused
    d, name, expect = ms.NIFTY50_SPOT_CHECKS[0]
    with pytest.raises(ms.InvariantError, match="spot checks failed"):
        ms.build_membership(cons, chg, start="2009-09-30",
                            end=ms.BUNDLED_SNAPSHOT_END, index_size=50,
                            spot_checks=[(d, name, not expect)])
    # a few well-known spells surface as symbols
    assert bool(mask.loc[pd.Timestamp("2012-06-29"):"2012-07-01", "RANBAXY"].any())
    assert not mask["RANBAXY"].iloc[-1]
    assert mask["HDFC"].any() and not mask["HDFC"].iloc[-1]


def test_cli_refuses_reconstruction_past_snapshot(tmp_path):
    from nsepit.cli import main
    rc = main(["membership", "--out-dir", str(tmp_path),
               "--end", "2030-01-31"])
    assert rc == 2
    # non-ISO spellings must not sneak past the guard (dates are compared
    # parsed, not as strings)
    rc = main(["membership", "--out-dir", str(tmp_path),
               "--end", "15 August 2026"])
    assert rc == 2
    # and a valid in-range non-padded date must not be falsely refused
    rc = main(["membership", "--out-dir", str(tmp_path),
               "--end", "2026-1-15"])
    assert rc == 0
    rc = main(["membership", "--out-dir", str(tmp_path),
               "--end", "not a date"])
    assert rc == 2


def test_cli_refuses_lone_constituents_flag(tmp_path):
    from nsepit.cli import main
    rc = main(["membership", "--out-dir", str(tmp_path),
               "--constituents", "whatever.csv"])
    assert rc == 2


def test_cli_membership_bundled_default(tmp_path):
    from nsepit.cli import main
    rc = main(["membership", "--out-dir", str(tmp_path)])
    assert rc == 0
    mask = pd.read_csv(tmp_path / "membership_monthend.csv", index_col=0)
    assert mask.shape[0] > 200 and int(mask.iloc[0].sum()) == 50
