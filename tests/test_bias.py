import pandas as pd
import pytest

from nsepit.bias import daily_eligibility, format_report, measure_bias, random_baseline
from nsepit.strategies import equal_weight, momentum_topk, random_topk

EVAL = "2019-07-31"


def test_eligibility_masks(market):
    elig_pit, elig_retro = daily_eligibility(
        market["prices"], market["membership"], volumes=market["volumes"])
    d = pd.Timestamp("2020-06-30")
    # point-in-time: the soon-to-die member is eligible while it is a member
    assert elig_pit.loc[d, "LOSER"]
    assert not elig_pit.loc[d, "NEWCO"]      # listed 2019, not a member yet
    # retroactive: current members projected back, the dead name never exists
    assert not elig_retro.loc[d, "LOSER"]
    assert not elig_retro.loc[:, "LOSER"].any()
    # never-member survivor is in neither universe
    assert not elig_pit["DUD"].any() and not elig_retro["DUD"].any()
    # after delisting the dead name drops out of pit too
    assert not elig_pit.loc[pd.Timestamp("2021-12-31"):, "LOSER"].any()


def test_equal_weight_bias_sign(market):
    report = measure_bias(market["prices"], market["membership"],
                          {"EW": equal_weight()}, eval_start=EVAL,
                          volumes=market["volumes"])
    r = report.loc["EW"]
    # the retro universe never held the collapsing member, so it flatters
    assert r["CAGR_bias"] < -0.005
    assert r["CAGR_retro"] > r["CAGR_pit"]


def test_report_shape_and_determinism(market):
    strats = {"EW": equal_weight(), "MOM": momentum_topk(k=2),
              "RAND": random_topk(k=2, seed=7)}
    a = measure_bias(market["prices"], market["membership"], strats,
                     eval_start=EVAL, volumes=market["volumes"])
    b = measure_bias(market["prices"], market["membership"], strats,
                     eval_start=EVAL, volumes=market["volumes"])
    pd.testing.assert_frame_equal(a, b)
    for col in ["CAGR_pit", "CAGR_retro", "CAGR_bias", "Sharpe_bias", "MaxDD_pit"]:
        assert col in a.columns
    assert format_report(a).count("\n") == 2


def test_curves_returned(market):
    report, curves = measure_bias(market["prices"], market["membership"],
                                  {"EW": equal_weight()}, eval_start=EVAL,
                                  volumes=market["volumes"], return_curves=True)
    assert set(curves) == {("EW", "pit"), ("EW", "retro")}
    assert (curves[("EW", "pit")] > 0).all()


def test_random_baseline(market):
    df = random_baseline(market["prices"], market["membership"],
                         eval_start=EVAL, k=2, n_seeds=3)
    assert list(df.columns) == ["seed", "CAGR", "Sharpe", "MaxDD"]
    assert len(df) == 3


def test_min_obs_and_volume_gates():
    cal = pd.bdate_range("2020-01-01", periods=400)
    prices = pd.DataFrame({"AAA": 100.0, "BBB": 100.0}, index=cal)
    volumes = pd.DataFrame(1000.0, index=cal, columns=["AAA", "BBB"])
    volumes.loc[cal[300]:cal[320], "BBB"] = 0.0     # three weeks of no prints
    mask = pd.DataFrame(True, columns=["AAA", "BBB"],
                        index=pd.date_range(cal[0], cal[-1], freq="ME"))
    elig, _ = daily_eligibility(prices, mask, volumes=volumes, min_obs=252)
    # the 252-observation warm-up flips exactly at the 252nd observed day
    assert not elig.iloc[250]["AAA"] and elig.iloc[251]["AAA"]
    # a member with price prints but zero volume goes stale once the whole
    # traded window is dry, and comes back when prints resume
    assert not elig.loc[cal[310], "BBB"]
    assert elig.loc[cal[330], "BBB"]


def test_misaligned_volumes_warn_instead_of_silently_zeroing():
    cal = pd.bdate_range("2020-01-01", periods=300)
    prices = pd.DataFrame({"AAA": 100.0, "BBB": 100.0}, index=cal)
    volumes = pd.DataFrame({"AAA": 1000.0}, index=cal)    # BBB missing
    mask = pd.DataFrame(True, columns=["AAA", "BBB"],
                        index=pd.date_range(cal[0], cal[-1], freq="ME"))
    with pytest.warns(UserWarning, match="volumes not aligned"):
        daily_eligibility(prices, mask, volumes=volumes)


def test_random_topk_draw_depends_only_on_seed_and_date(market):
    elig_pit, _ = daily_eligibility(market["prices"], market["membership"],
                                    volumes=market["volumes"])
    d1, d2 = elig_pit.index[300], elig_pit.index[400]
    fresh = random_topk(k=2, seed=3)(market["prices"], elig_pit)
    expected = fresh(d2)
    replayed = random_topk(k=2, seed=3)(market["prices"], elig_pit)
    replayed(d1)                 # an extra earlier draw must not change d2
    assert replayed(d2) == expected


def test_membership_symbol_missing_from_prices_warns(market):
    mask = market["membership"].copy()
    mask["GHOST"] = False
    with pytest.warns(UserWarning, match="GHOST"):
        daily_eligibility(market["prices"], mask)
