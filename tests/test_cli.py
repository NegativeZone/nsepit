import datetime as dt

import numpy as np
import pandas as pd
import pytest

from nsepit.cli import main
from conftest import write_old_zip


@pytest.fixture
def market_csvs(tmp_path, market):
    px = tmp_path / "closes.csv"
    mask = tmp_path / "mask.csv"
    market["prices"].to_csv(px)
    market["membership"].to_csv(mask)
    return str(px), str(mask)


def test_bias_command_prints_deltas(market_csvs, capsys):
    px, mask = market_csvs
    rc = main(["bias", "--prices", px, "--membership", mask,
               "--eval-start", "2019-07-31", "--k", "2", "--baseline", "3"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "bias" in out and "Equal weight" in out and "baseline" in out


def test_bias_command_refuses_mask_with_blank_cells(market_csvs, tmp_path):
    px, mask = market_csvs
    bad = tmp_path / "bad_mask.csv"
    with open(mask) as f:
        text = f.read().replace("True", "", 1)      # blank out one cell
    bad.write_text(text)
    rc = main(["bias", "--prices", px, "--membership", str(bad),
               "--eval-start", "2019-07-31", "--k", "2"])
    assert rc == 2


def test_prices_command_writes_panel_and_events(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    for i, day in enumerate([1, 2, 3]):
        write_old_zip(raw, dt.date(2015, 6, day), [
            ("ALPHA", "EQ", 100 + i, 101 + i, 99 + i, 100 + i, 100,
             1000, 100000, "INE0TEST0001")])
    out = tmp_path / "closes.csv"
    rc = main(["prices", "--raw", str(raw), "--cache", str(tmp_path / "c.pkl"),
               "--out", str(out)])
    assert rc == 0
    panel = pd.read_csv(out, index_col=0, parse_dates=True)
    assert list(panel.columns) == ["ALPHA"] and len(panel) == 3
    assert (tmp_path / "closes.csv.events.csv").exists()


def test_verify_exit_codes(tmp_path):
    cal = pd.bdate_range("2021-01-01", periods=50)
    clean = pd.DataFrame({"Open": 100.0, "High": 101.0, "Low": 99.0,
                          "Close": 100.0, "Volume": 1000}, index=cal)
    clean.to_csv(tmp_path / "CLEANCO.csv", index_label="Date")
    assert main(["verify", "--dir", str(tmp_path)]) == 0

    bad = pd.concat([clean, clean.iloc[[10]]]).sort_index()   # duplicate date
    bad.to_csv(tmp_path / "BADCO.csv", index_label="Date")
    assert main(["verify", "--dir", str(tmp_path)]) == 1


def test_membership_refuses_unmapped_names(tmp_path):
    # synthetic index whose ex-members are not in the NIFTY name map:
    # the build must refuse (exit 2) rather than emit partial output
    pd.DataFrame({"Company": ["A Corp", "B Corp", "C Corp"],
                  "Symbol": ["AAA", "BBB", "CCC"]}).to_csv(
        tmp_path / "cons.csv", index=False)
    pd.DataFrame({"excluded": ["D Corp"], "included": ["C Corp"],
                  "date": ["26 June 2020"], "reason": ["review"],
                  "ref": [""]}).to_csv(tmp_path / "chg.csv", index=False)
    rc = main(["membership", "--out-dir", str(tmp_path / "out"),
               "--constituents", str(tmp_path / "cons.csv"),
               "--changes", str(tmp_path / "chg.csv"),
               "--start", "2019-06-30", "--end", "2021-06-30",
               "--index-size", "3"])
    assert rc == 2
