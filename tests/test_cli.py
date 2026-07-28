import numpy as np
import pandas as pd

from nsepit.cli import main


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
