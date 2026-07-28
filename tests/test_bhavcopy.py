import datetime as dt
import os

import pandas as pd
import pytest

from nsepit import bhavcopy
from conftest import write_new_zip, write_old_zip


def test_file_date_both_formats():
    assert bhavcopy.file_date("cm01JAN2010bhav.csv.zip") == dt.date(2010, 1, 1)
    assert bhavcopy.file_date(
        "BhavCopy_NSE_CM_0_0_0_20240708_F_0000.csv.zip") == dt.date(2024, 7, 8)
    assert bhavcopy.file_date("notes.txt") is None


def test_paths_for_urls():
    (old_fn, old_url), (new_fn, new_url) = bhavcopy.paths_for(dt.date(2015, 3, 4))
    assert old_fn == "cm04MAR2015bhav.csv.zip"
    assert old_url == ("https://nsearchives.nseindia.com/content/historical/"
                       "EQUITIES/2015/MAR/cm04MAR2015bhav.csv.zip")
    assert new_fn == "BhavCopy_NSE_CM_0_0_0_20150304_F_0000.csv.zip"
    assert new_url == ("https://nsearchives.nseindia.com/content/cm/"
                       "BhavCopy_NSE_CM_0_0_0_20150304_F_0000.csv.zip")


def test_parse_old_format(tmp_path):
    p = write_old_zip(tmp_path, dt.date(2015, 3, 4), [
        ("ALPHA", "EQ", 100, 105, 99, 104, 100, 1000, 104000, "INE0TEST0001"),
        ("BRAVO", "EQ", 50, 51, 49, 50, 50, 2000, 100000, "INE0TEST0002"),
        ("SKIPME", "BE", 10, 11, 9, 10, 10, 500, 5000, "INE0TEST0003"),
    ])
    df = bhavcopy.parse_file(p)
    assert sorted(df["sym"]) == ["ALPHA", "BRAVO"]
    row = df[df["sym"] == "ALPHA"].iloc[0]
    assert row["close"] == 104 and row["val"] == 104000
    assert row["isin"] == "INE0TEST0001"


def test_parse_new_format(tmp_path):
    p = write_new_zip(tmp_path, dt.date(2024, 8, 1), [
        ("ALPHA", "EQ", "STK", 100, 105, 99, 104, 100, 1000, 104000, "INE0TEST0001"),
        ("FAKEETF", "EQ", "ETF", 20, 21, 19, 20, 20, 100, 2000, "INF0TEST0001"),
        ("SKIPME", "BE", "STK", 10, 11, 9, 10, 10, 500, 5000, "INE0TEST0003"),
    ])
    df = bhavcopy.parse_file(p)
    assert list(df["sym"]) == ["ALPHA"]


def test_build_long_and_cache_extension(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    write_old_zip(raw, dt.date(2024, 6, 24), [
        ("ALPHA", "EQ", 100, 105, 99, 104, 100, 1000, 104000, "INE0TEST0001")])
    write_new_zip(raw, dt.date(2024, 7, 8), [
        ("ALPHA", "EQ", "STK", 104, 106, 103, 105, 104, 1100, 115500, "INE0TEST0001")])
    cache = str(tmp_path / "long.pkl")
    big = bhavcopy.build_long(str(raw), cache_path=cache, log=lambda *a: None)
    assert len(big) == 2
    assert big["close"].dtype == "float32"

    write_new_zip(raw, dt.date(2024, 7, 9), [
        ("ALPHA", "EQ", "STK", 105, 107, 104, 106, 105, 1200, 127200, "INE0TEST0001")])
    big2 = bhavcopy.build_long(str(raw), cache_path=cache, log=lambda *a: None)
    assert len(big2) == 3
    assert big2["date"].max() == pd.Timestamp("2024-07-09")
    # unchanged archive: cache returned as-is
    big3 = bhavcopy.build_long(str(raw), cache_path=cache, log=lambda *a: None)
    assert len(big3) == 3


class FakeResponse:
    def __init__(self, status_code, content=b""):
        self.status_code = status_code
        self.content = content


class FakeSession:
    def __init__(self, responses):
        self.responses = responses
        self.calls = []

    def get(self, url, timeout=None):
        self.calls.append(url)
        return self.responses.get(url, FakeResponse(404))


GOOD_ZIP = b"PK\x03\x04" + b"\x00" * 3000


def test_download_ok_holiday_fail_have(tmp_path, monkeypatch):
    monkeypatch.setattr(bhavcopy.time, "sleep", lambda s: None)
    out = str(tmp_path)
    # Mon 2024-06-24 old-format ok; Tue 25 holiday (404 both);
    # Wed 26 server error (fails); Mon 2024-07-08 new-format ok.
    (_, old24), (_, new24) = bhavcopy.paths_for(dt.date(2024, 6, 24))
    (_, old25), (_, new25) = bhavcopy.paths_for(dt.date(2024, 6, 25))
    (_, old26), (_, new26) = bhavcopy.paths_for(dt.date(2024, 6, 26))
    (_, _), (_, new0708) = bhavcopy.paths_for(dt.date(2024, 7, 8))
    session = FakeSession({
        old24: FakeResponse(200, GOOD_ZIP),
        old26: FakeResponse(500), new26: FakeResponse(500),
        new0708: FakeResponse(200, GOOD_ZIP),
    })
    counts = bhavcopy.download(out, dt.date(2024, 6, 24), dt.date(2024, 6, 26),
                               session=session, delay=0, log=lambda *a: None)
    assert counts["ok"] == 1 and counts["holiday"] == 1 and counts["fail"] == 1
    assert counts["failures"] == ["2024-06-26"]

    # UDiFF era goes straight to the new URL, and resumability skips
    # the already-downloaded file
    counts = bhavcopy.download(out, dt.date(2024, 7, 8), dt.date(2024, 7, 8),
                               session=session, delay=0, log=lambda *a: None)
    assert counts["ok"] == 1
    counts = bhavcopy.download(out, dt.date(2024, 7, 8), dt.date(2024, 7, 8),
                               session=session, delay=0, log=lambda *a: None)
    assert counts["have"] == 1
    assert bhavcopy.last_on_disk(out) == dt.date(2024, 7, 8)


def test_download_legacy_404_falls_back_to_udiff_name(tmp_path, monkeypatch):
    # near the cutover a pre-UDIFF_FROM date can exist only under the new
    # name; the 404-then-new-format retry must land the file at the new path
    monkeypatch.setattr(bhavcopy.time, "sleep", lambda s: None)
    d = dt.date(2024, 6, 28)
    (old_fn, old_url), (new_fn, new_url) = bhavcopy.paths_for(d)
    session = FakeSession({new_url: FakeResponse(200, GOOD_ZIP)})   # old 404s
    counts = bhavcopy.download(str(tmp_path), d, d, session=session, delay=0,
                               log=lambda *a: None)
    assert counts["ok"] == 1
    assert os.path.exists(os.path.join(tmp_path, new_fn))
    assert old_url in session.calls and new_url in session.calls


def test_build_long_warns_on_backfilled_hole(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    raw.mkdir()
    write_new_zip(raw, dt.date(2024, 7, 8), [
        ("ALPHA", "EQ", "STK", 104, 106, 103, 105, 104, 1100, 115500, "INE0TEST0001")])
    cache = str(tmp_path / "long.pkl")
    bhavcopy.build_long(str(raw), cache_path=cache, log=lambda *a: None)
    # backfill an older date after the cache exists: forward-only extension
    # cannot pick it up and must say so
    write_new_zip(raw, dt.date(2024, 7, 5), [
        ("ALPHA", "EQ", "STK", 100, 101, 99, 100, 99, 1000, 100000, "INE0TEST0001")])
    with pytest.warns(UserWarning, match="missing from the cache"):
        big = bhavcopy.build_long(str(raw), cache_path=cache, log=lambda *a: None)
    assert len(big) == 1                     # hole really is not merged


def test_download_rejects_non_zip_content(tmp_path, monkeypatch):
    monkeypatch.setattr(bhavcopy.time, "sleep", lambda s: None)
    d = dt.date(2024, 7, 10)
    (_, _), (_, new_url) = bhavcopy.paths_for(d)
    session = FakeSession({new_url: FakeResponse(200, b"<html>blocked</html>")})
    counts = bhavcopy.download(str(tmp_path), d, d, session=session, delay=0,
                               log=lambda *a: None)
    assert counts["fail"] == 1
    assert os.listdir(tmp_path) == []


def test_download_empty_dir_needs_start(tmp_path):
    with pytest.raises(ValueError):
        bhavcopy.download(str(tmp_path))
