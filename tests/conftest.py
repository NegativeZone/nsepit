"""Shared synthetic fixtures. Every symbol, price, and ISIN here is
fabricated; no real market data enters the test suite."""
import io
import os
import zipfile

import numpy as np
import pandas as pd
import pytest

OLD_HEADER = ("SYMBOL,SERIES,OPEN,HIGH,LOW,CLOSE,LAST,PREVCLOSE,"
              "TOTTRDQTY,TOTTRDVAL,TIMESTAMP,TOTALTRADES,ISIN,")

NEW_HEADER = ("TradDt,BizDt,Sgmt,Src,FinInstrmTp,FinInstrmId,ISIN,TckrSymb,"
              "SctySrs,XpryDt,FininstrmActlXpryDt,StrkPric,OptnTp,FinInstrmNm,"
              "OpnPric,HghPric,LwPric,ClsPric,LastPric,PrvsClsgPric,"
              "UndrlygPric,SttlmPric,OpnIntrst,ChngInOpnIntrst,TtlTradgVol,"
              "TtlTrfVal,TtlNbOfTxsExctd,SsnId,NewBrdLotQty,Rmks,Rsvd1,Rsvd2,"
              "Rsvd3,Rsvd4")


def write_old_zip(directory, date, rows):
    """rows: list of (sym, series, o, h, l, c, prevclose, qty, val, isin)."""
    mmm = date.strftime("%b").upper()
    fn = f"cm{date:%d}{mmm}{date:%Y}bhav.csv.zip"
    ts = f"{date:%d}-{mmm}-{date:%Y}"
    lines = [OLD_HEADER]
    for (sym, series, o, h, low, c, pc, qty, val, isin) in rows:
        lines.append(f"{sym},{series},{o},{h},{low},{c},{c},{pc},{qty},{val},"
                     f"{ts},100,{isin},")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(fn.replace(".zip", ""), "\n".join(lines) + "\n")
    path = os.path.join(directory, fn)
    with open(path, "wb") as f:
        f.write(buf.getvalue())
    return path


def write_new_zip(directory, date, rows):
    """rows: list of (sym, series, instrtype, o, h, l, c, prevclose, qty, val, isin)."""
    fn = f"BhavCopy_NSE_CM_0_0_0_{date:%Y%m%d}_F_0000.csv.zip"
    d8 = f"{date:%Y-%m-%d}"
    lines = [NEW_HEADER]
    for (sym, series, tp, o, h, low, c, pc, qty, val, isin) in rows:
        lines.append(f"{d8},{d8},CM,NSE,{tp},1,{isin},{sym},{series},,,,,"
                     f"{sym} LTD,{o},{h},{low},{c},{c},{pc},,,,,{qty},{val},"
                     f"100,F1,1,,,,,")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(fn.replace(".zip", ""), "\n".join(lines) + "\n")
    path = os.path.join(directory, fn)
    with open(path, "wb") as f:
        f.write(buf.getvalue())
    return path


@pytest.fixture
def market():
    """Deterministic synthetic market with one planted delisting.

    Six fabricated symbols. LOSER collapses through 2020-21 and delists
    mid-2021; NEWCO lists in 2019 and replaces it in the index. DUD survives
    but is never a member. Membership is a 4-name index. The survivorship
    story is planted so pit-vs-retro deltas have a known sign.
    """
    cal = pd.bdate_range("2018-01-01", "2023-12-29")
    n = len(cal)
    t = np.arange(n, dtype=float)
    wig = 1 + 0.01 * np.sin(t / 7)

    def path(start, g):
        return start * (1 + g) ** t * wig

    prices = pd.DataFrame(index=cal)
    prices["WINNER"] = path(100, 0.0009)
    prices["STEADY"] = path(100, 0.0003)
    prices["MEH"] = path(100, 0.0001)
    prices["DUD"] = path(100, -0.0002)

    i_collapse = cal.searchsorted(pd.Timestamp("2020-01-01"))
    i_death = cal.searchsorted(pd.Timestamp("2021-07-01"))
    loser = np.full(n, np.nan)
    loser[:i_collapse] = 100 * 1.0004 ** t[:i_collapse]
    k = np.arange(i_death - i_collapse, dtype=float)
    loser[i_collapse:i_death] = loser[i_collapse - 1] * 0.997 ** (k + 1)
    prices["LOSER"] = loser * wig

    i_list = cal.searchsorted(pd.Timestamp("2019-01-02"))
    newco = np.full(n, np.nan)
    newco[i_list:] = 50 * 1.0006 ** np.arange(n - i_list, dtype=float)
    prices["NEWCO"] = newco * wig

    volumes = prices.notna().astype(float) * 1000.0

    mes = pd.date_range("2018-01-31", "2023-12-31", freq="ME")
    switch = pd.Timestamp("2021-06-30")
    members = {}
    for d in mes:
        if d < switch:
            members[d] = ["WINNER", "STEADY", "MEH", "LOSER"]
        else:
            members[d] = ["WINNER", "STEADY", "MEH", "NEWCO"]
    cols = ["WINNER", "STEADY", "MEH", "LOSER", "NEWCO"]
    mask = pd.DataFrame({s: [s in members[d] for d in mes] for s in cols},
                        index=mes)
    return {"prices": prices, "volumes": volumes, "membership": mask}
