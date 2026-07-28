import pandas as pd
import pytest

from nsepit import membership as ms

# Synthetic 3-name index. Timeline (forward):
#   2019:        {Old Corp, B Corp, D Corp}
#   2020-06-26:  D Corp out, A Corp in   -> {Old Corp, B Corp, A Corp}
#   2021-06-25:  Old Corp out, C Corp in -> {A Corp, B Corp, C Corp}  (current)
CONS = pd.DataFrame({"Company": ["A Corp", "B Corp", "C Corp"],
                     "Symbol": ["AAA", "BBB", "CCC"]})
# The second change names the exiting company by its OLD name, which the
# alias table must resolve before any set arithmetic.
CHG = pd.DataFrame({
    "excluded": ["D Corp", "Ancient Corp"],
    "included": ["A Corp", "C Corp"],
    "date": ["26 June 2020", "25 June 2021"],
    "reason": ["periodic review", "periodic review"],
    "ref": ["", ""],
})
ALIASES = {"Ancient Corp": "Old Corp"}
NAME2SYM = {"Old Corp": "OLDC", "D Corp": "DDD"}
KW = dict(start="2019-06-30", end="2022-06-30", index_size=3,
          name2sym=NAME2SYM, aliases=ALIASES)


def test_walkback_and_mask():
    res = ms.build_membership(CONS, CHG, **KW)
    mask = res.monthend_mask
    assert sorted(mask.columns) == ["AAA", "BBB", "CCC", "DDD", "OLDC"]
    d = pd.Timestamp("2019-12-31")
    assert set(mask.columns[mask.loc[d]]) == {"BBB", "OLDC", "DDD"}
    d = pd.Timestamp("2020-12-31")
    assert set(mask.columns[mask.loc[d]]) == {"AAA", "BBB", "OLDC"}
    d = pd.Timestamp("2022-06-30")
    assert set(mask.columns[mask.loc[d]]) == {"AAA", "BBB", "CCC"}
    assert (mask.sum(axis=1) == 3).all()


def test_spells():
    res = ms.build_membership(CONS, CHG, **KW)
    sp = res.spells.set_index("symbol")
    assert sp.loc["OLDC", "gone_by"] == pd.Timestamp("2021-06-30").date()
    assert sp.loc["AAA", "first_monthend"] == pd.Timestamp("2020-06-30").date()
    assert sp.loc["BBB", "gone_by"] is None or pd.isna(sp.loc["BBB", "gone_by"])


def test_spot_checks_pass_and_fail():
    checks = [("2019-12-31", "Old Corp", True),
              ("2019-12-31", "A Corp", False),
              ("2022-06-30", "Ancient Corp", False)]   # alias resolves, exited
    res = ms.build_membership(CONS, CHG, spot_checks=checks, **KW)
    # the checks were evaluated against the emitted mask, not just accepted
    for d, name, expect in checks:
        sym = res.name2sym[ms.normalize(name, ALIASES)]
        assert bool(res.monthend_mask.loc[pd.Timestamp(d), sym]) == expect

    with pytest.raises(ms.InvariantError, match="spot checks failed"):
        ms.build_membership(CONS, CHG,
                            spot_checks=[("2019-12-31", "A Corp", True)], **KW)


def test_wrong_index_size_refused():
    kw = dict(KW, index_size=4)
    with pytest.raises(ms.InvariantError):
        ms.build_membership(CONS, CHG, **kw)


def test_unmapped_name_refused():
    kw = dict(KW, name2sym={"Old Corp": "OLDC"})   # D Corp missing
    with pytest.raises(ms.InvariantError, match="unmapped"):
        ms.build_membership(CONS, CHG, **kw)


def test_symbol_collision_refused():
    # two distinct member names mapping to one symbol in the same set must
    # refuse, not silently shrink the mask
    kw = dict(KW, name2sym={"Old Corp": "OLDC", "D Corp": "BBB"})
    with pytest.raises(ms.InvariantError, match="collision"):
        ms.build_membership(CONS, CHG, **kw)


def test_changes_without_date_column_refused():
    chg = pd.DataFrame({"Removed": ["D Corp"], "Added": ["A Corp"],
                        "Reason": ["review"]})
    with pytest.raises(ms.InvariantError, match="no date column"):
        ms._pick_tables([CONS, chg])


def test_ambiguous_date_format_refused():
    # a lenient parser would silently mis-date this and move a membership
    # boundary without tripping the count invariant
    chg = CHG.copy()
    chg.loc[0, "date"] = "01/02/2021"
    with pytest.raises(ms.InvariantError, match="unparseable"):
        ms.build_membership(CONS, chg, **KW)


def test_unparseable_date_refused():
    chg = CHG.copy()
    chg.loc[0, "date"] = "sometime in 2020"
    with pytest.raises(ms.InvariantError, match="unparseable"):
        ms.build_membership(CONS, chg, **KW)


def test_changes_missing_column_refused():
    # no positional guessing: a frame without the canonical columns must
    # refuse, not silently read the wrong column as the exit name
    chg = CHG.rename(columns={"excluded": "out"})
    with pytest.raises(ms.InvariantError, match="missing column"):
        ms.build_membership(CONS, chg, **KW)


def test_pick_tables_tolerates_header_variants():
    cons = pd.DataFrame({"Company name": ["A Corp"], "Symbol": ["AAA"],
                         "Sector": ["x"]})
    chg = pd.DataFrame({"Removed": ["D Corp"], "Added": ["A Corp"],
                        "Date of change": ["26 June 2020"], "Reason": ["review"]})
    got_cons, got_chg = ms._pick_tables([pd.DataFrame({"junk": [1]}), cons, chg])
    assert list(got_cons.columns) == ["Company", "Symbol"]
    assert set(got_chg.columns) >= {"excluded", "included", "date"}
    assert got_chg.loc[0, "excluded"] == "D Corp"


def test_footnote_markers_stripped():
    assert ms.normalize("Vedanta[12]", {}) == "Vedanta"
    assert ms.normalize("Sesa Goa") == "Vedanta"
