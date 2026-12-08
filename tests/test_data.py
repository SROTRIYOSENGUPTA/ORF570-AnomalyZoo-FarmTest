import pandas as pd

from zoofdr.data import balanced_panel, parse_french_monthly

SAMPLE = """This file was created using the 202509 CRSP database.

,Mkt-RF,SMB,HML
196307,   -0.39,   -0.48,   -0.84
196308,    5.08,   -0.80,    1.72

  Annual Factors: January-December
,Mkt-RF,SMB,HML
1964,   10.0,   1.0,   2.0
"""


def test_parse_french_monthly_stops_at_annual_block():
    df = parse_french_monthly(SAMPLE)
    assert list(df.columns) == ["Mkt-RF", "SMB", "HML"]
    assert len(df) == 2
    assert df.index[0] == pd.Period("1963-07", "M")
    assert df.loc[pd.Period("1963-08", "M"), "Mkt-RF"] == 5.08


def test_balanced_panel_drops_incomplete_columns():
    idx = pd.period_range("2000-01", periods=4, freq="M")
    wide = pd.DataFrame({"a": [1, 2, 3, 4], "b": [None, 2, 3, 4], "c": [1, 2, None, 4]}, index=idx, dtype=float)
    assert list(balanced_panel(wide, "2000-02", "2000-04").columns) == ["a", "b"]
