"""Data access: published anomaly portfolios and observed factors.

* Anomaly returns: Chen & Zimmermann (2022) Open Source Asset Pricing
  release, via the ``openassetpricing`` package. We use the long-short
  ("LS") portfolio of each predictor as implemented in its original paper
  ("op"), monthly, in percent.
* Observed factors: Fama-French five factors (2x3) and the momentum factor
  from Kenneth French's data library, monthly, in percent.

Both are cached under ``data/`` (git-ignored) on first use.
"""

from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"

FRENCH_BASE = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
FRENCH_FILES = {
    "ff5": "F-F_Research_Data_5_Factors_2x3_CSV.zip",
    "mom": "F-F_Momentum_Factor_CSV.zip",
}


def _to_period(dates) -> pd.PeriodIndex:
    return pd.PeriodIndex(pd.to_datetime(dates), freq="M")


def parse_french_monthly(text: str) -> pd.DataFrame:
    """Parse the first (monthly) block of a Ken French CSV file."""
    lines = text.splitlines()
    header = None
    rows = []
    for line in lines:
        cells = [c.strip() for c in line.split(",")]
        if header is None:
            if len(cells) > 1 and cells[0] == "" and any(cells[1:]):
                header = cells[1:]
            continue
        if len(cells[0]) == 6 and cells[0].isdigit():
            rows.append(cells)
        elif rows:  # first non-monthly line after data -> end of block
            break
    if header is None or not rows:
        raise ValueError("could not find a monthly block in the French file")
    df = pd.DataFrame([r[1 : len(header) + 1] for r in rows], columns=header, dtype=float)
    df.index = pd.PeriodIndex([pd.Period(f"{r[0][:4]}-{r[0][4:]}", freq="M") for r in rows], name="month")
    return df


def _download(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "zoofdr-research-client"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return resp.read()


def load_french_factors(refresh: bool = False) -> pd.DataFrame:
    """Monthly Mkt-RF, SMB, HML, RMW, CMA, RF and Mom (percent)."""
    cache = DATA_DIR / "french_factors.csv"
    if cache.exists() and not refresh:
        df = pd.read_csv(cache, index_col=0)
        df.index = pd.PeriodIndex(df.index, freq="M", name="month")
        return df
    frames = []
    for name in ("ff5", "mom"):
        raw = _download(FRENCH_BASE + FRENCH_FILES[name])
        with zipfile.ZipFile(io.BytesIO(raw)) as zf:
            text = zf.read(zf.namelist()[0]).decode("latin-1")
        frames.append(parse_french_monthly(text))
    df = frames[0].join(frames[1], how="inner")
    df.columns = [c.strip() for c in df.columns]
    DATA_DIR.mkdir(exist_ok=True)
    df.to_csv(cache)
    return df


def load_anomalies(refresh: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Wide monthly long-short returns (months x signals) and signal documentation."""
    wide_cache = DATA_DIR / "oap_ls_wide.csv"
    doc_cache = DATA_DIR / "oap_signal_doc.csv"
    if wide_cache.exists() and doc_cache.exists() and not refresh:
        wide = pd.read_csv(wide_cache, index_col=0)
        wide.index = pd.PeriodIndex(wide.index, freq="M", name="month")
        return wide, pd.read_csv(doc_cache)

    import openassetpricing as oap  # imported lazily: only needed to refresh

    o = oap.OpenAP()
    port = o.dl_port("op", "pandas")
    ls = port[port["port"] == "LS"].copy()
    ls["month"] = _to_period(ls["date"])
    wide = ls.pivot_table(index="month", columns="signalname", values="ret", aggfunc="last").sort_index()
    doc = o.dl_signal_doc("pandas")
    DATA_DIR.mkdir(exist_ok=True)
    wide.to_csv(wide_cache)
    doc.to_csv(doc_cache, index=False)
    return wide, doc


def balanced_panel(wide: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    """Signals observed in every month of ``[start, end]``."""
    sub = wide.loc[pd.Period(start, "M") : pd.Period(end, "M")]
    keep = sub.columns[sub.notna().all()]
    return sub[keep]


def aligned(wide: pd.DataFrame, factors: pd.DataFrame, cols: list[str]) -> tuple[np.ndarray, np.ndarray, pd.Index]:
    """Inner-join anomaly returns with selected factor columns."""
    idx = wide.index.intersection(factors.index)
    return wide.loc[idx].to_numpy(), factors.loc[idx, cols].to_numpy(), idx
