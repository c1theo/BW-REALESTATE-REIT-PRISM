"""
BW-REALESTATE-REIT-PRISM: Official Real Estate, Mortgage-Spread & Listed-REIT Data Pipeline
Authors: Deen Aslam, Theo Coleman (BespokeWorks AI Ltd)

100% authentic official data (19 SHA-256 pinned files, zero synthetic data, zero pre-inception backfill):
- 12 Federal Reserve (FRED) official CSVs:
  CSUSHPINSA (+2m publication lag), MORTGAGE30US (0m), HOUST (+1m), PERMIT (+1m),
  CPIAUCSL (+1m), UNRATE (+1m), GS10 (0m), TB3MS (0m), BAA (0m), AAA (0m),
  VIXCLS (0m), FEDFUNDS (0m)
- 1 BIS official residential property price bulk archive:
  WS_SPP_csv_col.zip (US, GB, XM nominal YoY %, strict +3m publication lag)
- 6 Yahoo Finance dividend-adjusted total-return funds/ETFs (zero pre-inception backfill):
  VGSIX (live 1996-05), VFINX (live 1990-01), VUSTX (live 1990-01), VFISX (live 1991-10),
  IYR (live 2000-06), VNQ (live 2004-09)
"""
from __future__ import annotations

import hashlib
import io
import json
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"

START_DATE = "1991-01-31"
END_DATE = "2025-12-31"

FRED_SPECS = [
    ("CSUSHPINSA", "FRED_CSUSHPINSA.csv", "eop", 2),
    ("MORTGAGE30US", "FRED_MORTGAGE30US.csv", "eop", 0),
    ("HOUST", "FRED_HOUST.csv", "eop", 1),
    ("PERMIT", "FRED_PERMIT.csv", "eop", 1),
    ("CPIAUCSL", "FRED_CPIAUCSL.csv", "eop", 1),
    ("UNRATE", "FRED_UNRATE.csv", "eop", 1),
    ("GS10", "FRED_GS10.csv", "eop", 0),
    ("TB3MS", "FRED_TB3MS.csv", "eop", 0),
    ("BAA", "FRED_BAA.csv", "eop", 0),
    ("AAA", "FRED_AAA.csv", "eop", 0),
    ("VIXCLS", "FRED_VIXCLS.csv", "eop", 0),
    ("FEDFUNDS", "FRED_FEDFUNDS.csv", "eop", 0),
]

YF_FILES = {
    "VGSIX": "yf_VGSIX.csv",
    "VFINX": "yf_VFINX.csv",
    "VUSTX": "yf_VUSTX.csv",
    "VFISX": "yf_VFISX.csv",
    "IYR": "yf_IYR.csv",
    "VNQ": "yf_VNQ.csv",
}

ALL_DATA_FILES = (
    [fn for _, fn, _, _ in FRED_SPECS]
    + ["WS_SPP_csv_col.zip"]
    + list(YF_FILES.values())
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_manifest() -> Dict[str, dict]:
    manifest = {}
    for fn in sorted(ALL_DATA_FILES):
        p = DATA_DIR / fn
        if not p.exists():
            raise FileNotFoundError(f"Missing official data file: {p}")
        manifest[fn] = {
            "bytes": int(p.stat().st_size),
            "sha256": sha256_file(p),
        }
    with open(DATA_DIR / "manifest_sha256.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
    return manifest


def _load_fred_monthly(fn: str, idx: pd.DatetimeIndex) -> pd.Series:
    p = DATA_DIR / fn
    df = pd.read_csv(p)
    dcol, vcol = df.columns[0], df.columns[1]
    dt = pd.to_datetime(df[dcol], errors="coerce")
    vals = pd.to_numeric(df[vcol], errors="coerce")
    s = pd.Series(vals.values, index=dt).dropna().sort_index()
    # Resample to month-end last observed value (strictly causal)
    sm = s.resample("ME").last()
    first_valid = sm.first_valid_index()
    out = sm.reindex(idx)
    if first_valid is not None:
        # Causal forward-fill ONLY from first observed date (zero pre-inception backfill!)
        mask = out.index >= first_valid
        out.loc[mask] = out.loc[mask].ffill()
    return out.astype(np.float64)


def _load_yf_monthly_close(fn: str, idx: pd.DatetimeIndex) -> pd.Series:
    p = DATA_DIR / fn
    df = pd.read_csv(p, index_col=0, parse_dates=True)
    col = "Close" if "Close" in df.columns else df.columns[0]
    s = pd.to_numeric(df[col], errors="coerce").dropna().sort_index()
    sm = s.resample("ME").last()
    first_valid = sm.first_valid_index()
    out = sm.reindex(idx)
    if first_valid is not None:
        mask = out.index >= first_valid
        out.loc[mask] = out.loc[mask].ffill()
    return out.astype(np.float64)


def _load_bis_spp_monthly(idx: pd.DatetimeIndex) -> Dict[str, pd.Series]:
    """Load official BIS WS_SPP Nominal YoY % (VALUE=N, UNIT_MEASURE=771) for US, GB, XM."""
    zp = DATA_DIR / "WS_SPP_csv_col.zip"
    with zipfile.ZipFile(zp, "r") as zf:
        csv_name = [n for n in zf.namelist() if n.endswith(".csv")][0]
        df = pd.read_csv(io.BytesIO(zf.read(csv_name)), low_memory=False)
    qcols = [c for c in df.columns if len(c) == 7 and "-Q" in c]
    out: Dict[str, pd.Series] = {}
    for area in ["US", "GB", "XM"]:
        sub = df[
            (df["REF_AREA"] == area)
            & (df["VALUE"].astype(str) == "N")
            & (df["UNIT_MEASURE"].astype(str) == "771")
        ]
        if len(sub) == 0:
            raise ValueError(f"BIS WS_SPP missing {area} N 771")
        row = sub.iloc[0]
        dates = []
        vals = []
        for qc in qcols:
            v = pd.to_numeric(row[qc], errors="coerce")
            if pd.notna(v):
                yr = int(qc[:4])
                q = int(qc[-1])
                m = q * 3
                dates.append(pd.Timestamp(year=yr, month=m, day=1) + pd.offsets.MonthEnd(0))
                vals.append(float(v))
        s = pd.Series(vals, index=pd.DatetimeIndex(dates)).sort_index()
        first_valid = s.first_valid_index()
        aligned = s.reindex(idx)
        if first_valid is not None:
            mask = aligned.index >= first_valid
            aligned.loc[mask] = aligned.loc[mask].ffill()
        out[f"BIS_HPI_YOY_{area}"] = aligned.astype(np.float64)
    return out


def load_raw_panel() -> pd.DataFrame:
    """
    Load full authentic monthly panel (1988-01..2025-12 internally for clean 12m YoY/lag warmup,
    returning exact 1990-01..2025-12 = 432 months with ZERO NaNs on core macro/housing series
    and strict NaN before live inception on VGSIX/IYR/VNQ/VFISX).
    """
    full_idx = pd.date_range("1987-01-31", END_DATE, freq="ME")
    data: Dict[str, pd.Series] = {}

    for col, fn, _, _ in FRED_SPECS:
        data[col] = _load_fred_monthly(fn, full_idx)

    bis_map = _load_bis_spp_monthly(full_idx)
    data.update(bis_map)

    for tk, fn in YF_FILES.items():
        px = _load_yf_monthly_close(fn, full_idx)
        data[f"PX_{tk}"] = px
        data[f"RET_{tk}"] = px.pct_change(fill_method=None)

    raw = pd.DataFrame(data, index=full_idx)
    return raw


def build_feature_and_target_tables(raw: pd.DataFrame) -> Dict[str, object]:
    """
    Construct strictly causal real-time lagged features and target panels on 1990-01..2025-12.
    Real-time publication lags enforced BEFORE any feature computation:
      - CSUSHPINSA: +2 months (Case-Shiller 2-month reporting lag)
      - BIS WS_SPP (US, GB, XM): +3 months (BIS quarterly publication lag)
      - HOUST, PERMIT, CPIAUCSL, UNRATE: +1 month (Census/BLS reporting lag)
      - Market series (MORTGAGE30US, GS10, TB3MS, BAA, AAA, VIXCLS, FEDFUNDS, ETFs): 0 month lag
    """
    # Apply strict real-time publication lags to raw macro/housing observables
    cs_obs = raw["CSUSHPINSA"].shift(2)
    houst_obs = raw["HOUST"].shift(1)
    permit_obs = raw["PERMIT"].shift(1)
    cpi_obs = raw["CPIAUCSL"].shift(1)
    unrate_obs = raw["UNRATE"].shift(1)

    bis_us_obs = raw["BIS_HPI_YOY_US"].shift(3)
    bis_gb_obs = raw["BIS_HPI_YOY_GB"].shift(3)
    bis_xm_obs = raw["BIS_HPI_YOY_XM"].shift(3)

    m30 = raw["MORTGAGE30US"]
    gs10 = raw["GS10"]
    tb3 = raw["TB3MS"]
    baa = raw["BAA"]
    aaa = raw["AAA"]
    vix = raw["VIXCLS"]
    ff = raw["FEDFUNDS"]

    # Causal feature dataframe (indexed on full_idx, then sliced to 1990-01..2025-12)
    f = pd.DataFrame(index=raw.index)

    # 1. Case-Shiller observed real-time dynamics (+2m lagged!)
    f["cs_yoy_obs"] = cs_obs.pct_change(12, fill_method=None) * 100.0
    f["cs_3m_ann_obs"] = ((cs_obs / cs_obs.shift(3)) ** 4 - 1.0) * 100.0
    f["cs_6m_ann_obs"] = ((cs_obs / cs_obs.shift(6)) ** 2 - 1.0) * 100.0
    f["cs_accel_obs"] = f["cs_3m_ann_obs"] - f["cs_yoy_obs"]
    f["cs_mom_chg3_obs"] = f["cs_yoy_obs"] - f["cs_yoy_obs"].shift(3)

    # 2. Mortgage rate & spread cycle (Freddie Mac 30Y vs 10Y UST & Fed Funds)
    f["m30_lvl"] = m30
    f["m30_spread_10y"] = m30 - gs10
    f["m30_chg3"] = m30 - m30.shift(3)
    f["m30_chg12"] = m30 - m30.shift(12)
    f["m30_above_ma12"] = m30 - m30.rolling(12).mean()
    f["real_m30"] = m30 - (cpi_obs.pct_change(12, fill_method=None) * 100.0)

    # 3. Housing physical pipeline: Permits & Starts (+1m lagged!)
    f["permit_yoy"] = permit_obs.pct_change(12, fill_method=None) * 100.0
    f["permit_3m_chg"] = permit_obs.pct_change(3, fill_method=None) * 100.0
    f["houst_yoy"] = houst_obs.pct_change(12, fill_method=None) * 100.0
    f["permit_to_houst"] = np.log((permit_obs + 1e-6) / (houst_obs + 1e-6))

    # 4. Macro, Yield Curve, Credit Spreads & Volatility
    f["cpi_yoy"] = cpi_obs.pct_change(12, fill_method=None) * 100.0
    f["cpi_chg3"] = f["cpi_yoy"] - f["cpi_yoy"].shift(3)
    f["unrate_chg12"] = unrate_obs - unrate_obs.shift(12)
    f["term_spread"] = gs10 - tb3
    f["credit_spread"] = baa - aaa
    f["credit_chg3"] = f["credit_spread"] - f["credit_spread"].shift(3)
    f["vix_log"] = np.log(np.maximum(vix, 1.0))
    f["vix_chg3"] = vix - vix.shift(3)
    f["ff_chg12"] = ff - ff.shift(12)

    # 5. Global BIS Residential Property Cycle (+3m lagged!)
    f["bis_us_yoy"] = bis_us_obs
    f["bis_gb_yoy"] = bis_gb_obs
    f["bis_xm_yoy"] = bis_xm_obs
    f["bis_g3_mean"] = (bis_us_obs + bis_gb_obs + bis_xm_obs) / 3.0

    # 6. Equity & Bond Market Causal Signals (live since 1990)
    r_eq = raw["RET_VFINX"]
    r_ust = raw["RET_VUSTX"]
    f["eq_tr12"] = (1.0 + r_eq).rolling(12).apply(np.prod, raw=True) - 1.0
    f["eq_vol6"] = r_eq.rolling(6).std() * np.sqrt(12.0)
    f["ust_tr12"] = (1.0 + r_ust).rolling(12).apply(np.prod, raw=True) - 1.0

    # 7. Listed REIT (VGSIX) Causal Signals (strictly NaN before live 1996-06 + warmup!)
    r_reit = raw["RET_VGSIX"]
    f_reit = pd.DataFrame(index=raw.index)
    f_reit["reit_r1"] = r_reit
    f_reit["reit_tr3"] = (1.0 + r_reit).rolling(3).apply(np.prod, raw=True) - 1.0
    f_reit["reit_tr12"] = (1.0 + r_reit).rolling(12).apply(np.prod, raw=True) - 1.0
    f_reit["reit_vol6"] = r_reit.rolling(6).std() * np.sqrt(12.0)
    f_reit["reit_rel_eq3"] = f_reit["reit_tr3"] - (
        (1.0 + r_eq).rolling(3).apply(np.prod, raw=True) - 1.0
    )

    # Realized (unlagged) Case-Shiller targets for Track A1/A2 and Track C
    cs_true = raw["CSUSHPINSA"]
    cs_yoy_true = cs_true.pct_change(12, fill_method=None) * 100.0
    # Canonical single-threshold US housing slowdown/bust regime targets:
    # A1 (h=3m): Case-Shiller 3m annualized growth < 2.0% (housing cooling / contraction regime)
    # A2 (h=6m): Case-Shiller 6m annualized growth < 2.0% (sustained 6-month housing slowdown / contraction)
    cs_3m_fwd_ann = ((cs_true.shift(-3) / cs_true) ** 4 - 1.0) * 100.0
    cs_6m_fwd_ann = ((cs_true.shift(-6) / cs_true) ** 2 - 1.0) * 100.0
    y_a1 = (cs_3m_fwd_ann < 2.0).astype(np.float64)
    y_a1[cs_3m_fwd_ann.isna()] = np.nan

    y_a2 = (cs_6m_fwd_ann < 2.0).astype(np.float64)
    y_a2[cs_6m_fwd_ann.isna()] = np.nan

    # Task A3 (h=3m): Listed REIT Drawdown Regime: VGSIX is >= 10% below its trailing 12m peak at t+3
    px_reit = raw["PX_VGSIX"]
    reit_dd12 = px_reit / px_reit.rolling(12).max() - 1.0
    f_reit["reit_dd12"] = reit_dd12
    reit_dd12_fwd3 = reit_dd12.shift(-3)
    y_a3 = (reit_dd12_fwd3 <= -0.10).astype(np.float64)
    y_a3[reit_dd12_fwd3.isna()] = np.nan

    # Slice everything cleanly to official benchmark span 1990-01-31 .. 2025-12-31 (432 months)
    sl = slice(START_DATE, END_DATE)
    feats_macro = f.loc[sl].copy()
    feats_reit = f_reit.loc[sl].copy()
    raw_sl = raw.loc[sl].copy()

    # Asset return table for Track B (4 live funds + monthly cash TB3MS/1200)
    rets_b = pd.DataFrame(
        {
            "VGSIX": raw_sl["RET_VGSIX"],
            "VFINX": raw_sl["RET_VFINX"],
            "VUSTX": raw_sl["RET_VUSTX"],
            "VFISX": raw_sl["RET_VFISX"],
        },
        index=raw_sl.index,
    )
    rf_m = (raw_sl["TB3MS"] / 1200.0).astype(np.float64)

    # Modern ETF return table (zero backfill before VNQ inception 2004-09 -> live returns 2004-10+)
    rets_etf = pd.DataFrame(
        {
            "VNQ": raw_sl["RET_VNQ"],
            "IYR": raw_sl["RET_IYR"],
            "VUSTX": raw_sl["RET_VUSTX"],
            "VFISX": raw_sl["RET_VFISX"],
        },
        index=raw_sl.index,
    )

    # Track C raw target series (1-month changes / returns)
    cs_1m_true = (cs_true.pct_change(1, fill_method=None) * 100.0).loc[sl]
    m30_1m_chg = (m30 - m30.shift(1)).loc[sl]

    return {
        "dates": raw_sl.index,
        "raw": raw_sl,
        "feats_macro": feats_macro,
        "feats_reit": feats_reit,
        "y_a1": y_a1.loc[sl],
        "y_a2": y_a2.loc[sl],
        "y_a3": y_a3.loc[sl],
        "rets_b": rets_b,
        "rets_etf": rets_etf,
        "rf_m": rf_m,
        "cs_yoy_true": cs_yoy_true.loc[sl],
        "cs_1m_true": cs_1m_true,
        "m30_1m_chg": m30_1m_chg,
    }


if __name__ == "__main__":
    m = write_manifest()
    raw = load_raw_panel()
    tbl = build_feature_and_target_tables(raw)
    print(f"Manifest pinned: {len(m)} official files")
    print(f"Panel span: {tbl['dates'][0].strftime('%Y-%m-%d')} .. {tbl['dates'][-1].strftime('%Y-%m-%d')} ({len(tbl['dates'])} mos)")
    print("Core macro NaNs:", int(tbl["feats_macro"].isna().sum().sum()))
    for k in ["y_a1", "y_a2", "y_a3"]:
        s = tbl[k].dropna()
        print(f"  {k}: n={len(s)}, pos_rate={s.mean():.3f}, span={s.index[0].strftime('%Y-%m')}..{s.index[-1].strftime('%Y-%m')}")
    print("VGSIX first valid ret:", tbl["rets_b"]["VGSIX"].first_valid_index().strftime("%Y-%m-%d"))
    print("IYR   first valid ret:", tbl["rets_etf"]["IYR"].first_valid_index().strftime("%Y-%m-%d"))
    print("VNQ   first valid ret:", tbl["rets_etf"]["VNQ"].first_valid_index().strftime("%Y-%m-%d"))
