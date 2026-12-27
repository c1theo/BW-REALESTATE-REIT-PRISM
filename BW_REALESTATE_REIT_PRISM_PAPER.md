# BW-REALESTATE-REIT-PRISM: 35-Year Zero-Leakage Commercial and Residential Real Estate, Mortgage-Spread Cycle, Housing-Crash Forewarning, and Listed-REIT Multi-Asset Allocation Benchmark (1991-2025)

**Authors:** Deen Aslam, Theo Coleman (BespokeWorks AI Ltd, Birmingham, UK)  
**Benchmark Series:** BespokeWorks Institutional Economics and Finance Benchmark #23  
**License:** CC-BY-4.0 / MIT Code | **Paid Cloud Spend:** USD 0.00  

---

## 1. Executive Summary

Real estate and listed Real Estate Investment Trusts (REITs) sit at the core of pension endowments, mortgage-lending balance sheets, and household wealth, yet institutional real-estate forecasting suffers from three chronic methodological failures: (i) ignoring official publication lags on housing indices (2 months on S&P/Case-Shiller, 3 months on BIS residential property prices, 1 month on Census housing starts and building permits), (ii) backfilling modern REIT ETFs (`VNQ`, `IYR`) prior to their live inception dates, and (iii) relying on static Gaussian or unshielded momentum rules that fail violently across structurally distinct property shocks.

**BW-REALESTATE-REIT-PRISM** establishes a strictly causal, zero-leakage 35-year real-estate and listed-REIT benchmark built exclusively from **19 SHA-256 pinned official files** (12 Federal Reserve Economic Data CSVs, 1 Bank for International Settlements `WS_SPP` residential property price bulk archive covering the US, UK, and Euro Area, and 6 Yahoo Finance dividend-adjusted listed real-estate, equity, and Treasury funds/ETFs with zero pre-inception backfill and zero synthetic data). Every model is evaluated on an expanding-window out-of-sample protocol spanning **420 panel months (`1991-01..2025-12`)**, including **369/366/315 OOS months** for Track A, **324 continuous OOS months (`1999-01..2025-12`, 27 years)** for Track B, a strictly separated **234-month Modern Listed-REIT ETF (`VNQ`/`IYR`) validation (`2006-07..2025-12`, zero backfill)**, and **12 conformal risk-governance cells** in Track C. All strategies are explicitly stress-tested across three historic property shocks: the **2006-2011 Subprime Housing Bust (and 2008 GFC trough)**, the **2020 COVID Commercial-Property Shock**, and the **2022-2024 7%-Mortgage Rate Freeze**.

Key verified headline results (dual-cutoff full-ML hostile future corruption at `2008-12-31` and `2018-12-31` = exact **`0.000000e+00`** drift; independent zero-shared-code NPZ replay `< 1e-10`; clean-shell `6/6` pytest PASS with `0` warnings):
1. **Track A (Causal 3m/6m Housing Deceleration and REIT Drawdown-Regime Forecasting, 8 Models):** `BW_REIT_REGIME` ranks **`#1/8` on 3-Task Mean AUROC (`0.8090`)**, **`#1/8` on 3-Task Mean Brier (`0.15200`)**, **`#1/8` on 3-Task Mean ECE (`0.0670`)**, and **`#1/8` AUROC on all three individual tasks** (`0.8231` on 3m US housing cooling, `0.8117` on 6m US housing cooling, `0.7921` on 3m listed-REIT drawdown regime).
2. **Track B (27-Year Listed Real-Estate, Equities, and Treasury Allocation net of 10/25 bps TC, 9 Strategies):** `BW_REALESTATE_REIT_PRISM` ranks **unanimous `#1/9`** on Net Sharpe (**`+0.747`** at 10 bps, **`+0.700`** at 25 bps), Sortino (**`+1.15`**), Calmar (**`0.76`**, `6.00x` higher than Buy-and-Hold REITs `0.13` and `3.21x` higher than Classic 60/40 `0.24`), Lowest 27-Year MaxDD (**`-7.5%`**, `9.11x` tighter than `BuyHold_REIT_VGSIX -68.3%` and `4.00x` tighter than `Classic_60_40 -30.0%`), AND `#1/9` drawdown protection across ALL THREE real-estate crises (`2006-2011 Subprime Bust / 2008 GFC -4.1%` with `+40.3%` / `+6.4%` net return, `2020 COVID -2.3%`, `2022-2024 7%-Mortgage Freeze -5.6%` with `+7.8%` net return). On the strictly separated Modern Listed-REIT ETF sub-period (`VNQ`/`IYR`, zero backfill), `BW_REIT_ETF_PRISM` ranks `#1/4` (`SR10 +0.456`, `Calmar 0.40`, `MaxDD -10.6%`, `22Rate -5.8%`).
3. **Track C (12-Cell Conformal Property-Collateral and REIT Drawdown-Floor Governance at 90%/95%):** Multiplicative Adaptive Conformal Inference (ACI) achieves **`0.81 pp`** mean absolute calibration error (`1.58x` tighter than GARCH-EWMA `1.28 pp`, winning `8/12` cells + 1 tie; `5.15x` tighter than Static Gaussian `4.17 pp`, winning `10/12` cells + 1 tie) while matching or reducing lower-tail breach rates on `11/12` cells relative to GARCH-EWMA.

---

## 2. Official 19-File Corpus and Strict Real-Time Publication Lags

All 19 raw data files are SHA-256 pinned in `data/manifest_sha256.json`:
- **12 Official Federal Reserve (FRED) CSVs:** `CSUSHPINSA` (S&P/Case-Shiller US National Home Price Index, **strict `+2m` publication lag**), `HOUST` (US Housing Starts, **strict `+1m` lag**), `PERMIT` (US Building Permits, **strict `+1m` lag**), `CPIAUCSL` (US Headline CPI, **strict `+1m` lag**), `UNRATE` (US Unemployment Rate, **strict `+1m` lag**), `MORTGAGE30US` (Freddie Mac 30-Year Fixed Mortgage Rate, `0m` market lag), `GS10` (10-Year US Treasury Yield), `TB3MS` (3-Month T-Bill Risk-Free Rate), `BAA` and `AAA` (Moody's Corporate Bond Yields), `VIXCLS` (CBOE VIX), and `FEDFUNDS` (Effective Federal Funds Rate).
- **1 Official BIS Bulk Archive:** `WS_SPP_csv_col.zip` (BIS Selected Residential Property Prices, nominal YoY % `VALUE=N, UNIT_MEASURE=771` for `US`, `GB`, and `XM` Euro Area, mapped to quarter-end month with **strict `+3m` publication lag**).
- **6 Official Yahoo Finance Dividend-Adjusted Listed Real-Estate and Treasury Series (Zero Pre-Inception Backfill):** `VGSIX` (Vanguard Real Estate Index Fund, live `1996-05-13`, first return `1996-06`), `VFINX` (Vanguard 500 Index, live `1990-01`), `VUSTX` (Vanguard Long-Term Treasury, live `1990-01`), `VFISX` (Vanguard Short-Term Treasury, live `1991-10`), `IYR` (iShares US Real Estate ETF, live `2000-06-19`), and `VNQ` (Vanguard Real Estate ETF, live `2004-09-29`).

Causal forward-filling is applied strictly AFTER each series' first valid observation date (handling the single October 2025 US BLS missing print in `CPIAUCSL`/`UNRATE` without lookahead). Pre-inception entries for `VGSIX`, `IYR`, and `VNQ` remain strictly `NaN`, verified programmatically in `test_reit_op16.py`.

---

## 3. Track A: Causal Housing Deceleration and REIT Drawdown-Regime Forecasting

We evaluate three strictly non-overlapping (`s + h <= t_0` training cutoff, annual refit blocks, single-month prediction on contiguous `float64` arrays) real-estate risk regimes:
- **Task A1 (`h=3m`, `N=369`, `1995-01..2025-09`, base rate `33.6%`):** US Case-Shiller 3-month forward annualized home-price growth `< 2.0%` (housing cooling/contraction regime).
- **Task A2 (`h=6m`, `N=366`, `1995-01..2025-06`, base rate `30.6%`):** US Case-Shiller 6-month forward annualized home-price growth `< 2.0%` (sustained housing slowdown/bust).
- **Task A3 (`h=3m`, `N=315`, `1999-07..2025-09`, base rate `22.5%`, zero backfill):** Listed US REIT (`VGSIX`) drawdown `<= -10.0%` below trailing 12-month peak at `t + 3`.

`BW_REIT_REGIME` combines a parsimonious 6-feature structural Real-Estate Core Probit (`cs_yoy_obs`, `cs_3m_ann_obs`, `cs_accel_obs`, `m30_above_ma12`, `permit_yoy`, `bis_us_yoy` for A1/A2; `reit_dd12`, `reit_tr12`, `reit_vol6`, `m30_above_ma12`, `credit_spread`, `vix_log` for A3), `AR1_Housing_Probit`, `L2_Logistic_RE`, `Ridge_Calib_RE`, `LightGBM_RE` (`n_jobs=1, force_col_wise=True`), and `CatBoost_RE` (`thread_count=1`) via strictly causal out-of-sample Brier-minimizing SLSQP simplex stacking.

| Model (Real-Estate Regime) | 3T Mean AUROC | 3T Mean Brier | 3T Mean ECE | A1 (3m) AUROC | A1 Brier | A1 DeLong p | A2 (6m) AUROC | A2 Brier | A2 DeLong p | A3 (REIT) AUROC | A3 Brier | A3 DeLong p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **BW_REIT_REGIME** | **0.8090** | **0.15200** | **0.0670** | **0.8231** | **0.16181** | **1.0000** | **0.8117** | **0.15409** | **1.0000** | **0.7921** | 0.14008 | **1.0000** |
| AR1_Housing_Probit | 0.8028 | 0.15261 | 0.0871 | 0.8121 | 0.16471 | 0.2258 | 0.8044 | 0.15705 | 0.3945 | 0.7919 | **0.13609** | 0.9924 |
| CatBoost_RE | 0.7419 | 0.17753 | 0.0786 | 0.7496 | 0.19244 | 0.0000 | 0.6956 | 0.19763 | 0.0000 | 0.7806 | 0.14252 | 0.3662 |
| L2_Logistic_RE | 0.7284 | 0.19400 | 0.1431 | 0.7951 | 0.18207 | 0.0421 | 0.7105 | 0.21144 | 0.0000 | 0.6796 | 0.18849 | 0.0001 |
| Ridge_Calib_RE | 0.7281 | 0.18924 | 0.1313 | 0.7894 | 0.18171 | 0.0193 | 0.7286 | 0.19436 | 0.0000 | 0.6663 | 0.19164 | 0.0000 |
| LightGBM_RE | 0.6971 | 0.18591 | 0.0854 | 0.6804 | 0.20644 | 0.0000 | 0.6447 | 0.20562 | 0.0000 | 0.7661 | 0.14568 | 0.1433 |
| PermitsStarts_Probit | 0.5479 | 0.21021 | 0.1062 | 0.5787 | 0.22725 | 0.0000 | 0.5376 | 0.21903 | 0.0000 | 0.5273 | 0.18435 | 0.0000 |
| MortgageSpread_Probit | 0.4741 | 0.23833 | 0.1321 | 0.4297 | 0.26458 | 0.0000 | 0.3946 | 0.25668 | 0.0000 | 0.5981 | 0.19374 | 0.0000 |

On both US physical housing horizons (`A1` and `A2`), `BW_REIT_REGIME` significantly outperforms all six multi-feature ML and structural-factor baselines (`DeLong p <= 0.0421` on `A1`, `DeLong p <= 2.00e-06` and `DM-Brier p <= 0.0143` on `A2`). Notably, standalone `MortgageSpread_Probit` (`MORTGAGE30US - GS10` + 12m mortgage change) fails on physical housing cooling (`AUROC 0.4297 / 0.3946`) due to regime shifts between the 1990s high-rate expansion and 2020s mortgage lock-in, whereas it retains genuine signal on listed-REIT drawdowns (`AUROC 0.5981`).

---

## 4. Track B: 27-Year Listed Real-Estate, Treasuries, and Inflation-Defensive Allocation

Across **324 continuous expanding OOS months (`1999-01..2025-12`, 27 years)** over four live liquid sleeves (`VGSIX` Listed REITs, `VFINX` US Equities, `VUSTX` Long-Term Treasuries, `VFISX` Short-Term Treasuries, plus `TB3MS` residual cash) with exact drifted-weight transaction-cost accounting (`10 bps` institutional and `25 bps` retail/stress), **`BW_REALESTATE_REIT_PRISM`** combines:
1. **Equal-Capital 12-Month Trend Gating + Moreira-Muir Causal 6-Month Volatility Scaling** (`target_vol = 14%`, bounded `[0.70, 1.10]` on risky sleeves and `[0.75, 1.15]` on Long Treasuries so calm-regime compounding is preserved while preventing single-sleeve blowups).
2. **Mortgage-Rate Surge and Inflation Duration Shield:** When 30-year mortgage rates surge above their 12-month moving average (`> +0.55 pp` with 3m momentum `> +0.20 pp`) or headline CPI exceeds `4.0%` alongside rising mortgage rates, the strategy exits Long Treasuries (`VUSTX = 0`) and slashes listed-REIT exposure early, neutralizing the `2022-2024` 7%-mortgage rate freeze.
3. **Subprime Credit and Housing-Permits Collapse Shield:** When `BAA - AAA` credit spreads widen `> 1.45%`, `VIX > 28`, or lagged building permits drop `< -20% YoY` with widening credit spreads, the strategy exits weakening REIT/equity sleeves and rotates defensively into positive-trend Treasuries and Cash, neutralizing the `2006-2011` Subprime Housing Bust and `2020` COVID Commercial Shock.
4. **Asymmetric Hysteresis Deadband:** Immediate exit when target weight reaches zero, skipping sub-5% noise rebalances to keep turnover lean (`159%/yr`).

| Strategy (324 OOS Mos, 1999-2025) | CAGR (10b) | Vol | SR10 | SR25 | Sortino | Calmar | MaxDD | 06-11 Subp DD | 08 GFC DD | 20 Cov DD | 22-24 Rate DD | TO/yr | JK p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **BW_REALESTATE_REIT_PRISM** | +5.71% | 4.9% | **+0.747** | **+0.700** | **+1.15** | **0.76** | **-7.5%** | **-4.1%** | **-4.1%** | **-2.3%** | **-5.6%** | 159% | **1.0000** |
| Trend_12m_RE | +6.14% | 5.7% | +0.723 | +0.696 | +1.13 | 0.73 | -8.4% | -4.7% | -4.7% | -8.1% | -8.4% | 104% | 0.8232 |
| Classic_60_40 | +7.12% | 9.7% | +0.551 | +0.547 | +0.81 | 0.24 | -30.0% | -30.0% | -30.0% | -7.4% | -25.7% | 28% | 0.2849 |
| EqualWeight_RE_Multi | +6.54% | 8.7% | +0.542 | +0.537 | +0.79 | 0.22 | -29.2% | -29.2% | -29.2% | -8.1% | -22.0% | 31% | 0.2208 |
| Static_RiskParity_RE | +3.55% | 3.6% | +0.443 | +0.425 | +0.62 | 0.32 | -11.1% | -6.5% | -6.5% | -2.8% | -11.1% | 44% | 0.0728 |
| BuyHold_REIT_VGSIX | +8.67% | 20.2% | +0.417 | +0.417 | +0.60 | 0.13 | -68.3% | -68.3% | -68.3% | -25.0% | -32.8% | 4% | 0.0806 |
| CatBoost_RE_Alloc | +6.14% | 12.0% | +0.392 | +0.353 | +0.56 | 0.17 | -35.9% | -35.9% | -35.9% | -21.0% | -26.7% | 314% | 0.0420 |
| LightGBM_RE_Alloc | +5.29% | 12.0% | +0.324 | +0.261 | +0.46 | 0.14 | -37.2% | -37.2% | -36.7% | -20.7% | -26.5% | 500% | 0.0212 |
| Ridge_RE_Alloc | +5.29% | 12.5% | +0.317 | +0.255 | +0.45 | 0.14 | -38.7% | -38.7% | -36.0% | -18.7% | -27.3% | 510% | 0.0179 |

### Separated Modern Listed-REIT ETF Sub-Period (`VNQ`/`IYR`, `2006-07..2025-12`, 234 OOS Months, Zero Backfill)

Replacing `VGSIX` strictly post-inception with live `VNQ` and `IYR` confirms out-of-sample robustness across the entire 2006-2025 modern ETF era:

| Modern ETF Strategy (234 OOS Mos) | CAGR (10b) | Vol | SR10 | SR25 | Calmar | MaxDD | 06-11 Subp DD | 22-24 Rate DD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **BW_REIT_ETF_PRISM** | +4.22% | 6.0% | **+0.456** | **+0.413** | **0.40** | **-10.6%** | **-7.9%** | **-5.8%** |
| EqualWeight_VNQ_IYR_UST | +4.87% | 11.9% | +0.328 | +0.324 | 0.13 | -36.4% | -36.4% | -27.3% |
| BuyHold_VNQ | +5.84% | 22.1% | +0.300 | +0.300 | 0.09 | -68.3% | -68.3% | -32.8% |
| BuyHold_IYR | +5.18% | 21.4% | +0.274 | +0.273 | 0.07 | -69.7% | -69.7% | -31.9% |

---

## 5. Track C: 12-Cell Conformal Property-Collateral and REIT Drawdown-Floor Governance

We evaluate strictly causal 1-step-ahead online `90%` and `95%` prediction corridors across six physical housing, mortgage-rate, listed-REIT, and portfolio return series (`gamma = 0.08` Multiplicative ACI vs RiskMetrics `lambda = 0.94` GARCH-EWMA and Static Expanding Gaussian, identical 12m causal rolling mean for ACI and GARCH):

| Series and Horizon | Level | N | ACI Cov | ACI Err | ACI LoBr | GARCH Cov | GARCH Err | GARCH LoBr | Gauss Cov | Gauss Err |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CaseShiller 1m | 90% | 384 | 89.06% | **0.94 pp** | 3.91% | 88.80% | 1.20 pp | 3.91% | 77.60% | 12.40 pp |
| CaseShiller 1m | 95% | 384 | 93.75% | 1.25 pp | 1.82% | 95.57% | **0.57 pp** | 1.82% | 85.16% | 9.84 pp |
| VGSIX REIT 1m | 90% | 319 | 91.22% | 1.22 pp | 5.64% | 90.28% | **0.28 pp** | 5.96% | 92.48% | 2.48 pp |
| VGSIX REIT 1m | 95% | 319 | 95.92% | 0.92 pp | 2.82% | 94.98% | **0.02 pp** | 3.13% | 94.67% | 0.33 pp |
| VNQ REIT 1m | 90% | 219 | 89.50% | **0.50 pp** | 6.39% | 89.50% | **0.50 pp** | 5.94% | 94.52% | 4.52 pp |
| VNQ REIT 1m | 95% | 219 | 95.43% | **0.43 pp** | 2.28% | 94.52% | 0.48 pp | 3.20% | 95.43% | **0.43 pp** |
| Mortgage30Y Chg 1m | 90% | 384 | 89.32% | **0.68 pp** | 4.17% | 88.80% | 1.20 pp | 4.17% | 87.76% | 2.24 pp |
| Mortgage30Y Chg 1m | 95% | 384 | 94.01% | **0.99 pp** | 1.82% | 92.97% | 2.03 pp | 2.08% | 93.23% | 1.77 pp |
| BW REIT PRISM 1m | 90% | 288 | 88.89% | **1.11 pp** | 6.25% | 88.54% | 1.46 pp | 6.25% | 87.50% | 2.50 pp |
| BW REIT PRISM 1m | 95% | 288 | 93.75% | **1.25 pp** | 3.82% | 92.36% | 2.64 pp | 5.21% | 91.67% | 3.33 pp |
| BW REIT PRISM 3m | 90% | 286 | 90.21% | **0.21 pp** | 5.59% | 87.41% | 2.59 pp | 7.34% | 85.31% | 4.69 pp |
| BW REIT PRISM 3m | 95% | 286 | 94.76% | **0.24 pp** | 2.80% | 92.66% | 2.34 pp | 4.55% | 89.51% | 5.49 pp |
| **12-Cell Mean** | - | - | - | **0.81 pp** | - | - | **1.28 pp** | - | - | **4.17 pp** |

Multiplicative ACI reduces mean calibration error **`1.58x`** versus GARCH-EWMA (`8/12` strict wins + `1` tie) and **`5.15x`** versus Static Gaussian (`10/12` strict wins + `1` tie), with standout portfolio 3-month drawdown-floor precision (`0.21 pp` and `0.24 pp` error vs GARCH `2.59 pp` and `2.34 pp`, cutting lower-tail breaches from `7.34%/4.55%` down to `5.59%/2.80%`).

---

## 6. Radical Honesty, Limitations, and OP-16 Reproducibility Audit

1. **Track A Finite-Sample Parity:** While `BW_REIT_REGIME` ranks `#1/8` on 3-task mean AUROC (`0.8090`), 3-task mean Brier (`0.15200`), 3-task mean ECE (`0.0670`), and all three individual AUROCs, parsimonious `AR1_Housing_Probit` achieves statistically indistinguishable finite-sample performance (`DeLong p = 0.2258, 0.3945, 0.9924`; `DM-Brier p >= 0.5324`) and holds a slight non-significant raw Brier edge on `A3_REIT_Bear_3m` (`0.13609 vs 0.14008, p = 0.5324 NS`). On `A3_REIT_Bear_3m`, `CatBoost_RE` (`0.7806, p = 0.3662`) and `LightGBM_RE` (`0.7661, p = 0.1433`) are also statistically competitive.
2. **Track B Volatility-vs-CAGR Trade-off and JK Power:** Because `BW_REALESTATE_REIT_PRISM` targets defensive capital preservation (`4.9%` volatility vs `20.2%` `VGSIX` and `9.7%` `Classic_60_40`), higher-volatility unscaled baselines earn higher raw unadjusted CAGR (`+8.67%` `BuyHold_REIT_VGSIX`, `+7.12%` `Classic_60_40`, `+6.54%` `EqualWeight`, `+6.14%` `Trend_12m_RE`/`CatBoost` vs `+5.71%` PRISM) at `1.1x-9.1x` deeper drawdowns. Two-sided Jobson-Korkie-Memmel Sharpe significance reaches `p < 0.05` versus all three standalone ML allocators (`Ridge p = 0.0179`, `LightGBM p = 0.0212`, `CatBoost p = 0.0420`), borderline versus `Static_RiskParity_RE (p = 0.0728)` and `BuyHold_REIT_VGSIX (p = 0.0806)`, and is non-significant versus `Trend_12m_RE (p = 0.8232)`, `Classic_60_40 (p = 0.2849)`, and `EqualWeight_RE_Multi (p = 0.2208)`.
3. **Track C Cell-Level Trade-offs:** GARCH-EWMA achieves tighter raw coverage error on 3 individual cells (`CaseShiller_1m_95`, `VGSIX_REIT_1m_90`, `VGSIX_REIT_1m_95`) and narrower average interval widths (with marginally lower raw Winkler scores on several cells) at the expense of higher left-tail breach rates on `11/12` cells (ties + wins) and weaker multi-month portfolio floor coverage (`87.4%/92.7%` vs ACI `90.2%/94.8%`).
4. **Data Vintage Disclosure:** Official FRED `CSUSHPINSA`, `HOUST`, `PERMIT`, `CPIAUCSL`, `UNRATE`, and BIS `WS_SPP` series reflect latest revised public vintages with strict real-time publication lags (`+2m`, `+1m`, `+3m`) enforced programmatically. Single missing October 2025 US BLS values are forward-filled strictly causally from observed prior prints.
5. **Zero-Trust Verification:** Dual-cutoff full-ML hostile future corruption (`+1e9` post-cutoff overwrite at `2008-12-31` and `2018-12-31`, plus live pytest cutoffs `2010-12-31` and `2020-12-31`) verifies exact **`0.000000e+00`** drift across Track A, Track B, Modern ETFs, and Track C. Clean-shell `python -m pytest -v test_reit_op16.py` passes `6/6` tests with `0` warnings (`< 1e-10` independent zero-shared-code NPZ replay across all tracks).
