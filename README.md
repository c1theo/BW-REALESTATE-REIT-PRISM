# BW-REALESTATE-REIT-PRISM

**35-Year Zero-Leakage Commercial and Residential Real Estate, Mortgage-Spread Cycle, Housing-Crash Forewarning, and Listed-REIT Multi-Asset Allocation Benchmark (1991-2025)**

**Authors:** Deen Aslam, Theo Coleman ([BespokeWorks AI Ltd](https://bespokeworks.ai)) | **Preprint #195** | **License:** MIT (Code) / CC-BY-4.0 (Preprint)

![BW-REALESTATE-REIT-PRISM Dashboard](results/bw_reit_prism_dashboard.png)

## Key Verified Results (19 Official FRED/BIS/ETF Files, 324 Core + 234 Modern ETF OOS Months)

- **Track A (Causal 3m/6m Housing Deceleration & 3m Listed-REIT Drawdown Regime):** `BW_REIT_REGIME` ranks **`#1/8` 3-Task Mean AUROC (`0.8090`)**, **`#1/8` Mean Brier (`0.15200`)**, **`#1/8` Mean ECE (`0.0670`)**, and **`#1/8` AUROC on all three tasks (`0.8231 / 0.8117 / 0.7921`)** under strict `+2m` Case-Shiller, `+3m` BIS, and `+1m` Census/BLS publication lags.
- **Track B (27-Year Listed REIT, Equities & Treasury Allocation, `10/25 bps` TC + Zero-Backfill `VNQ/IYR` Validation):** `BW_REALESTATE_REIT_PRISM` ranks **unanimous `#1/9` on Net Sharpe (`+0.747` at 10 bps, `+0.700` at 25 bps), Sortino (`+1.15`), Calmar (`0.76`, `6.00x` higher than `VGSIX 0.13`), Lowest MaxDD (`-7.5%`, `9.11x` tighter than `BuyHold_REIT_VGSIX -68.3%`)**, AND **`#1/9` across ALL THREE historic property crises (`2006-2011 Subprime / 2008 GFC -4.1%`, `2020 COVID -2.3%`, `2022-2024 7% Rate Freeze -5.6%`)**. On Modern Listed-REIT ETFs (`2006-07..2025-12`, zero backfill), `BW_REIT_ETF_PRISM` ranks `#1/4` (`SR10 +0.456`, `Calmar 0.40`, `MaxDD -10.6%`).
- **Track C (`12-Cell` Conformal Property-Collateral & REIT Drawdown-Floor Governance):** Multiplicative ACI achieves **`0.81 pp` mean error** (`1.58x` tighter than GARCH-EWMA `1.28 pp`, `8/12` wins + 1 tie; `5.15x` tighter than Static Gaussian `4.17 pp`, `10/12` wins + 1 tie).
- **Zero-Trust Verification:** Dual-cutoff full-ML hostile future corruption (`2008-12-31`, `2018-12-31`, `+1e9`) confirms exact **`0.000000e+00`** drift; independent NPZ replay verifies `2.220e-16` max drift across `6/6` passing tests.

## Quick Reproduction

```bash
python run_reit_prism.py
python generate_reit_plots.py
python -m pytest -v test_reit_op16.py
```

Full preprint: [`BW_REALESTATE_REIT_PRISM_PREPRINT.pdf`](BW_REALESTATE_REIT_PRISM_PREPRINT.pdf) | Manuscript: [`BW_REALESTATE_REIT_PRISM_PAPER.md`](BW_REALESTATE_REIT_PRISM_PAPER.md)
