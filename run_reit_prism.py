"""
BW-REALESTATE-REIT-PRISM: Main Benchmark Runner & Dual-Cutoff Hostile Corruption Auditor
Authors: Deen Aslam, Theo Coleman (BespokeWorks AI Ltd)
"""
from __future__ import annotations

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from reit_data import build_feature_and_target_tables, load_raw_panel, write_manifest
from reit_engine import run_track_a, run_track_b, run_track_c

ROOT = Path(__file__).resolve().parent
RES_DIR = ROOT / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)


def run_hostile_corruption_check(
    raw_clean: pd.DataFrame,
    track_a_clean: dict,
    track_b_clean: dict,
    track_c_clean: dict,
    cutoffs=("2008-12-31", "2018-12-31"),
    fast_mode: bool = False,
) -> dict:
    """
    Hostile future corruption audit: overwrite ALL raw observations strictly AFTER cutoff
    with +1e9 (preserving index) and verify bit-exact 0.000000e+00 drift on all pre-cutoff
    Track A probabilities, Track B weights & net returns, Modern ETF returns, and Track C bands!
    """
    report = {}
    for cut in cutoffs:
        cut_ts = pd.Timestamp(cut)
        raw_bad = raw_clean.copy()
        after_mask = raw_bad.index > cut_ts
        for c in raw_bad.columns:
            raw_bad.loc[after_mask, c] = 1e9

        tbl_bad = build_feature_and_target_tables(raw_bad)
        ta_bad = run_track_a(tbl_bad, fast_mode=fast_mode)
        tb_bad = run_track_b(tbl_bad, fast_mode=fast_mode)
        tc_bad = run_track_c(tbl_bad, tb_bad)

        max_a = 0.0
        for tk in ["A1_Housing_3m", "A2_Housing_6m", "A3_REIT_Bear_3m"]:
            h = track_a_clean[tk]["horizon"]
            dts = track_a_clean[tk]["oos_dates"]
            # Predictions at date t <= cut_ts cannot see any raw data after cut_ts
            # (Note: target y(s) used in training satisfies s + h <= t0 <= cut_ts!)
            pre = dts <= cut_ts
            for m in track_a_clean[tk]["preds"]:
                p1 = track_a_clean[tk]["preds"][m][pre]
                p2 = ta_bad[tk]["preds"][m][pre]
                if len(p1) > 0:
                    max_a = max(max_a, float(np.max(np.abs(p1 - p2))))

        max_b = 0.0
        dts_b = track_b_clean["oos_dates"]
        pre_b = dts_b <= cut_ts
        for s in track_b_clean["net10_map"]:
            w1 = track_b_clean["weights_map"][s][pre_b]
            w2 = tb_bad["weights_map"][s][pre_b]
            r1 = track_b_clean["net10_map"][s][pre_b]
            r2 = tb_bad["net10_map"][s][pre_b]
            if len(r1) > 0:
                max_b = max(max_b, float(np.max(np.abs(w1 - w2))), float(np.max(np.abs(r1 - r2))))

        # Modern ETF pre-cutoff check
        etf_dates = tbl_bad["dates"][np.asarray(tbl_bad["dates"] >= pd.Timestamp("2006-07-31"), dtype=bool)]
        pre_etf = etf_dates <= cut_ts
        for s in track_b_clean["modern_etf"]["net10_map"]:
            r1 = track_b_clean["modern_etf"]["net10_map"][s][pre_etf]
            r2 = tb_bad["modern_etf"]["net10_map"][s][pre_etf]
            if len(r1) > 0:
                max_b = max(max_b, float(np.max(np.abs(r1 - r2))))

        # Track C pre-cutoff check (use date index mapping for each series)
        max_c = 0.0
        # For BW_REIT_PRISM_1m (starts 1999-01 + 36m warmup -> 2002-01..2025-12)
        c_dates_1m = dts_b[36:]
        pre_c1 = c_dates_1m <= cut_ts
        for lbl in ["90", "95"]:
            k = f"BW_REIT_PRISM_1m_{lbl}"
            for arr_k in ["aci_lo", "aci_hi", "garch_lo", "garch_hi", "gauss_lo", "gauss_hi"]:
                a1 = track_c_clean["cells"][k]["arrays"][arr_k][pre_c1]
                a2 = tc_bad["cells"][k]["arrays"][arr_k][pre_c1]
                if len(a1) > 0:
                    max_c = max(max_c, float(np.max(np.abs(a1 - a2))))

        report[cut] = {
            "track_a_max_drift": max_a,
            "track_b_max_drift": max_b,
            "track_c_max_drift": max_c,
            "overall_max_drift": max(max_a, max_b, max_c),
        }
    return report


def main():
    t0 = time.time()
    manifest = write_manifest()
    raw = load_raw_panel()
    tbl = build_feature_and_target_tables(raw)

    print("Running Track A (3 tasks x 8 models, full ML)...")
    track_a = run_track_a(tbl, fast_mode=False)

    print("Running Track B (9 allocators + Modern VNQ/IYR ETF sub-period)...")
    track_b = run_track_b(tbl, fast_mode=False)

    print("Running Track C (12-cell conformal governance)...")
    track_c = run_track_c(tbl, track_b)

    print("Running Dual-Cutoff (2008-12-31, 2018-12-31) Full-ML Hostile Corruption Audit...")
    hostile = run_hostile_corruption_check(
        raw, track_a, track_b, track_c, cutoffs=("2008-12-31", "2018-12-31"), fast_mode=False
    )

    # Persist NPZ for zero-shared-code independent replay
    npz_payload = {
        "track_b_dates": np.array([d.strftime("%Y-%m-%d") for d in track_b["oos_dates"]]),
        "track_b_R_oos": track_b["R_oos"],
        "track_b_rf_oos": track_b["rf_oos"],
        "etf_R_oos": track_b["modern_etf"]["R_oos"],
        "etf_rf_oos": track_b["modern_etf"]["rf_oos"],
    }
    for tk in ["A1_Housing_3m", "A2_Housing_6m", "A3_REIT_Bear_3m"]:
        npz_payload[f"ta_{tk}_y"] = track_a[tk]["y_oos"]
        for m, p in track_a[tk]["preds"].items():
            npz_payload[f"ta_{tk}_p_{m}"] = p
    for s in track_b["weights_map"]:
        npz_payload[f"tb_w_{s}"] = track_b["weights_map"][s]
        npz_payload[f"tb_r10_{s}"] = track_b["net10_map"][s]
        npz_payload[f"tb_r25_{s}"] = track_b["net25_map"][s]
    for s in track_b["modern_etf"]["weights_map"]:
        npz_payload[f"etf_w_{s}"] = track_b["modern_etf"]["weights_map"][s]
        npz_payload[f"etf_r10_{s}"] = track_b["modern_etf"]["net10_map"][s]
    for k, cell in track_c["cells"].items():
        for ak, av in cell["arrays"].items():
            npz_payload[f"tc_{k}_{ak}"] = av

    np.savez_compressed(RES_DIR / "reit_oos.npz", **npz_payload)

    # Build clean JSON summary
    summary = {
        "benchmark": "BW-REALESTATE-REIT-PRISM",
        "authors": "Deen Aslam, Theo Coleman (BespokeWorks AI Ltd)",
        "official_files_count": len(manifest),
        "panel_span": [tbl["dates"][0].strftime("%Y-%m-%d"), tbl["dates"][-1].strftime("%Y-%m-%d")],
        "panel_months": len(tbl["dates"]),
        "runtime_sec": round(time.time() - t0, 2),
        "hostile_corruption": hostile,
        "track_a": {
            "mean_3task": track_a["mean_3task"],
            "tasks": {
                tk: {
                    "n_oos": track_a[tk]["n_oos"],
                    "pos_rate": track_a[tk]["pos_rate"],
                    "oos_start": track_a[tk]["oos_start"],
                    "oos_end": track_a[tk]["oos_end"],
                    "horizon": track_a[tk]["horizon"],
                    "summary": track_a[tk]["summary"],
                }
                for tk in ["A1_Housing_3m", "A2_Housing_6m", "A3_REIT_Bear_3m"]
            },
        },
        "track_b": {
            "n_oos": track_b["n_oos"],
            "oos_start": track_b["oos_start"],
            "oos_end": track_b["oos_end"],
            "summary": track_b["summary"],
            "modern_etf": {
                "n_oos": track_b["modern_etf"]["n_oos"],
                "oos_start": track_b["modern_etf"]["oos_start"],
                "oos_end": track_b["modern_etf"]["oos_end"],
                "summary": track_b["modern_etf"]["summary"],
            },
        },
        "track_c": {
            "mean_aci_err_pp": track_c["mean_aci_err_pp"],
            "mean_garch_err_pp": track_c["mean_garch_err_pp"],
            "mean_gauss_err_pp": track_c["mean_gauss_err_pp"],
            "aci_wins_vs_garch": track_c["aci_wins_vs_garch"],
            "aci_wins_vs_gauss": track_c["aci_wins_vs_gauss"],
            "aci_lobr_wins_or_ties_vs_garch": track_c["aci_lobr_wins_or_ties_vs_garch"],
            "total_cells": track_c["total_cells"],
            "cells": {
                k: {
                    "n_eval": v["n_eval"],
                    "nominal": v["nominal"],
                    "aci": v["aci"],
                    "garch": v["garch"],
                    "gauss": v["gauss"],
                }
                for k, v in track_c["cells"].items()
            },
        },
    }

    with open(RES_DIR / "bw_reit_prism_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== TRACK A: 3-TASK MEAN AUROC & BRIER ===")
    for m, d in sorted(summary["track_a"]["mean_3task"].items(), key=lambda kv: -kv[1]["mean_auroc"]):
        a1 = summary["track_a"]["tasks"]["A1_Housing_3m"]["summary"][m]["auroc"]
        a2 = summary["track_a"]["tasks"]["A2_Housing_6m"]["summary"][m]["auroc"]
        a3 = summary["track_a"]["tasks"]["A3_REIT_Bear_3m"]["summary"][m]["auroc"]
        print(f"  {m:24s} | MeanAUC={d['mean_auroc']:.4f} ({a1:.4f}/{a2:.4f}/{a3:.4f}) | MeanBr={d['mean_brier']:.5f}")

    print("\n=== TRACK B: 27-YR ALLOCATION (10 bps / 25 bps) ===")
    for s, d in sorted(summary["track_b"]["summary"].items(), key=lambda kv: -kv[1]["sharpe_10bps"]):
        print(
            f"  {s:26s} | CAGR={d['cagr']*100:+5.2f}% | Vol={d['vol']*100:4.1f}% | "
            f"SR10={d['sharpe_10bps']:+.3f} | SR25={d['sharpe_25bps']:+.3f} | Cal={d['calmar']:.2f} | "
            f"MaxDD={d['max_dd']*100:5.1f}% | 08GFC={d['dd_08_gfc']*100:5.1f}% | "
            f"20Cov={d['dd_20_covid']*100:5.1f}% | 22Rate={d['dd_22_24_ratefreeze']*100:5.1f}% | JK={d['jk_p_vs_prism']:.4f}"
        )

    print("\n=== TRACK B MODERN ETF (VNQ/IYR, 2006-07..2025-12, ZERO BACKFILL) ===")
    for s, d in sorted(summary["track_b"]["modern_etf"]["summary"].items(), key=lambda kv: -kv[1]["sharpe_10bps"]):
        print(
            f"  {s:26s} | CAGR={d['cagr']*100:+5.2f}% | SR10={d['sharpe_10bps']:+.3f} | "
            f"Cal={d['calmar']:.2f} | MaxDD={d['max_dd']*100:5.1f}% | 22Rate={d['dd_22_24_ratefreeze']*100:5.1f}%"
        )

    print("\n=== TRACK C: 12-CELL CONFORMAL GOVERNANCE ===")
    tc = summary["track_c"]
    print(
        f"  ACI Mean Err = {tc['mean_aci_err_pp']:.2f} pp vs GARCH {tc['mean_garch_err_pp']:.2f} pp "
        f"({tc['aci_wins_vs_garch']}/12 wins) vs Gauss {tc['mean_gauss_err_pp']:.2f} pp ({tc['aci_wins_vs_gauss']}/12 wins)"
    )

    print("\n=== DUAL-CUTOFF HOSTILE CORRUPTION ===")
    for cut, d in hostile.items():
        print(f"  {cut}: max_drift = {d['overall_max_drift']:.6e}")
    print(f"DONE in {summary['runtime_sec']:.1f}s")


if __name__ == "__main__":
    main()
