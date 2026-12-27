"""
BW-REALESTATE-REIT-PRISM: Publication-Grade 300-DPI 4-Panel Executive Dashboard
Authors: Deen Aslam, Theo Coleman (BespokeWorks AI Ltd)
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RES_DIR = ROOT / "results"


def build_dashboard():
    with open(RES_DIR / "bw_reit_prism_summary.json", "r", encoding="utf-8") as f:
        s = json.load(f)
    npz = np.load(RES_DIR / "reit_oos.npz", allow_pickle=False)
    dates = pd.to_datetime(npz["track_b_dates"])

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.titlesize": 9.5,
            "axes.titleweight": "bold",
            "axes.edgecolor": "#444444",
            "axes.linewidth": 0.7,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.6), dpi=300)
    fig.patch.set_facecolor("white")

    # Panel A: 27-Yr Real-Estate & Multi-Asset Wealth Across 3 Crises
    ax = axes[0, 0]
    curves = [
        ("BW_REALESTATE_REIT_PRISM", "BW-REALESTATE-REIT-PRISM", "#0b3c5d", 2.2, "-"),
        ("Static_RiskParity_RE", "Static Risk Parity", "#1f78b4", 1.25, "--"),
        ("Classic_60_40", "Classic 60/40", "#6a3d9a", 1.2, "-."),
        ("EqualWeight_RE_Multi", "Equal-Weight RE Multi", "#e67e22", 1.15, ":"),
        ("BuyHold_REIT_VGSIX", "Buy & Hold REITs (VGSIX)", "#c0392b", 1.05, "-"),
    ]
    for key, lbl, col, lw, ls in curves:
        r = npz[f"tb_r10_{key}"]
        w = np.cumprod(1.0 + r)
        d = s["track_b"]["summary"][key]
        ax.plot(dates, w, label=f"{lbl} (SR {d['sharpe_10bps']:+.2f}, DD {d['max_dd']*100:.1f}%)", color=col, lw=lw, ls=ls)

    crises = [
        ("2006-07-01", "2011-06-30", "#f8d7da", "06-11\nSubprime"),
        ("2020-01-01", "2020-12-31", "#fff3cd", "20\nCov"),
        ("2022-01-01", "2024-06-30", "#d6eaf8", "22-24\n7% Rate"),
    ]
    ax.set_yscale("log")
    ylo, yhi = ax.get_ylim()
    for c0, c1, col, txt in crises:
        ax.axvspan(pd.Timestamp(c0), pd.Timestamp(c1), color=col, alpha=0.45, zorder=0)
        mid = pd.Timestamp(c0) + (pd.Timestamp(c1) - pd.Timestamp(c0)) / 2
        ax.text(mid, ylo * 1.08, txt, ha="center", va="bottom", fontsize=6.8, color="#333333", fontweight="bold")
    ax.set_title("A. Track B: 27-Yr Listed REIT & Macro Wealth (10 bps TC)")
    ax.set_ylabel("Cumulative Total Wealth ($1 Start, Log)")
    ax.grid(True, alpha=0.25, ls="--")
    ax.legend(loc="upper left", fontsize=6.7, framealpha=0.92)

    # Panel B: All 9 Allocators Ranked by Net Sharpe (10 bps) with MaxDD & 2008/2022 Shocks
    ax = axes[0, 1]
    tb_sorted = sorted(s["track_b"]["summary"].items(), key=lambda kv: kv[1]["sharpe_10bps"])
    names_b = [k.replace("_", " ") for k, _ in tb_sorted]
    srs = [v["sharpe_10bps"] for _, v in tb_sorted]
    colors_b = ["#0b3c5d" if k == "BW_REALESTATE_REIT_PRISM" else "#5dade2" for k, _ in tb_sorted]
    y_pos = np.arange(len(names_b))
    ax.barh(y_pos, srs, color=colors_b, height=0.66, edgecolor="none")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names_b, fontsize=7.6)
    for idx, (k, v) in enumerate(tb_sorted):
        fw = "bold" if k == "BW_REALESTATE_REIT_PRISM" else "normal"
        txt = f" {v['sharpe_10bps']:+.3f} (DD {v['max_dd']*100:.1f}%, 08:{v['dd_08_gfc']*100:.0f}%, 22:{v['dd_22_24_ratefreeze']*100:.0f}%)"
        ax.text(max(0.0, v["sharpe_10bps"]) + 0.01, idx, txt, va="center", fontsize=6.6, fontweight=fw, color="#1a1a1a")
    ax.set_xlim(0, max(srs) * 1.72)
    ax.set_xlabel("Annualized Net Sharpe Ratio (10 bps TC, 324 OOS Months)")
    ax.set_title("B. Track B: All 9 Real-Estate Allocators (Sharpe, MaxDD & Shocks)")
    ax.grid(True, axis="x", alpha=0.25, ls="--")

    # Panel C: Track A Housing & REIT Drawdown Regime AUROC (3 Tasks x 8 Models)
    ax = axes[1, 0]
    ta_mean = s["track_a"]["mean_3task"]
    ta_sorted = sorted(ta_mean.items(), key=lambda kv: kv[1]["mean_auroc"])
    names_a = [k.replace("_", " ") for k, _ in ta_sorted]
    a1_vals = [s["track_a"]["tasks"]["A1_Housing_3m"]["summary"][k]["auroc"] for k, _ in ta_sorted]
    a2_vals = [s["track_a"]["tasks"]["A2_Housing_6m"]["summary"][k]["auroc"] for k, _ in ta_sorted]
    a3_vals = [s["track_a"]["tasks"]["A3_REIT_Bear_3m"]["summary"][k]["auroc"] for k, _ in ta_sorted]
    yp = np.arange(len(names_a))
    h = 0.25
    ax.barh(yp + h, a1_vals, height=h, color="#0b3c5d", label="US Housing Cooling (h=3m)")
    ax.barh(yp, a2_vals, height=h, color="#2e86c1", label="US Housing Cooling (h=6m)")
    ax.barh(yp - h, a3_vals, height=h, color="#e67e22", label="REIT Bear Drawdown (h=3m)")
    ax.set_yticks(yp)
    ax.set_yticklabels(names_a, fontsize=7.6)
    for i, (k, _) in enumerate(ta_sorted):
        fw = "bold" if k == "BW_REIT_REGIME" else "normal"
        m_auc = ta_mean[k]["mean_auroc"]
        ax.text(max(a1_vals[i], a2_vals[i], a3_vals[i]) + 0.008, i, f"Mean {m_auc:.3f}", va="center", fontsize=6.7, fontweight=fw)
    ax.set_xlim(0.45, 1.04)
    ax.set_xlabel("Out-of-Sample AUROC (Strict Real-Time Lags)")
    ax.set_title("C. Track A: Housing Deceleration & REIT Bear AUROC (8 Models)")
    ax.grid(True, axis="x", alpha=0.25, ls="--")
    ax.legend(loc="lower right", fontsize=6.7, framealpha=0.92)

    # Panel D: Track C 12-Cell Property-Collateral & REIT Conformal Error
    ax = axes[1, 1]
    cell_keys = list(s["track_c"]["cells"].keys())
    short_lbls = [
        k.replace("CaseShiller_1m_", "CS ")
        .replace("VGSIX_REIT_1m_", "VGS ")
        .replace("VNQ_REIT_1m_", "VNQ ")
        .replace("Mortgage30Y_Chg_1m_", "M30 ")
        .replace("BW_REIT_PRISM_1m_", "P1m ")
        .replace("BW_REIT_PRISM_3m_", "P3m ")
        + "%"
        for k in cell_keys
    ]
    aci_e = [s["track_c"]["cells"][k]["aci"]["err_pp"] for k in cell_keys]
    garch_e = [s["track_c"]["cells"][k]["garch"]["err_pp"] for k in cell_keys]
    gauss_e = [s["track_c"]["cells"][k]["gauss"]["err_pp"] for k in cell_keys]
    x = np.arange(len(cell_keys))
    w_bar = 0.27
    ax.bar(x - w_bar, aci_e, width=w_bar, color="#0b3c5d", label=f"Multiplicative ACI (Mean {s['track_c']['mean_aci_err_pp']:.2f} pp)")
    ax.bar(x, garch_e, width=w_bar, color="#e67e22", label=f"GARCH-EWMA (Mean {s['track_c']['mean_garch_err_pp']:.2f} pp)")
    ax.bar(x + w_bar, gauss_e, width=w_bar, color="#95a5a6", label=f"Static Gaussian (Mean {s['track_c']['mean_gauss_err_pp']:.2f} pp)")
    ax.set_xticks(x)
    ax.set_xticklabels(short_lbls, rotation=32, ha="right", fontsize=6.6)
    ax.set_ylabel("|Empirical Coverage - Nominal| (pp, Lower = Better)")
    ax.set_title("D. Track C: 12-Cell Property & REIT Conformal Governance Error")
    ax.grid(True, axis="y", alpha=0.25, ls="--")
    ax.legend(loc="upper right", fontsize=6.9, framealpha=0.92)

    drift_max = max(v["overall_max_drift"] for v in s["hostile_corruption"].values())
    fig.suptitle(
        "BW-REALESTATE-REIT-PRISM: 35-Year Zero-Leakage Housing Cycle, Mortgage-Spread & Listed-REIT Benchmark\n"
        f"Deen Aslam, Theo Coleman (BespokeWorks AI Ltd) | 19 Official FRED/BIS/ETF Files | 324 OOS Mos | Dual Hostile Drift = {drift_max:.6e}",
        fontsize=10.5,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.935])
    out_path = RES_DIR / "bw_reit_prism_dashboard.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved dashboard -> {out_path} ({out_path.stat().st_size} bytes)")


if __name__ == "__main__":
    build_dashboard()
