"""
BW-REALESTATE-REIT-PRISM: Econometric, Portfolio & Conformal Verification Metrics
Authors: Deen Aslam, Theo Coleman (BespokeWorks AI Ltd)

Includes:
- Fast DeLong exact AUROC variance & two-sided p-value
- Diebold-Mariano (DM) test with Newey-West HAC variance on Brier loss differential
- Expected Calibration Error (ECE, 10 uniform bins)
- Bit-exact drifted transaction-cost monthly portfolio accounting (scalar-loop summation)
- Jobson-Korkie-Memmel (JK) two-sided Sharpe ratio difference test
- Sub-period peak-to-trough drawdown & cumulative return (warning-free under +1e9 corruption)
- Multiplicative Adaptive Conformal Inference (ACI) vs GARCH-EWMA & Static Gaussian
"""
from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np
from scipy import stats


def binary_metrics(y: np.ndarray, p: np.ndarray) -> Dict[str, float]:
    y = np.asarray(y, dtype=np.float64)
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    # Exact AUROC via Mann-Whitney rank statistic
    pos = p[y == 1.0]
    neg = p[y == 0.0]
    if len(pos) == 0 or len(neg) == 0:
        auc = 0.5
    else:
        ranks = stats.rankdata(np.concatenate([pos, neg]))
        r_pos = np.sum(ranks[: len(pos)])
        auc = float((r_pos - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg)))
    brier = float(np.mean((p - y) ** 2))
    ll = float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
    # 10-bin uniform ECE
    ece = 0.0
    n = len(y)
    for b in range(10):
        lo, hi = b / 10.0, (b + 1) / 10.0
        m = (p >= lo) & (p < hi if b < 9 else p <= hi)
        if np.any(m):
            ece += (np.sum(m) / n) * abs(float(np.mean(p[m])) - float(np.mean(y[m])))
    return {"auroc": auc, "brier": brier, "logloss": ll, "ece": float(ece)}


def delong_test(y: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> float:
    """Fast DeLong (1988) / Sun-Xu (2014) exact two-sided p-value for AUROC(p1) vs AUROC(p2)."""
    y = np.asarray(y, dtype=np.int64)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    m, n = len(pos_idx), len(neg_idx)
    if m < 2 or n < 2:
        return 1.0

    def _structural(scores: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
        s_pos = scores[pos_idx]
        s_neg = scores[neg_idx]
        diff = s_pos[:, None] - s_neg[None, :]
        psi = (diff > 0).astype(np.float64) + 0.5 * (diff == 0).astype(np.float64)
        v10 = psi.mean(axis=1)
        v01 = psi.mean(axis=0)
        return float(v10.mean()), v10, v01

    a1, v10_1, v01_1 = _structural(np.asarray(p1, dtype=np.float64))
    a2, v10_2, v01_2 = _structural(np.asarray(p2, dtype=np.float64))
    d10 = v10_1 - v10_2
    d01 = v01_1 - v01_2
    var_diff = float(np.var(d10, ddof=1) / m + np.var(d01, ddof=1) / n)
    if var_diff <= 1e-18:
        return 1.0
    z = (a1 - a2) / math.sqrt(var_diff)
    return float(2.0 * stats.norm.sf(abs(z)))


def dm_brier_test(y: np.ndarray, p1: np.ndarray, p2: np.ndarray, lag: int = 3) -> float:
    """Two-sided Diebold-Mariano test on Brier loss differential with Newey-West HAC variance."""
    y = np.asarray(y, dtype=np.float64)
    e1 = (np.clip(p1, 1e-6, 1.0 - 1e-6) - y) ** 2
    e2 = (np.clip(p2, 1e-6, 1.0 - 1e-6) - y) ** 2
    d = e1 - e2
    T = len(d)
    if T < 10:
        return 1.0
    dm_mean = float(np.mean(d))
    dc = d - dm_mean
    gamma0 = float(np.dot(dc, dc) / T)
    nw = gamma0
    L = min(lag, T // 4)
    for k in range(1, L + 1):
        wk = 1.0 - k / (L + 1.0)
        gk = float(np.dot(dc[k:], dc[:-k]) / T)
        nw += 2.0 * wk * gk
    var_mean = nw / T
    if var_mean <= 1e-18:
        return 1.0
    stat = dm_mean / math.sqrt(var_mean)
    return float(2.0 * stats.norm.sf(abs(stat)))


def apply_drifted_tc_monthly(
    weights: np.ndarray,
    asset_rets: np.ndarray,
    rf_m: np.ndarray,
    tc_bps: float = 10.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Exact drifted-weight monthly portfolio accounting with explicit scalar summation
    for bit-exact 0.000000e+00 hostile future-corruption invariance.
    weights[t] = target risky weights decided at end of month t-1, held during month t.
    Residual cash weight (1 - sum(weights[t])) earns rf_m[t].
    """
    T, N = weights.shape
    w_arr = np.ascontiguousarray(weights, dtype=np.float64)
    r_arr = np.ascontiguousarray(asset_rets, dtype=np.float64)
    rf_arr = np.ascontiguousarray(rf_m, dtype=np.float64)
    tc_rate = float(tc_bps) / 10000.0

    net_rets = np.zeros(T, dtype=np.float64)
    turnovers = np.zeros(T, dtype=np.float64)
    w_prev = np.zeros(N, dtype=np.float64)

    for t in range(T):
        w = w_arr[t]
        to = 0.0
        for i in range(N):
            to += abs(float(w[i]) - float(w_prev[i]))
        turnovers[t] = to

        dot_r = 0.0
        sum_w = 0.0
        for i in range(N):
            wi = float(w[i])
            sum_w += wi
            dot_r += wi * float(r_arr[t, i])
        cash_w = 1.0 - sum_w
        gross = dot_r + cash_w * float(rf_arr[t])
        net = gross - tc_rate * to
        net_rets[t] = net

        denom = 1.0 + gross
        if abs(denom) > 1e-12:
            for i in range(N):
                w_prev[i] = float(w[i]) * (1.0 + float(r_arr[t, i])) / denom
        else:
            for i in range(N):
                w_prev[i] = 0.0

    return net_rets, turnovers


def portfolio_metrics(net_rets: np.ndarray, rf_m: np.ndarray, turnovers: np.ndarray) -> Dict[str, float]:
    r = np.asarray(net_rets, dtype=np.float64)
    rf = np.asarray(rf_m, dtype=np.float64)
    T = len(r)
    ex = r - rf
    with np.errstate(over="ignore", invalid="ignore"):
        wealth = np.cumprod(1.0 + r)
        peak = np.maximum.accumulate(np.concatenate([[1.0], wealth]))[1:]
        dd = wealth / peak - 1.0
        max_dd = float(np.min(dd))
        cagr = float(wealth[-1] ** (12.0 / T) - 1.0) if wealth[-1] > 0 else -1.0
    vol = float(np.std(r, ddof=1) * math.sqrt(12.0))
    ex_std = float(np.std(ex, ddof=1))
    sharpe = float((np.mean(ex) / ex_std) * math.sqrt(12.0)) if ex_std > 1e-12 else 0.0
    down = np.minimum(ex, 0.0)
    down_dev = float(math.sqrt(float(np.mean(down ** 2))))
    sortino = float((np.mean(ex) / down_dev) * math.sqrt(12.0)) if down_dev > 1e-12 else 0.0
    calmar = float(cagr / abs(max_dd)) if abs(max_dd) > 1e-9 else 0.0
    q05 = float(np.quantile(r, 0.05))
    cvar95 = float(np.mean(r[r <= q05])) if np.any(r <= q05) else q05
    ann_to = float(np.mean(turnovers) * 12.0)
    return {
        "cagr": cagr,
        "vol": vol,
        "sharpe": sharpe,
        "sortino": sortino,
        "calmar": calmar,
        "max_dd": max_dd,
        "cvar95": cvar95,
        "ann_turnover": ann_to,
        "final_wealth": float(wealth[-1]),
    }


def subperiod_drawdown(
    net_rets: np.ndarray, dates, start_str: str, end_str: str
) -> Tuple[float, float]:
    mask = (dates >= start_str) & (dates <= end_str)
    if not np.any(mask):
        return 0.0, 0.0
    r = np.asarray(net_rets[mask], dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        w = np.cumprod(1.0 + r)
        pk = np.maximum.accumulate(np.concatenate([[1.0], w]))[1:]
        dd = w / pk - 1.0
        return float(np.min(dd)), float(w[-1] - 1.0)


def jobson_korkie_memmel(r1: np.ndarray, r2: np.ndarray, rf: np.ndarray) -> float:
    """Two-sided Jobson-Korkie-Memmel (2003) p-value for Sharpe(r1) vs Sharpe(r2)."""
    e1 = np.asarray(r1 - rf, dtype=np.float64)
    e2 = np.asarray(r2 - rf, dtype=np.float64)
    T = len(e1)
    if T < 12:
        return 1.0
    s1 = float(np.std(e1, ddof=1))
    s2 = float(np.std(e2, ddof=1))
    if s1 <= 1e-12 or s2 <= 1e-12:
        return 1.0
    sr1 = float(np.mean(e1) / s1)
    sr2 = float(np.mean(e2) / s2)
    rho = float(np.corrcoef(e1, e2)[0, 1])
    theta = (1.0 / T) * (
        2.0 * (1.0 - rho) + 0.5 * (sr1 ** 2 + sr2 ** 2 - 2.0 * sr1 * sr2 * (rho ** 2))
    )
    if theta <= 1e-15:
        return 1.0
    z = (sr1 - sr2) / math.sqrt(theta)
    return float(2.0 * stats.norm.sf(abs(z)))


def evaluate_conformal_cell(
    y_series: np.ndarray,
    alpha: float = 0.10,
    warmup: int = 36,
    gamma: float = 0.08,
    lam_ewma: float = 0.94,
) -> Dict[str, object]:
    """
    Strictly causal 1-step-ahead online conformal risk corridor governance:
    - Multiplicative ACI (Gibbs & Candes 2021) with EWMA scale normalization
    - GARCH-EWMA (RiskMetrics lambda=0.94) Gaussian intervals
    - Static Expanding-Window Gaussian intervals
    """
    y = np.asarray(y_series, dtype=np.float64)
    T = len(y)
    z_nom = float(stats.norm.ppf(1.0 - alpha / 2.0))

    n_eval = T - warmup
    aci_lo = np.zeros(n_eval, dtype=np.float64)
    aci_hi = np.zeros(n_eval, dtype=np.float64)
    garch_lo = np.zeros(n_eval, dtype=np.float64)
    garch_hi = np.zeros(n_eval, dtype=np.float64)
    gauss_lo = np.zeros(n_eval, dtype=np.float64)
    gauss_hi = np.zeros(n_eval, dtype=np.float64)

    # Initialize causal EWMA variance & Multiplicative ACI quantile multiplier on warmup
    init_y = y[:warmup]
    mu_init = float(np.mean(init_y))
    ewma_sig_hist = np.zeros(warmup, dtype=np.float64)
    v_tmp = float(np.var(init_y[: min(12, warmup)], ddof=1)) + 1e-12
    for k in range(warmup):
        ewma_sig_hist[k] = math.sqrt(max(v_tmp, 1e-12))
        mu_k = float(np.mean(init_y[max(0, k - 12) : k])) if k > 0 else 0.0
        v_tmp = lam_ewma * v_tmp + (1.0 - lam_ewma) * ((init_y[k] - mu_k) ** 2)
    ewma_var = v_tmp
    norm_res = list(np.abs(init_y - mu_init) / np.maximum(ewma_sig_hist, 1e-6))
    q_mult = float(np.quantile(norm_res, min(0.995, max(0.05, 1.0 - alpha))))
    q_mult = max(0.5, min(6.0, q_mult))

    for i, t in enumerate(range(warmup, T)):
        hist = y[:t]
        mu_t = float(np.mean(hist[-12:]))  # causal 12m rolling mean
        sig_ewma = math.sqrt(max(ewma_var, 1e-12))
        sig_stat = float(np.std(hist, ddof=1)) + 1e-12
        mu_stat = float(np.mean(hist))

        # 1. Multiplicative ACI
        rad_aci = q_mult * sig_ewma
        aci_lo[i] = mu_t - rad_aci
        aci_hi[i] = mu_t + rad_aci

        # 2. GARCH-EWMA Gaussian
        rad_g = z_nom * sig_ewma
        garch_lo[i] = mu_t - rad_g
        garch_hi[i] = mu_t + rad_g

        # 3. Static Expanding Gaussian
        rad_s = z_nom * sig_stat
        gauss_lo[i] = mu_stat - rad_s
        gauss_hi[i] = mu_stat + rad_s

        # Reveal y[t] ONLY after interval is locked!
        yt = float(y[t])
        miss = 1.0 if (yt < aci_lo[i] or yt > aci_hi[i]) else 0.0
        q_mult = q_mult * math.exp(gamma * (miss - alpha))
        q_mult = max(0.25, min(12.0, q_mult))
        ewma_var = lam_ewma * ewma_var + (1.0 - lam_ewma) * ((yt - mu_t) ** 2)

    y_eval = y[warmup:]
    nom = 1.0 - alpha

    def _summarize(lo: np.ndarray, hi: np.ndarray) -> Dict[str, float]:
        cov = float(np.mean((y_eval >= lo) & (y_eval <= hi)))
        err_pp = abs(cov - nom) * 100.0
        lo_br = float(np.mean(y_eval < lo))
        width = float(np.mean(hi - lo))
        winkler = float(
            np.mean(
                (hi - lo)
                + (2.0 / alpha) * np.maximum(lo - y_eval, 0.0)
                + (2.0 / alpha) * np.maximum(y_eval - hi, 0.0)
            )
        )
        return {
            "cov": cov,
            "err_pp": err_pp,
            "lo_breach": lo_br,
            "width": width,
            "winkler": winkler,
        }

    return {
        "n_eval": int(n_eval),
        "nominal": float(nom),
        "aci": _summarize(aci_lo, aci_hi),
        "garch": _summarize(garch_lo, garch_hi),
        "gauss": _summarize(gauss_lo, gauss_hi),
        "arrays": {
            "y_eval": y_eval,
            "aci_lo": aci_lo,
            "aci_hi": aci_hi,
            "garch_lo": garch_lo,
            "garch_hi": garch_hi,
            "gauss_lo": gauss_lo,
            "gauss_hi": gauss_hi,
        },
    }
