"""Forward-looking estimates: volatility forecast, blended expected return, price ranges,
portfolio Monte Carlo and historical crisis replay.

Why not just use the historical average return?  It is very noisy.  With 30 % volatility
and 5 years of data, the standard error of the average is 30 % / sqrt(5) = 13 % per year,
so a stock that "returned 40 %" could easily have a true expected return of 15 %.
Professionals therefore blend several estimates.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .metrics import TRADING_DAYS

CRISES = {
    "2018 Q4 selloff": ("2018-09-20", "2018-12-24"),
    "2020 COVID crash": ("2020-02-19", "2020-03-23"),
    "2022 rate shock": ("2022-01-03", "2022-10-12"),
}


# ------------------------------------------------------------------ volatility
def ewma_vol(prices: pd.Series, lam: float = 0.94) -> float:
    """RiskMetrics exponentially weighted volatility (annualized). Recent days count more."""
    r = np.log(prices.dropna()).diff().dropna().values
    if len(r) < 20:
        return np.nan
    var = r[:20].var()
    for x in r[20:]:
        var = lam * var + (1 - lam) * x * x
    return float(np.sqrt(var * TRADING_DAYS))


# ------------------------------------------------------------------ expected return
def expected_return_parts(hist_mu: float, beta: float, rf: float, erp: float,
                          price: float, target: float | None, years: float, vol: float) -> dict:
    """Three estimates of next-year return plus the noise in the historical one."""
    parts = {"Historical": hist_mu,
             "CAPM": rf + (beta if np.isfinite(beta) else 1.0) * erp,
             "Analyst target": float(np.clip(target / price - 1, -0.5, 0.5)) if target and price else np.nan}
    parts["Hist. std error"] = vol / np.sqrt(years) if years > 0 else np.nan
    return parts


def blend(parts: dict, weights: dict) -> float:
    num = den = 0.0
    for k, w in weights.items():
        v = parts.get(k, np.nan)
        if w > 0 and v is not None and np.isfinite(v):
            num += w * v
            den += w
    return num / den if den else np.nan


# ------------------------------------------------------------------ price ranges
def price_range(S: float, mu: float, sigma: float, years: float = 1.0, z=1.645) -> dict:
    """Lognormal model: median and 90 % range for the price after `years`."""
    drift = (mu - 0.5 * sigma**2) * years
    sd = sigma * np.sqrt(years)
    return {"median": S * np.exp(drift), "low": S * np.exp(drift - z * sd), "high": S * np.exp(drift + z * sd)}


def price_cone(S: float, mu: float, sigma: float, days: int = 252) -> pd.DataFrame:
    t = np.arange(0, days + 1) / TRADING_DAYS
    drift = (mu - 0.5 * sigma**2) * t
    sd = sigma * np.sqrt(t)
    return pd.DataFrame({"p05": S * np.exp(drift - 1.645 * sd), "p25": S * np.exp(drift - 0.674 * sd),
                         "p50": S * np.exp(drift), "p75": S * np.exp(drift + 0.674 * sd),
                         "p95": S * np.exp(drift + 1.645 * sd)})


# ------------------------------------------------------------------ portfolio Monte Carlo
def monte_carlo(prices: pd.DataFrame, weights: dict, exp_returns: dict, vol_mult: float = 1.0,
                cash_weight: float = 0.0, rf: float = 0.04, days: int = TRADING_DAYS,
                n_paths: int = 2000, block: int = 5, seed: int = 11) -> dict:
    """Block-bootstrap simulation of portfolio value.

    Real historical days are re-sampled (in 5-day blocks) so fat tails, crash days and the
    correlation between stocks are kept.  Each stock's returns are re-centred on its expected
    return and scaled by the scenario volatility multiplier.
    """
    tick = [t for t in weights if weights[t] > 0 and t in prices]
    r = prices[tick].pct_change(fill_method=None).dropna()
    if len(r) < 60 or not tick:
        return {}
    w = np.array([weights[t] for t in tick])
    adj = (r - r.mean()) * vol_mult + pd.Series({t: exp_returns.get(t, r[t].mean() * TRADING_DAYS) / TRADING_DAYS for t in tick})
    port = adj.values @ w + cash_weight * rf / TRADING_DAYS
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(days / block))
    starts = rng.integers(0, len(port) - block, size=(n_paths, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)).reshape(n_paths, -1)[:, :days]
    daily = port[idx]
    paths = np.cumprod(1 + daily, axis=1)
    paths = np.hstack([np.ones((n_paths, 1)), paths])
    end = paths[:, -1] - 1
    pct = np.percentile(paths, [5, 25, 50, 75, 95], axis=0)
    worst5 = end[end <= np.percentile(end, 5)]
    return {"bands": pd.DataFrame(pct.T, columns=["p05", "p25", "p50", "p75", "p95"]),
            "terminal": end,
            "stats": {"Median 1y return": float(np.median(end)), "Mean 1y return": float(end.mean()),
                      "P(any loss)": float((end < 0).mean()), "P(loss > 10%)": float((end < -0.10).mean()),
                      "P(loss > 20%)": float((end < -0.20).mean()),
                      "1y VaR 95%": float(-np.percentile(end, 5)), "1y CVaR 95%": float(-worst5.mean())}}


# ------------------------------------------------------------------ crisis replay
def crisis_replay(long_prices: pd.DataFrame, weights: dict, benchmark: str) -> pd.DataFrame:
    """Buy-and-hold return of today's weights through past market crises.
    Stocks that did not trade yet are left out and the rest re-weighted (noted in 'Coverage')."""
    rows = []
    for name, (a, b) in CRISES.items():
        win = long_prices.loc[a:b]
        if len(win) < 5:
            rows.append({"Crisis": name, "Portfolio": np.nan, benchmark: np.nan, "Coverage": "no data"})
            continue
        avail = {t: w for t, w in weights.items() if w > 0 and t in win and win[t].notna().iloc[0] and win[t].notna().iloc[-1]}
        tot = sum(avail.values())
        port = sum(w / tot * (win[t].iloc[-1] / win[t].iloc[0] - 1) for t, w in avail.items()) if tot else np.nan
        bench = win[benchmark].iloc[-1] / win[benchmark].iloc[0] - 1 if benchmark in win else np.nan
        # worst peak-to-trough inside the window for the portfolio (daily re-weighted path)
        if tot:
            pr = win[list(avail)].pct_change(fill_method=None).fillna(0) @ (np.array(list(avail.values())) / tot)
            wealth = (1 + pr).cumprod()
            dd = float((wealth / wealth.cummax() - 1).min())
        else:
            dd = np.nan
        missing = [t for t, w in weights.items() if w > 0 and t not in avail]
        rows.append({"Crisis": name, "Window": f"{a} → {b}", "Portfolio": port, benchmark: bench,
                     "Portfolio worst drawdown": dd, "vs benchmark": port - bench if np.isfinite(port) and np.isfinite(bench) else np.nan,
                     "Coverage": f"{100 * tot / sum(w for w in weights.values() if w > 0):.0f}% of weight"
                                 + (f" (no history: {', '.join(missing)})" if missing else "")})
    return pd.DataFrame(rows).set_index("Crisis")
