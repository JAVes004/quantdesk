"""Risk, return and technical indicators computed from daily closing prices."""
from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def daily_returns(prices: pd.DataFrame) -> pd.DataFrame:
    return prices.pct_change(fill_method=None).iloc[1:]


def max_drawdown(r: pd.Series) -> float:
    wealth = (1 + r).cumprod()
    return float((wealth / wealth.cummax() - 1).min())


def drawdown_series(r: pd.Series) -> pd.Series:
    wealth = (1 + r).cumprod()
    return wealth / wealth.cummax() - 1


def risk_table(prices: pd.DataFrame, benchmark: str, rf: float, return_haircut=0.0,
               vol_mult=1.0, annual_fee=0.0, exp_returns: dict | None = None) -> pd.DataFrame:
    """Annualized risk/return statistics for each column, with scenario adjustments.

    Expected return = historical mean daily return x 252  - haircut - fee
    (or, if exp_returns is given, the forward-looking blended estimate - haircut - fee)
    Volatility      = stdev(daily) x sqrt(252) x vol_mult
    """
    rets = daily_returns(prices)
    bench = rets[benchmark]
    rows = []
    for t in prices.columns:
        r = rets[t].dropna()
        if len(r) < 30:
            continue
        hist_mu = r.mean() * TRADING_DAYS
        base_mu = exp_returns.get(t, hist_mu) if exp_returns else hist_mu
        mu = base_mu - return_haircut - annual_fee
        vol = r.std() * np.sqrt(TRADING_DAYS) * vol_mult
        downside = np.sqrt((np.minimum(r, 0) ** 2).mean()) * np.sqrt(TRADING_DAYS) * vol_mult
        a = pd.concat([r, bench], axis=1, join="inner").dropna()
        beta = a.iloc[:, 0].cov(a.iloc[:, 1]) / a.iloc[:, 1].var()
        bench_base = exp_returns.get(benchmark) if exp_returns else None
        bench_mu = (bench_base if bench_base is not None else a.iloc[:, 1].mean() * TRADING_DAYS) - return_haircut
        mdd = max_drawdown(r)
        years = len(r) / TRADING_DAYS
        cagr = (1 + r).prod() ** (1 / years) - 1 if years > 0 else np.nan
        var95 = -np.percentile(r, 5) * vol_mult
        cvar95 = -r[r <= np.percentile(r, 5)].mean() * vol_mult
        rows.append({
            "Ticker": t, "Exp. Return": mu, "Hist. mean return": hist_mu, "CAGR (hist.)": cagr, "Volatility": vol,
            "Sharpe": (mu - rf) / vol, "Sortino": (mu - rf) / downside if downside > 0 else np.nan,
            "Beta": beta, "Alpha (Jensen)": mu - (rf + beta * (bench_mu - rf)),
            "Max Drawdown": mdd, "Calmar": mu / abs(mdd) if mdd < 0 else np.nan,
            "VaR 95% (1d)": var95, "CVaR 95% (1d)": cvar95,
            "Skew": r.skew(), "Excess Kurtosis": r.kurt(),
        })
    return pd.DataFrame(rows).set_index("Ticker")


def rsi(px: pd.Series, n=14) -> pd.Series:
    """Wilder's Relative Strength Index."""
    d = px.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = up / dn.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def macd(px: pd.Series, fast=12, slow=26, signal=9) -> pd.DataFrame:
    line = px.ewm(span=fast, adjust=False).mean() - px.ewm(span=slow, adjust=False).mean()
    sig = line.ewm(span=signal, adjust=False).mean()
    return pd.DataFrame({"MACD": line, "Signal": sig, "Hist": line - sig})


def technicals(prices: pd.DataFrame, benchmark: str) -> pd.DataFrame:
    rows = []
    bench = prices[benchmark].dropna()
    for t in prices.columns:
        if t == benchmark:
            continue
        px = prices[t].dropna()
        if len(px) < 60:
            continue
        last = px.iloc[-1]
        sma50 = px.rolling(50).mean().iloc[-1]
        sma200 = px.rolling(200).mean().iloc[-1] if len(px) >= 200 else np.nan
        mom_12_1 = px.iloc[-22] / px.iloc[-253] - 1 if len(px) > 253 else np.nan
        ret_3m = px.iloc[-1] / px.iloc[-64] - 1 if len(px) > 64 else np.nan
        b6 = bench.iloc[-1] / bench.iloc[-127] - 1 if len(bench) > 127 else np.nan
        s6 = px.iloc[-1] / px.iloc[-127] - 1 if len(px) > 127 else np.nan
        lr = np.log(px).diff().dropna()
        hv20 = lr.tail(20).std() * np.sqrt(TRADING_DAYS)
        hv60 = lr.tail(60).std() * np.sqrt(TRADING_DAYS)
        roll = lr.rolling(20).std().dropna().tail(TRADING_DAYS) * np.sqrt(TRADING_DAYS)
        hv_pct = (roll < hv20).mean() if len(roll) > 20 else np.nan
        hi52 = px.tail(TRADING_DAYS).max()
        m = macd(px).iloc[-1]
        rows.append({
            "Ticker": t, "Price": last, "SMA 50": sma50, "SMA 200": sma200,
            "Above 200d": bool(last > sma200) if np.isfinite(sma200) else False,
            "Golden cross (50>200)": bool(sma50 > sma200) if np.isfinite(sma200) else False,
            "RSI 14": rsi(px).iloc[-1], "MACD hist": m["Hist"],
            "Mom 12-1": mom_12_1, "Return 3m": ret_3m, "Rel. strength 6m": s6 - b6,
            "HV 20d": hv20, "HV 60d": hv60, "HV percentile 1y": hv_pct,
            "% off 52w high": last / hi52 - 1,
        })
    return pd.DataFrame(rows).set_index("Ticker")
