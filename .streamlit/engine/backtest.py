"""Walk-forward backtest of the trend + momentum part of the signal.

At each month end, using ONLY data available on that date, hold (equally weighted) every
ticker whose price is above its moving average AND whose 12-1 month momentum is positive.
Hold until the next month end.  Uninvested money earns the risk-free rate.  Trading costs
are charged on turnover.  Fundamentals and news are not included because historical
snapshots of them are not available for free.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .metrics import TRADING_DAYS, max_drawdown


def _month_ends(idx: pd.DatetimeIndex) -> pd.DatetimeIndex:
    s = pd.Series(idx, index=idx)
    return pd.DatetimeIndex(s.groupby([idx.year, idx.month]).max().values)


def _monthly_compound(x: pd.Series) -> pd.Series:
    try:
        return (1 + x).resample("ME").prod()      # pandas >= 2.2
    except ValueError:
        return (1 + x).resample("M").prod()       # older pandas


def run(prices: pd.DataFrame, tickers: list[str], benchmark: str, rf=0.04, sma=200,
        mom_lb=252, skip=21, cost_bps=10.0, top_n: int | None = None) -> dict:
    px = prices[tickers].dropna(how="all")
    rets = px.pct_change(fill_method=None).fillna(0.0)
    warm = max(sma, mom_lb + 1)
    rebal = [d for d in _month_ends(px.index) if px.index.get_loc(d) >= warm]
    if len(rebal) < 3:
        return {}
    w = pd.DataFrame(np.nan, index=px.index, columns=tickers)
    holdings_log = []
    for d in rebal:
        hist = px.loc[:d]
        ma = hist.tail(sma).mean()
        mom = hist.iloc[-skip - 1] / hist.iloc[-mom_lb - 1] - 1
        ok = (hist.iloc[-1] > ma) & (mom > 0)
        picks = mom[ok].sort_values(ascending=False)
        if top_n:
            picks = picks.head(top_n)
        row = pd.Series(0.0, index=tickers)
        if len(picks):
            row[picks.index] = 1.0 / len(picks)
        w.loc[d] = row
        holdings_log.append({"Date": d, "Holdings": ", ".join(picks.index) or "(cash)", "N": len(picks)})
    w = w.ffill().fillna(0.0)
    start = rebal[0]
    held = w.shift(1).loc[start:].iloc[1:]
    r = rets.loc[held.index]
    cash_w = 1 - held.sum(axis=1)
    gross = (held * r).sum(axis=1) + cash_w * rf / TRADING_DAYS
    turnover = w.diff().abs().sum(axis=1).shift(1).loc[held.index].fillna(0.0)
    strat = gross - turnover * cost_bps / 1e4
    bench = prices[benchmark].pct_change(fill_method=None).loc[held.index].fillna(0.0)
    ew = rets[tickers].loc[held.index].mean(axis=1)
    curves = pd.DataFrame({"Strategy": (1 + strat).cumprod(), benchmark: (1 + bench).cumprod(),
                           "Equal-weight all": (1 + ew).cumprod()})

    def summarize(x: pd.Series):
        yrs = len(x) / TRADING_DAYS
        cagr = (1 + x).prod() ** (1 / yrs) - 1
        vol = x.std() * np.sqrt(TRADING_DAYS)
        return {"CAGR": cagr, "Volatility": vol, "Sharpe": (x.mean() * TRADING_DAYS - rf) / vol,
                "Max Drawdown": max_drawdown(x), "Best day": x.max(), "Worst day": x.min()}

    table = pd.DataFrame({"Strategy": summarize(strat), benchmark: summarize(bench),
                          "Equal-weight all": summarize(ew)}).T
    table.loc["Strategy", "Avg. turnover / rebalance"] = float(turnover[turnover > 0].mean() if (turnover > 0).any() else 0)
    monthly_excess = _monthly_compound(strat) - _monthly_compound(bench)
    return {"curves": curves, "table": table, "log": pd.DataFrame(holdings_log),
            "hit_rate": float((monthly_excess > 0).mean()), "start": held.index[0], "end": held.index[-1],
            "daily": strat}
