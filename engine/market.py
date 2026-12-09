"""Market regime: is the overall market calm (risk-on) or stressed (risk-off)?

Inputs (free from Yahoo):
    ^VIX  - expected 30-day S&P 500 volatility ("fear gauge")
    ^TNX  - 10-year Treasury yield (quoted in %)
    ^IRX  - 13-week Treasury bill yield (quoted in %) -> live risk-free rate
    SPY   - S&P 500 ETF, compared with its 200-day average

Each input is mapped to 0-100 (100 = calm / healthy) and averaged into a regime score.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import yfinance as yf

SYMBOLS = {"vix": "^VIX", "tnx": "^TNX", "irx": "^IRX"}


def _clip(x):
    return float(np.clip(x, 0, 100))


def get_market_series(period: str = "2y") -> pd.DataFrame:
    try:
        raw = yf.download(list(SYMBOLS.values()), period=period, auto_adjust=False, progress=False, threads=False)
        close = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw
        return close.rename(columns={v: k for k, v in SYMBOLS.items()}).ffill()
    except Exception:
        return pd.DataFrame()


def regime(market: pd.DataFrame, bench_prices: pd.Series) -> dict:
    """Return the regime score (0-100), its parts, and the raw readings."""
    out = {"parts": {}, "readings": {}}
    if market is not None and not market.empty:
        if "vix" in market and market["vix"].notna().any():
            vix = float(market["vix"].dropna().iloc[-1])
            out["readings"]["VIX"] = vix
            # VIX 12 or lower -> 100 (calm) ; 35 or higher -> 0 (crisis)
            out["parts"]["Volatility (VIX)"] = _clip((35 - vix) / (35 - 12) * 100)
        if "tnx" in market and market["tnx"].notna().any():
            out["readings"]["10y yield"] = float(market["tnx"].dropna().iloc[-1]) / 100
        if "irx" in market and market["irx"].notna().any():
            out["readings"]["3m T-bill"] = float(market["irx"].dropna().iloc[-1]) / 100
        if "10y yield" in out["readings"] and "3m T-bill" in out["readings"]:
            spread = out["readings"]["10y yield"] - out["readings"]["3m T-bill"]
            out["readings"]["Curve 10y-3m"] = spread
            # +1.5 pts or steeper -> 100 ; inverted by 1.5 pts -> 0 (inversions have preceded recessions)
            out["parts"]["Yield curve"] = _clip(50 + 50 * spread / 0.015)
    b = bench_prices.dropna()
    if len(b) >= 200:
        gap = b.iloc[-1] / b.rolling(200).mean().iloc[-1] - 1
        out["readings"]["Market vs 200d"] = float(gap)
        # 10 % above the 200-day average -> 100 ; 10 % below -> 0
        out["parts"]["Market trend"] = _clip(50 + 500 * gap)
    score = float(np.mean(list(out["parts"].values()))) if out["parts"] else 50.0
    out["score"] = score
    out["label"] = "RISK-ON" if score >= 65 else ("RISK-OFF" if score < 40 else "NEUTRAL")
    # Suggested share of capital in stocks: 50 % in the worst regime, 100 % in the best
    out["equity_allocation"] = 0.5 + 0.5 * score / 100
    return out


def stock_regime_score(regime_score: float, beta: float) -> float:
    """High-beta stocks gain most in calm markets and lose most in stressed ones."""
    if beta is None or not np.isfinite(beta):
        beta = 1.0
    return _clip(50 + (regime_score - 50) * beta)
