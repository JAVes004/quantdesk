"""All market-data access goes through this file (Yahoo Finance via yfinance).

Every function fails soft: if Yahoo returns nothing, you get an empty result, not a crash.
"""
from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd
import yfinance as yf


def get_prices(tickers: list[str], benchmark: str, period: str = "5y"):
    """Adjusted daily closes. threads=False avoids yfinance's 'database is locked' error."""
    syms = list(dict.fromkeys([t.upper() for t in tickers] + [benchmark.upper()]))
    raw = yf.download(syms, period=period, auto_adjust=True, progress=False, threads=False)
    if raw is None or len(raw) == 0:
        return pd.DataFrame(), syms
    close = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]].rename(columns={"Close": syms[0]})
    if isinstance(close, pd.Series):
        close = close.to_frame(syms[0])
    close = close.dropna(how="all")
    missing = [s for s in syms if s not in close.columns or close[s].notna().sum() < 60]
    close = close.drop(columns=[m for m in missing if m in close.columns])
    return close.ffill(limit=3), missing


INFO_FIELDS = {
    "shortName": "Name", "sector": "Sector", "industry": "Industry", "marketCap": "Market Cap",
    "trailingPE": "P/E (ttm)", "forwardPE": "P/E (fwd)", "trailingPegRatio": "PEG",
    "priceToBook": "P/B", "enterpriseToEbitda": "EV/EBITDA", "freeCashflow": "Free Cash Flow",
    "profitMargins": "Profit Margin", "returnOnEquity": "ROE", "debtToEquity": "Debt/Equity",
    "revenueGrowth": "Revenue Growth", "targetMeanPrice": "Analyst Target",
    "recommendationKey": "Analyst Rating", "numberOfAnalystOpinions": "# Analysts",
    "shortPercentOfFloat": "Short % Float", "currentPrice": "Info Price",
}


def get_fundamentals(ticker: str) -> dict:
    try:
        info = yf.Ticker(ticker).info or {}
    except Exception:
        info = {}
    out = {label: info.get(key) for key, label in INFO_FIELDS.items()}
    if out.get("PEG") is None:
        out["PEG"] = info.get("pegRatio")
    mc, fcf = out.get("Market Cap"), out.get("Free Cash Flow")
    out["FCF Yield"] = fcf / mc if mc and fcf else None
    # Dividend yield as a fraction (Yahoo's own 'dividendYield' field changed units over time,
    # so compute it from the annual dividend and price instead).
    rate, px = info.get("dividendRate"), info.get("currentPrice") or info.get("regularMarketPrice")
    dy = rate / px if rate and px else info.get("trailingAnnualDividendYield")
    out["Dividend Yield"] = float(min(max(dy, 0.0), 0.15)) if isinstance(dy, (int, float)) and dy == dy else 0.0
    return out


def _to_dt(x):
    if x is None:
        return None
    try:
        if isinstance(x, (int, float, np.integer)):
            return datetime.fromtimestamp(int(x), tz=timezone.utc)
        return pd.Timestamp(x).to_pydatetime()
    except Exception:
        return None


def get_news(ticker: str, n: int = 12) -> list[dict]:
    """Recent headlines, normalized across old and new Yahoo news formats."""
    try:
        tk = yf.Ticker(ticker)
        items = tk.get_news(count=n) if hasattr(tk, "get_news") else tk.news
    except Exception:
        items = []
    out = []
    for it in (items or [])[:n]:
        c = it.get("content", it) if isinstance(it, dict) else {}
        title = c.get("title")
        if not title:
            continue
        provider = c.get("provider") or {}
        url = (c.get("canonicalUrl") or {}).get("url") or (c.get("clickThroughUrl") or {}).get("url") or c.get("link")
        out.append({
            "title": title,
            "publisher": provider.get("displayName") if isinstance(provider, dict) else c.get("publisher"),
            "time": _to_dt(c.get("pubDate") or c.get("providerPublishTime")),
            "url": url,
            "summary": c.get("summary") or c.get("description") or "",
        })
    return out


def get_next_earnings(ticker: str):
    try:
        cal = yf.Ticker(ticker).calendar
        if isinstance(cal, dict):
            d = cal.get("Earnings Date")
            if isinstance(d, (list, tuple)) and d:
                d = d[0]
            return pd.Timestamp(d) if d is not None else None
        if isinstance(cal, pd.DataFrame) and "Earnings Date" in cal.index:
            return pd.Timestamp(cal.loc["Earnings Date"].iloc[0])
    except Exception:
        return None
    return None


def get_expiries(ticker: str) -> list[str]:
    try:
        return list(yf.Ticker(ticker).options or [])
    except Exception:
        return []


def get_chain(ticker: str, expiry: str):
    try:
        ch = yf.Ticker(ticker).option_chain(expiry)
        return ch.calls, ch.puts
    except Exception:
        return pd.DataFrame(), pd.DataFrame()


def pick_expiry(expiries: list[str], target_days: int):
    if not expiries:
        return None
    today = pd.Timestamp.today().normalize()
    valid = [e for e in expiries if (pd.Timestamp(e) - today).days >= 5] or expiries
    return min(valid, key=lambda e: abs((pd.Timestamp(e) - today).days - target_days))


def years_to(expiry: str) -> float:
    days = (pd.Timestamp(expiry) - pd.Timestamp.today().normalize()).days
    return max(days, 1) / 365
