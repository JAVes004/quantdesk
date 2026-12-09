"""Turn metrics into 0-100 factor scores, a composite score, a view and an options idea.

Every mapping below is a deliberate, simple, explainable rule.  Change them to reflect your
own judgment; that is the point of the project.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .market import stock_regime_score

FACTORS = ["Risk-adj. return", "Trend", "Momentum", "Valuation", "Sentiment", "Stability", "Market regime"]

DEFAULT_WEIGHTS = {"Risk-adj. return": 25, "Trend": 15, "Momentum": 15, "Valuation": 15,
                   "Sentiment": 10, "Stability": 10, "Market regime": 10}


def _clip(x):
    return float(np.clip(x, 0, 100)) if x is not None and np.isfinite(x) else np.nan


def factor_scores(risk: pd.Series, tech: pd.Series, fund: dict, sentiment: float,
                  regime_score: float | None = None) -> dict:
    s = {}
    # Sharpe 0 -> 50 ; each +1.0 of Sharpe adds 25 points
    s["Risk-adj. return"] = _clip(50 + 25 * risk["Sharpe"])
    # Price above 200-day average = +50, 50-day above 200-day = +50
    s["Trend"] = 50.0 * bool(tech.get("Above 200d")) + 50.0 * bool(tech.get("Golden cross (50>200)"))
    # 12-month return excluding the last month: 0% -> 50, +/-50% -> 100/0
    s["Momentum"] = _clip(50 + 100 * tech.get("Mom 12-1", np.nan))
    # Valuation: analyst-target upside (0% -> 50, +25% -> 100) blended with PEG (1.75 -> 50)
    parts = []
    tgt, px = fund.get("Analyst Target"), tech.get("Price")
    if tgt and px:
        parts.append(_clip(50 + 200 * (tgt / px - 1)))
    peg = fund.get("PEG")
    if peg is not None and np.isfinite(peg) and peg > 0:
        parts.append(_clip(100 - 40 * (peg - 0.5)))
    s["Valuation"] = float(np.nanmean(parts)) if parts else np.nan
    # Headline sentiment -1..+1 -> 0..100
    s["Sentiment"] = _clip(50 + 50 * sentiment) if sentiment is not None and np.isfinite(sentiment) else np.nan
    # Stability: lower volatility and shallower drawdowns score higher
    vol_part = _clip(100 - 200 * (risk["Volatility"] - 0.15))
    dd_part = _clip(100 + 150 * risk["Max Drawdown"])
    s["Stability"] = float(np.nanmean([vol_part, dd_part]))
    # Market regime, scaled by beta: calm markets help high-beta stocks most, stress hurts them most
    s["Market regime"] = stock_regime_score(regime_score, risk.get("Beta")) if regime_score is not None else np.nan
    return s


def composite(scores: dict, weights: dict) -> float:
    num = den = 0.0
    for f, w in weights.items():
        v = scores.get(f, np.nan)
        if w > 0 and v is not None and np.isfinite(v):
            num += w * v
            den += w
    return num / den if den else np.nan


def view(score: float, buy_th: float, avoid_th: float) -> str:
    if not np.isfinite(score):
        return "n/a"
    return "BUY" if score >= buy_th else ("AVOID" if score < avoid_th else "HOLD")


def options_idea(v: str, iv_hv: float, cheap: float, rich: float) -> str:
    """Direction from the stock view, structure from whether options look cheap or rich.

    Rationale (market-maker P&L):  dPi ~ 1/2 Gamma S^2 (sigma_impl^2 - sigma_real^2) dt.
    If implied < realized, owning options (long gamma) has the edge; if implied > realized,
    selling them does.
    """
    if iv_hv is None or not np.isfinite(iv_hv):
        return "No data"
    if v == "BUY":
        return "Long call" if iv_hv < cheap else ("Cash-secured put" if iv_hv > rich else "Bull call spread")
    if v == "AVOID":
        return "Long put" if iv_hv < cheap else ("Bear call spread" if iv_hv > rich else "Bear put spread")
    if v == "HOLD":
        return "Iron condor" if iv_hv > rich else ("Long straddle" if iv_hv < cheap * 0.85 else "No trade")
    return "No trade"


def rationale(scores: dict) -> str:
    ok = {k: v for k, v in scores.items() if v is not None and np.isfinite(v)}
    if not ok:
        return ""
    ranked = sorted(ok.items(), key=lambda kv: kv[1], reverse=True)
    strong = [f"{k} {v:.0f}" for k, v in ranked[:2] if v >= 55]
    weak = [f"{k} {v:.0f}" for k, v in ranked[::-1][:2] if v < 45]
    txt = []
    if strong:
        txt.append("+ " + ", ".join(strong))
    if weak:
        txt.append("− " + ", ".join(weak))
    return "  ".join(txt)


def score_universe(risk: pd.DataFrame, tech: pd.DataFrame, fundamentals: dict, sentiments: dict,
                   weights: dict, buy_th: float, avoid_th: float, regime_score: float | None = None) -> pd.DataFrame:
    rows = []
    for t in tech.index:
        if t not in risk.index:
            continue
        sc = factor_scores(risk.loc[t], tech.loc[t], fundamentals.get(t, {}), sentiments.get(t, np.nan), regime_score)
        comp = composite(sc, weights)
        rows.append({"Ticker": t, **sc, "Score": comp, "View": view(comp, buy_th, avoid_th),
                     "Why": rationale(sc)})
    return pd.DataFrame(rows).set_index("Ticker") if rows else pd.DataFrame()
