"""Headline sentiment with VADER, extended with finance-specific words.

VADER scores text from -1 (very negative) to +1 (very positive).  Out of the box it does not
know that "downgrade" or "misses estimates" is bad news, so we add a small finance lexicon.
"""
from __future__ import annotations

import re

import numpy as np

FINANCE_LEXICON = {
    "beat": 2.0, "beats": 2.0, "tops": 1.5, "surge": 2.5, "surges": 2.5, "soar": 2.5, "soars": 2.5,
    "rally": 2.0, "rallies": 2.0, "jump": 1.5, "jumps": 1.5, "record": 1.5, "upgrade": 2.5,
    "upgraded": 2.5, "outperform": 2.0, "bullish": 2.5, "buyback": 1.5, "raises": 1.5,
    "growth": 1.0, "profit": 1.2, "breakthrough": 2.0, "approval": 1.8, "approved": 1.8,
    "miss": -2.0, "misses": -2.0, "missed": -2.0, "plunge": -3.0, "plunges": -3.0, "tumble": -2.5,
    "tumbles": -2.5, "slump": -2.5, "sinks": -2.0, "falls": -1.5, "drop": -1.5, "drops": -1.5,
    "downgrade": -2.5, "downgraded": -2.5, "underperform": -2.0, "bearish": -2.5, "lawsuit": -2.0,
    "probe": -1.8, "investigation": -1.8, "recall": -2.0, "layoffs": -1.5, "cuts": -1.2,
    "warning": -1.8, "warns": -1.8, "bankruptcy": -3.5, "fraud": -3.5, "selloff": -2.5,
    "tariff": -1.0, "tariffs": -1.0, "loss": -1.5, "losses": -1.5, "decline": -1.5,
}

try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    _analyzer = SentimentIntensityAnalyzer()
    _analyzer.lexicon.update(FINANCE_LEXICON)
    ENGINE = "VADER + finance lexicon"
except Exception:  # package missing: fall back to the finance word list alone
    _analyzer = None
    ENGINE = "finance word list (install vaderSentiment for full model)"


def score_text(text: str) -> float:
    if not text:
        return 0.0
    if _analyzer is not None:
        return float(_analyzer.polarity_scores(text)["compound"])
    words = re.findall(r"[a-z]+", text.lower())
    s = sum(FINANCE_LEXICON.get(w, 0.0) for w in words)
    return float(np.tanh(s / 4))


def score_headlines(news: list[dict]) -> tuple[float, list[dict]]:
    """Average sentiment of headlines (title + summary), plus each scored item."""
    scored = []
    for n in news:
        s = score_text(f"{n['title']}. {n.get('summary', '')[:300]}")
        scored.append({**n, "sentiment": s})
    avg = float(np.mean([x["sentiment"] for x in scored])) if scored else np.nan
    return avg, scored
