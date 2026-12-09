"""Black-Scholes pricing, Greeks, implied volatility and multi-leg option strategies.

Units used throughout (per share, like an option quote):
    S, K   : dollars          T     : years
    r, q   : annual, continuous   sigma : annual volatility (0.20 = 20 %)
    vega   : $ per 1 vol point   theta : $ per calendar day   rho : $ per 1 rate point
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm

MIN_T = 1e-9


def _d1_d2(S, K, T, r, sigma, q=0.0):
    S, K, T, sigma = (np.asarray(x, dtype=float) for x in (S, K, T, sigma))
    T = np.maximum(T, MIN_T)
    sigma = np.maximum(sigma, 1e-9)
    vsqrt = sigma * np.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / vsqrt
    return d1, d1 - vsqrt, T


def bs_price(S, K, T, r, sigma, kind="call", q=0.0):
    """Black-Scholes(-Merton) price. At T=0 returns intrinsic value."""
    S_, K_, T_ = (np.asarray(x, dtype=float) for x in (S, K, T))
    d1, d2, Tc = _d1_d2(S, K, T, r, sigma, q)
    if kind == "call":
        px = S_ * np.exp(-q * Tc) * norm.cdf(d1) - K_ * np.exp(-r * Tc) * norm.cdf(d2)
        intrinsic = np.maximum(S_ - K_, 0.0)
    else:
        px = K_ * np.exp(-r * Tc) * norm.cdf(-d2) - S_ * np.exp(-q * Tc) * norm.cdf(-d1)
        intrinsic = np.maximum(K_ - S_, 0.0)
    return np.where(T_ <= MIN_T, intrinsic, px)


def bs_greeks(S, K, T, r, sigma, kind="call", q=0.0) -> dict:
    S_ = np.asarray(S, dtype=float)
    K_ = np.asarray(K, dtype=float)
    sig = np.asarray(sigma, dtype=float)
    d1, d2, T_ = _d1_d2(S, K, T, r, sigma, q)
    pdf = norm.pdf(d1)
    disc_q, disc_r = np.exp(-q * T_), np.exp(-r * T_)
    gamma = disc_q * pdf / (S_ * sig * np.sqrt(T_))
    vega = S_ * disc_q * pdf * np.sqrt(T_) / 100
    common_theta = -S_ * disc_q * pdf * sig / (2 * np.sqrt(T_))
    if kind == "call":
        delta = disc_q * norm.cdf(d1)
        theta = (common_theta - r * K_ * disc_r * norm.cdf(d2) + q * S_ * disc_q * norm.cdf(d1)) / 365
        rho = K_ * T_ * disc_r * norm.cdf(d2) / 100
    else:
        delta = disc_q * (norm.cdf(d1) - 1)
        theta = (common_theta + r * K_ * disc_r * norm.cdf(-d2) - q * S_ * disc_q * norm.cdf(-d1)) / 365
        rho = -K_ * T_ * disc_r * norm.cdf(-d2) / 100
    return {"price": bs_price(S, K, T, r, sigma, kind, q), "delta": delta, "gamma": gamma,
            "vega": vega, "theta": theta, "rho": rho}


def implied_vol(price, S, K, T, r, kind="call", q=0.0) -> float:
    """Volatility that makes Black-Scholes match an observed price (NaN if impossible)."""
    if not np.isfinite(price) or price <= 0 or T <= 0:
        return np.nan
    Sq, Kr = S * np.exp(-q * T), K * np.exp(-r * T)
    intrinsic = max(Sq - Kr, 0) if kind == "call" else max(Kr - Sq, 0)
    upper = Sq if kind == "call" else Kr
    if price <= intrinsic + 1e-8 or price >= upper:
        return np.nan
    f = lambda s: float(bs_price(S, K, T, r, s, kind, q)) - price
    try:
        return brentq(f, 1e-4, 5.0, xtol=1e-8)
    except ValueError:
        return np.nan


def expected_move(S, iv, T):
    """One-standard-deviation move implied by the option market: S * IV * sqrt(T)."""
    return S * iv * np.sqrt(T)


# ---------------------------------------------------------------- option chains
def clean_chain(df: pd.DataFrame, S: float, T: float, r: float, kind: str, q: float = 0.0) -> pd.DataFrame:
    """Add mid price, our own implied vol (from the mid) and Greeks to a raw Yahoo chain.
    q = continuous dividend yield (KO, XOM, JPM... pay dividends, which lowers call values)."""
    if df is None or len(df) == 0:
        return pd.DataFrame()
    d = df.copy()
    for c in ("bid", "ask", "lastPrice", "impliedVolatility", "volume", "openInterest"):
        if c not in d:
            d[c] = np.nan
    d[["bid", "ask", "lastPrice"]] = d[["bid", "ask", "lastPrice"]].fillna(0.0)
    two_sided = (d["bid"] > 0) & (d["ask"] > 0)
    d["mid"] = np.where(two_sided, (d["bid"] + d["ask"]) / 2, d["lastPrice"])
    d["spread %"] = np.where(two_sided & (d["mid"] > 0), (d["ask"] - d["bid"]) / d["mid"], np.nan)
    d["iv"] = [implied_vol(p, S, k, T, r, kind, q) for p, k in zip(d["mid"], d["strike"])]
    yahoo_iv = d["impliedVolatility"].where(d["impliedVolatility"].between(0.03, 3.0))
    d["iv"] = d["iv"].where(d["iv"].between(0.03, 3.0), yahoo_iv)
    d = d[d["iv"].notna() & (d["mid"] > 0)].copy()
    if d.empty:
        return d
    g = bs_greeks(S, d["strike"].values, T, r, d["iv"].values, kind, q)
    for k in ("delta", "gamma", "vega", "theta"):
        d[k] = g[k]
    d["bs price"] = g["price"]
    d["moneyness"] = d["strike"] / S
    d["q"] = q
    return d.reset_index(drop=True)


def atm_iv(calls: pd.DataFrame, puts: pd.DataFrame, S: float) -> float:
    """Average implied vol of the call and put closest to the money."""
    ivs = []
    for d in (calls, puts):
        if d is not None and len(d):
            ivs.append(d.iloc[(d["strike"] - S).abs().argmin()]["iv"])
    return float(np.mean(ivs)) if ivs else np.nan


def pick_by_delta(chain: pd.DataFrame, target_delta: float) -> pd.Series | None:
    if chain is None or chain.empty:
        return None
    return chain.iloc[(chain["delta"] - target_delta).abs().argmin()]


# ---------------------------------------------------------------- strategies
STRATEGIES = {
    "Long call": "Bullish. Pay premium, unlimited upside. Best when IV is cheap.",
    "Bull call spread": "Bullish. Buy ~50Δ call, sell ~25Δ call. Cheaper, capped upside.",
    "Cash-secured put": "Bullish/neutral. Sell ~30Δ put, collect rich premium; may buy shares at strike.",
    "Covered call": "Neutral/mild bull. Own 100 shares, sell ~30Δ call for income.",
    "Long put": "Bearish. Pay premium, profit if stock falls. Best when IV is cheap.",
    "Bear put spread": "Bearish. Buy ~50Δ put, sell ~25Δ put. Cheaper, capped payoff.",
    "Bear call spread": "Bearish/neutral. Sell ~30Δ call, buy ~15Δ call. Collect rich premium.",
    "Long straddle": "Long volatility. Buy ATM call + put; profits from a big move either way.",
    "Iron condor": "Short volatility. Sell 20Δ put & call, buy 10Δ wings. Profits if stock stays in range.",
}


def _leg(kind, row, qty):
    return {"kind": kind, "strike": float(row["strike"]), "qty": qty,
            "price": float(row["mid"]), "iv": float(row["iv"]), "q": float(row.get("q", 0.0))}


def build_strategy(name: str, calls: pd.DataFrame, puts: pd.DataFrame, S: float) -> list[dict]:
    """Return legs (qty>0 long, qty<0 short, per share) for a named strategy from a cleaned chain."""
    c = lambda d: pick_by_delta(calls, d)
    p = lambda d: pick_by_delta(puts, d)
    stock = {"kind": "stock", "strike": 0.0, "qty": 1, "price": S, "iv": 0.0}
    try:
        if name == "Long call":
            return [_leg("call", c(0.50), 1)]
        if name == "Bull call spread":
            lo, hi = c(0.50), c(0.25)
            if hi["strike"] <= lo["strike"]:
                hi = calls[calls["strike"] > lo["strike"]].iloc[0]
            return [_leg("call", lo, 1), _leg("call", hi, -1)]
        if name == "Cash-secured put":
            return [_leg("put", p(-0.30), -1)]
        if name == "Covered call":
            return [stock, _leg("call", c(0.30), -1)]
        if name == "Long put":
            return [_leg("put", p(-0.50), 1)]
        if name == "Bear put spread":
            hi, lo = p(-0.50), p(-0.25)
            if lo["strike"] >= hi["strike"]:
                lo = puts[puts["strike"] < hi["strike"]].iloc[-1]
            return [_leg("put", hi, 1), _leg("put", lo, -1)]
        if name == "Bear call spread":
            lo, hi = c(0.30), c(0.15)
            if hi["strike"] <= lo["strike"]:
                hi = calls[calls["strike"] > lo["strike"]].iloc[0]
            return [_leg("call", lo, -1), _leg("call", hi, 1)]
        if name == "Long straddle":
            k = calls.iloc[(calls["strike"] - S).abs().argmin()]["strike"]
            pr = puts.iloc[(puts["strike"] - k).abs().argmin()]
            return [_leg("call", calls[calls["strike"] == k].iloc[0], 1), _leg("put", pr, 1)]
        if name == "Iron condor":
            sp, lp, sc, lc = p(-0.20), p(-0.10), c(0.20), c(0.10)
            if lp["strike"] >= sp["strike"]:
                lp = puts[puts["strike"] < sp["strike"]].iloc[-1]
            if lc["strike"] <= sc["strike"]:
                lc = calls[calls["strike"] > sc["strike"]].iloc[0]
            return [_leg("put", lp, 1), _leg("put", sp, -1), _leg("call", sc, -1), _leg("call", lc, 1)]
    except (IndexError, TypeError, KeyError):
        return []
    return []


def strategy_value(legs, S, T_left, r):
    """Mark-to-model value of the position (per share) for stock prices S with T_left years remaining."""
    S = np.asarray(S, dtype=float)
    v = np.zeros_like(S)
    for lg in legs:
        if lg["kind"] == "stock":
            v = v + lg["qty"] * S
        else:
            v = v + lg["qty"] * bs_price(S, lg["strike"], T_left, r, lg["iv"], lg["kind"], lg.get("q", 0.0))
    return v


def strategy_cost(legs):
    """Net debit (>0) or credit (<0) to open the position, per share."""
    return float(sum(lg["qty"] * lg["price"] for lg in legs))


def strategy_pnl(legs, S, T_left, r):
    return strategy_value(legs, S, T_left, r) - strategy_cost(legs)


def strategy_greeks(legs, S, T, r):
    out = {"delta": 0.0, "gamma": 0.0, "vega": 0.0, "theta": 0.0}
    for lg in legs:
        if lg["kind"] == "stock":
            out["delta"] += lg["qty"]
            continue
        g = bs_greeks(S, lg["strike"], T, r, lg["iv"], lg["kind"], lg.get("q", 0.0))
        for k in out:
            out[k] += lg["qty"] * float(g[k])
    return out


def strategy_stats(legs, S0, T, r, sigma) -> dict:
    """Max profit/loss, breakevens and risk-neutral probability of profit at expiry."""
    if not legs:
        return {}
    grid = np.linspace(0.01 * S0, 3.0 * S0, 6001)
    pnl = strategy_pnl(legs, grid, 0.0, r)
    slope_hi = pnl[-1] - pnl[-2]
    max_profit = np.inf if slope_hi > 1e-9 else pnl.max()
    max_loss = -np.inf if slope_hi < -1e-9 else pnl.min()
    sign = np.sign(pnl)
    idx = np.where(np.diff(sign) != 0)[0]
    breakevens = [float(grid[i] - pnl[i] * (grid[i + 1] - grid[i]) / (pnl[i + 1] - pnl[i])) for i in idx]
    # lognormal terminal distribution (risk-neutral, using the position's vol)
    q = max((lg.get("q", 0.0) for lg in legs), default=0.0)
    m = np.log(S0) + (r - q - 0.5 * sigma**2) * T
    s = sigma * np.sqrt(max(T, MIN_T))
    cdf = norm.cdf((np.log(grid) - m) / s)
    prob = np.diff(cdf)
    profitable = ((pnl[:-1] + pnl[1:]) / 2) > 0
    pop = float(prob[profitable].sum())
    exp_pnl = float((((pnl[:-1] + pnl[1:]) / 2) * prob).sum())
    return {"max_profit": max_profit, "max_loss": max_loss, "breakevens": breakevens,
            "pop": pop, "expected_pnl": exp_pnl}
