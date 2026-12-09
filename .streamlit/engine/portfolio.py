"""Portfolio construction: equal weight, inverse volatility, minimum variance, maximum Sharpe."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .metrics import TRADING_DAYS


def inputs(prices: pd.DataFrame, tickers: list[str], haircut=0.0, vol_mult=1.0, fee=0.0):
    r = prices[tickers].pct_change(fill_method=None).dropna()
    mu = r.mean() * TRADING_DAYS - haircut - fee
    cov = r.cov() * TRADING_DAYS * vol_mult**2
    return mu, cov


def stats(w, mu, cov, rf):
    w = np.asarray(w)
    ret = float(w @ mu)
    vol = float(np.sqrt(w @ cov @ w))
    return {"Exp. Return": ret, "Volatility": vol, "Sharpe": (ret - rf) / vol if vol > 0 else np.nan}


def risk_contribution(w, cov):
    w = np.asarray(w)
    port_var = w @ cov @ w
    return w * (cov @ w) / port_var


def _solve(obj, n, max_w, extra=()):
    cons = [{"type": "eq", "fun": lambda w: w.sum() - 1}, *extra]
    res = minimize(obj, np.full(n, 1 / n), method="SLSQP", bounds=[(0, max_w)] * n,
                   constraints=cons, options={"maxiter": 500, "ftol": 1e-12})
    w = np.clip(res.x, 0, None)
    return w / w.sum()


def weights(method: str, mu: pd.Series, cov: pd.DataFrame, rf: float, max_w: float = 1.0) -> np.ndarray:
    n = len(mu)
    max_w = max(max_w, 1 / n + 1e-9)
    C, m = cov.values, mu.values
    if method == "Equal weight":
        return np.full(n, 1 / n)
    if method == "Inverse volatility":
        iv = 1 / np.sqrt(np.diag(C))
        w = iv / iv.sum()
        return w if w.max() <= max_w + 1e-9 else _solve(lambda x: ((x - w) ** 2).sum(), n, max_w)
    if method == "Minimum variance":
        return _solve(lambda w: w @ C @ w, n, max_w)
    if method == "Maximum Sharpe":
        return _solve(lambda w: -(w @ m - rf) / np.sqrt(w @ C @ w), n, max_w)
    raise ValueError(method)


def frontier(mu: pd.Series, cov: pd.DataFrame, max_w=1.0, points=25) -> pd.DataFrame:
    n = len(mu)
    max_w = max(max_w, 1 / n + 1e-9)
    C, m = cov.values, mu.values
    w_min = _solve(lambda w: w @ C @ w, n, max_w)
    lo = float(w_min @ m)
    hi = float(_solve(lambda w: -(w @ m), n, max_w) @ m)
    out = []
    for target in np.linspace(lo, hi, points):
        w = _solve(lambda w: w @ C @ w, n, max_w,
                   extra=({"type": "eq", "fun": lambda w, t=target: w @ m - t},))
        out.append({"Exp. Return": float(w @ m), "Volatility": float(np.sqrt(w @ C @ w))})
    return pd.DataFrame(out)


def random_portfolios(mu, cov, rf, n=2500, seed=7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    W = rng.dirichlet(np.ones(len(mu)) * 0.7, n)
    ret = W @ mu.values
    vol = np.sqrt(np.einsum("ij,jk,ik->i", W, cov.values, W))
    return pd.DataFrame({"Exp. Return": ret, "Volatility": vol, "Sharpe": (ret - rf) / vol})
