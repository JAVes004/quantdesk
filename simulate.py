"""Market-maker delta-hedging simulator.

A dealer trades one call at a price built from IMPLIED volatility, then re-hedges with
delta shares while the stock actually moves with REALIZED volatility.  Over each step:

    dPi  ~  1/2 * Gamma * S^2 * (sigma_impl^2 * dt  -  (dS/S)^2)        (short option, hedged)

so the short-option dealer earns theta when the stock is calmer than implied, and loses
on re-hedging (buy high / sell low) when it moves more.  A long option flips every sign.
"""
from __future__ import annotations

import numpy as np

from .options import bs_greeks, bs_price


def hedge_simulation(S0=100.0, K=100.0, T=1.0, r=0.05, sigma_impl=0.20, sigma_real=0.20,
                     n_paths=2000, rehedge_every=1, spread=0.10, position="short",
                     cost_bps=0.0, mu=None, seed=35, steps_per_year=252) -> dict:
    n_steps = max(int(round(T * steps_per_year)), 1)
    dt = T / n_steps
    mu = r if mu is None else mu
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n_paths, n_steps))
    log_ret = (mu - 0.5 * sigma_real**2) * dt + sigma_real * np.sqrt(dt) * z
    S = S0 * np.exp(np.hstack([np.zeros((n_paths, 1)), np.cumsum(log_ret, axis=1)]))
    tau = T - np.arange(n_steps + 1) * dt

    sign = -1.0 if position == "short" else 1.0            # option quantity
    fair = float(bs_price(S0, K, T, r, sigma_impl, "call"))
    trade_px = fair + spread if position == "short" else fair - spread
    cash = np.full(n_paths, -sign * trade_px)             # short receives premium
    hedge = np.zeros(n_paths)
    trades = np.zeros((n_paths, n_steps))
    deltas = np.zeros((n_paths, n_steps))
    gamma_pnl = np.zeros(n_paths)

    for i in range(n_steps):
        g = bs_greeks(S[:, i], K, tau[i], r, sigma_impl, "call")
        deltas[:, i] = g["delta"]
        if i % rehedge_every == 0:
            target = -sign * g["delta"]
            trade = target - hedge
            cash -= trade * S[:, i] + np.abs(trade) * S[:, i] * cost_bps / 1e4
            hedge = target
            trades[:, i] = trade
        cash *= np.exp(r * dt)
        ret = S[:, i + 1] / S[:, i] - 1
        gamma_pnl += -sign * 0.5 * g["gamma"] * S[:, i] ** 2 * (sigma_impl**2 * dt - ret**2)

    payoff = np.maximum(S[:, -1] - K, 0.0)
    pnl = cash + hedge * S[:, -1] + sign * payoff
    approx = spread * np.exp(r * T) + gamma_pnl
    med = int(np.argsort(S[:, -1])[n_paths // 2])
    return {
        "pnl": pnl, "approx_pnl": approx, "S": S, "trades": trades, "deltas": deltas,
        "fair": fair, "trade_price": trade_px, "delta0": float(bs_greeks(S0, K, T, r, sigma_impl)["delta"]),
        "median_path": med, "dt": dt, "n_steps": n_steps,
        "summary": {
            "mean P&L": float(pnl.mean()), "median P&L": float(np.median(pnl)),
            "stdev P&L": float(pnl.std(ddof=1)), "% profitable": float((pnl > 0).mean()),
            "5th pct": float(np.percentile(pnl, 5)), "95th pct": float(np.percentile(pnl, 95)),
        },
    }
