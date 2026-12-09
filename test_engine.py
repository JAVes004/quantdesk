"""Independent checks of the engine's math.  Run from the QuantDesk folder with:  python -m pytest -q"""
import math
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from engine import backtest, metrics, options, portfolio, scoring, simulate


def test_black_scholes_textbook():
    # Hull's textbook example: S=K=100, T=1, r=5%, sigma=20%
    assert abs(float(options.bs_price(100, 100, 1, 0.05, 0.2, "call")) - 10.4506) < 1e-4
    assert abs(float(options.bs_price(100, 100, 1, 0.05, 0.2, "put")) - 5.5735) < 1e-4
    g = options.bs_greeks(100, 100, 1, 0.05, 0.2, "call")
    assert abs(float(g["delta"]) - 0.6368) < 1e-4          # matches the TikTok video's 0.6368


def test_put_call_parity():
    for S in (80, 100, 125):
        c = float(options.bs_price(S, 100, 0.5, 0.04, 0.3, "call"))
        p = float(options.bs_price(S, 100, 0.5, 0.04, 0.3, "put"))
        assert abs((c - p) - (S - 100 * math.exp(-0.04 * 0.5))) < 1e-10


def test_greeks_match_finite_differences():
    S, K, T, r, s, h = 105.0, 100.0, 0.4, 0.03, 0.25, 1e-3
    for kind in ("call", "put"):
        g = options.bs_greeks(S, K, T, r, s, kind)
        f = lambda S_=S, T_=T, s_=s: float(options.bs_price(S_, K, T_, r, s_, kind))
        assert abs(float(g["delta"]) - (f(S + h) - f(S - h)) / (2 * h)) < 1e-6
        assert abs(float(g["gamma"]) - (f(S + h) - 2 * f() + f(S - h)) / h**2) < 1e-4
        assert abs(float(g["vega"]) - (f(s_=s + h) - f(s_=s - h)) / (2 * h) / 100) < 1e-6
        assert abs(float(g["theta"]) - -(f(T_=T + h) - f(T_=T - h)) / (2 * h) / 365) < 1e-6


def test_implied_vol_round_trip():
    for s in (0.1, 0.35, 0.9):
        p = float(options.bs_price(100, 110, 0.25, 0.04, s, "call"))
        assert abs(options.implied_vol(p, 100, 110, 0.25, 0.04, "call") - s) < 1e-6


def test_strategy_math():
    legs = [{"kind": "call", "strike": 100, "qty": 1, "price": 5, "iv": 0.2},
            {"kind": "call", "strike": 110, "qty": -1, "price": 2, "iv": 0.2}]
    st = options.strategy_stats(legs, 100, 0.25, 0.04, 0.2)
    assert abs(st["max_loss"] + 3) < 1e-6          # net debit
    assert abs(st["max_profit"] - 7) < 1e-6        # width - debit
    assert abs(st["breakevens"][0] - 103) < 0.01   # lower strike + debit
    assert 0 < st["pop"] < 1


def test_hedged_book_earns_spread_when_vol_matches():
    """If realized vol = implied vol, a daily delta-hedged short call should earn ~the spread."""
    res = simulate.hedge_simulation(sigma_impl=0.2, sigma_real=0.2, n_paths=4000, spread=0.10, seed=1)
    assert abs(res["summary"]["mean P&L"] - 0.10 * math.exp(0.05)) < 0.06


def test_hedged_short_loses_when_realized_vol_higher():
    lo = simulate.hedge_simulation(sigma_real=0.16, n_paths=1500)["summary"]["mean P&L"]
    hi = simulate.hedge_simulation(sigma_real=0.24, n_paths=1500)["summary"]["mean P&L"]
    assert lo > 0 > hi


def test_gamma_formula_tracks_simulation():
    res = simulate.hedge_simulation(sigma_real=0.24, n_paths=1500)
    corr = np.corrcoef(res["pnl"], res["approx_pnl"])[0, 1]
    assert corr > 0.8


def _toy_prices():
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2021-01-01", periods=900)
    r = rng.normal(0.0004, 0.012, (900, 3))
    return pd.DataFrame(100 * np.exp(np.cumsum(r, axis=0)), index=idx, columns=["A", "B", "SPY"])


def test_sharpe_matches_manual():
    px = _toy_prices()
    tbl = metrics.risk_table(px, "SPY", rf=0.04)
    r = px["A"].pct_change().dropna()
    manual = (r.mean() * 252 - 0.04) / (r.std() * math.sqrt(252))
    assert abs(tbl.loc["A", "Sharpe"] - manual) < 1e-12


def test_beta_of_benchmark_is_one():
    assert abs(metrics.risk_table(_toy_prices(), "SPY", 0.04).loc["SPY", "Beta"] - 1) < 1e-12


def test_scenarios_move_in_right_direction():
    px = _toy_prices()
    base = metrics.risk_table(px, "SPY", 0.04)
    worse = metrics.risk_table(px, "SPY", 0.05, return_haircut=0.08, vol_mult=1.5)
    assert (worse["Exp. Return"] < base["Exp. Return"]).all()
    assert (worse["Volatility"] > base["Volatility"]).all()
    # Sharpe falls for names with positive excess return.  (Known quirk: when excess return is
    # negative, MORE volatility makes Sharpe LESS negative, which is why Stability is a separate factor.)
    pos = base["Sharpe"] > 0
    assert (worse.loc[pos, "Sharpe"] < base.loc[pos, "Sharpe"]).all()


def test_portfolio_weights_valid():
    px = _toy_prices()
    mu, cov = portfolio.inputs(px, ["A", "B", "SPY"])
    for m in ("Equal weight", "Inverse volatility", "Minimum variance", "Maximum Sharpe"):
        w = portfolio.weights(m, mu, cov, 0.04, max_w=0.6)
        assert abs(w.sum() - 1) < 1e-8 and (w >= -1e-10).all() and w.max() <= 0.6 + 1e-6
    w_mv = portfolio.weights("Minimum variance", mu, cov, 0.04)
    w_eq = portfolio.weights("Equal weight", mu, cov, 0.04)
    assert portfolio.stats(w_mv, mu, cov, 0)["Volatility"] <= portfolio.stats(w_eq, mu, cov, 0)["Volatility"] + 1e-9


def test_backtest_runs_without_lookahead():
    px = _toy_prices()
    res = backtest.run(px, ["A", "B"], "SPY", sma=100, mom_lb=126)
    assert res and res["curves"].iloc[-1].notna().all()
    # weights decided at a month end must not use that month's later prices:
    first = res["log"]["Date"].iloc[0]
    assert res["start"] > first


def test_scoring_bounds():
    risk = pd.Series({"Sharpe": 5.0, "Volatility": 0.05, "Max Drawdown": -0.01})
    tech = pd.Series({"Above 200d": True, "Golden cross (50>200)": True, "Mom 12-1": 2.0, "Price": 100})
    sc = scoring.factor_scores(risk, tech, {"Analyst Target": 200, "PEG": 0.1}, 1.0)
    assert all(0 <= v <= 100 for v in sc.values())
    assert scoring.view(scoring.composite(sc, scoring.DEFAULT_WEIGHTS), 65, 40) == "BUY"
