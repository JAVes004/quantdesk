"""QUANT DESK - interactive stock & options analysis dashboard.

Run from Anaconda Prompt inside this folder:
    streamlit run app.py
"""
from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from engine import backtest, data, export, forecast, market, metrics, portfolio, scoring, sentiment, simulate
from engine import options as opt

st.set_page_config(page_title="Quant Desk", page_icon="▌", layout="wide", initial_sidebar_state="expanded")
APP_VERSION = "v7 · 2026-12-09"
if getattr(data, "ENGINE_VERSION", "old") != APP_VERSION.split(" ")[0]:
    st.error(f"Version mismatch: app.py is {APP_VERSION.split(' ')[0]} but engine/data.py is "
             f"{getattr(data, 'ENGINE_VERSION', 'an older version')}. Upload the latest engine/data.py into the engine folder on GitHub.")

# ===================================================================== theme
AMBER, BLUE, GREEN, RED, PURPLE = "#F5B942", "#58A6FF", "#3FB950", "#F85149", "#BC8CFF"
GREY, TEXT, PANEL, GRID = "#8B949E", "#E6EDF3", "#0F141B", "#1E2631"
SERIES = [BLUE, AMBER, GREEN, PURPLE, RED, "#39C5CF", "#FF9BCE", "#D2A8FF", "#7EE787", "#FFA657"]
VIEW_COLOR = {"BUY": GREEN, "HOLD": AMBER, "AVOID": RED, "n/a": GREY}
FONT = "JetBrains Mono, Menlo, Consolas, monospace"

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600;800&display=swap');
html, body, [class*="css"], .stMarkdown, .stDataFrame, input, textarea, button, label {{ font-family: {FONT} !important; }}
.block-container {{ padding-top: 3.2rem; max-width: 1500px; }}
.qd-head {{ display:flex; justify-content:space-between; align-items:flex-end; border-bottom:1px solid {GRID}; padding-bottom:.4rem; margin-bottom:.6rem; }}
.qd-title {{ color:{AMBER}; font-weight:800; font-size:2.0rem; letter-spacing:.12em; }}
.qd-cursor {{ display:inline-block; width:.55em; height:1.05em; background:{AMBER}; margin-left:.15em; vertical-align:-.12em; animation: blink 1.1s steps(1) infinite; }}
@keyframes blink {{ 50% {{ opacity:0; }} }}
.qd-sub {{ color:{GREY}; font-size:.8rem; letter-spacing:.08em; }}
.qd-section {{ color:{AMBER}; font-weight:800; font-size:1.05rem; letter-spacing:.06em; margin:1.1rem 0 .3rem 0; }}
.qd-note {{ color:{GREY}; font-size:.78rem; }}
.qd-card {{ border:1px solid {GRID}; border-radius:10px; background:{PANEL}; padding:.8rem 1rem; height:100%; }}
.qd-card .k {{ color:{GREY}; font-size:.72rem; letter-spacing:.08em; text-transform:uppercase; }}
.qd-card .v {{ color:{TEXT}; font-size:1.35rem; font-weight:700; }}
.qd-card .s {{ color:{GREY}; font-size:.72rem; }}
.qd-tag {{ display:inline-block; padding:.05rem .5rem; border-radius:4px; font-weight:800; font-size:.75rem; }}
.qd-formula {{ border:1px solid {GRID}; background:{PANEL}; border-radius:10px; padding:.6rem 1rem; }}
.qd-news {{ border-left:3px solid {GRID}; padding:.35rem .8rem; margin:.35rem 0; background:{PANEL}; border-radius:0 8px 8px 0; }}
.qd-news a {{ color:{TEXT}; text-decoration:none; font-weight:600; }}
.stTabs [data-baseweb="tab-list"] {{ gap: .2rem; border-bottom:1px solid {GRID}; flex-wrap: wrap; }}
.stTabs [data-baseweb="tab"] {{ font-family:{FONT}; font-size:.78rem; letter-spacing:.06em; padding:.4rem .8rem;
    border:1px solid {GRID}; border-bottom:none; border-radius:6px 6px 0 0; background:{PANEL}; }}
.stTabs [aria-selected="true"] {{ color:{AMBER} !important; border-color:{AMBER}; }}
section[data-testid="stSidebar"] {{ border-right:1px solid {GRID}; }}
.qd-strip {{ display:flex; flex-wrap:wrap; gap:.4rem; margin:.2rem 0 .2rem 0; }}
.qd-chip {{ border:1px solid {GRID}; background:{PANEL}; border-radius:6px; padding:.2rem .55rem; font-size:.78rem; white-space:nowrap; }}
.qd-chip small {{ color:{GREY}; }}
</style>
""", unsafe_allow_html=True)


def styled(fig, h=380, title=None, legend=True):
    fig.update_layout(
        template="plotly_dark", paper_bgcolor=PANEL, plot_bgcolor=PANEL, height=h,
        font=dict(family=FONT, color=TEXT, size=11), colorway=SERIES, showlegend=legend,
        margin=dict(l=50, r=20, t=55 if title else 25, b=40),
        title=dict(text=f"<b>{title}</b>" if title else None, font=dict(size=13, color=TEXT), x=0.01, y=0.97),
        legend=dict(orientation="h", y=1.02, yanchor="bottom", x=1, xanchor="right", bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(font_family=FONT),
    )
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID)
    return fig


def show(fig):
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def section(title, note=None):
    st.markdown(f"<div class='qd-section'>{title}</div>", unsafe_allow_html=True)
    if note:
        st.markdown(f"<div class='qd-note'>{note}</div>", unsafe_allow_html=True)


def cards(items):
    cols = st.columns(len(items))
    for c, (k, v, s) in zip(cols, items):
        c.markdown(f"<div class='qd-card'><div class='k'>{k}</div><div class='v'>{v}</div>"
                   f"<div class='s'>{s or '&nbsp;'}</div></div>", unsafe_allow_html=True)


def tag(v):
    return f"<span class='qd-tag' style='background:{VIEW_COLOR.get(v, GREY)}22;color:{VIEW_COLOR.get(v, GREY)};border:1px solid {VIEW_COLOR.get(v, GREY)}'>{v}</span>"


def pct(x, d=1):
    return "–" if x is None or not np.isfinite(x) else f"{x * 100:.{d}f}%"


def money(x, d=2):
    if x is None or not np.isfinite(x):
        return "unlimited" if x is not None and np.isinf(x) else "–"
    return f"{'−' if x < 0 else ''}${abs(x):,.{d}f}"


def as_pct(df, cols):
    d = df.copy()
    for c in cols:
        if c in d:
            d[c] = d[c] * 100
    return d


def pct_cfg(cols, d=1):
    return {c: st.column_config.NumberColumn(c, format=f"%.{d}f%%") for c in cols}


def color_view(styler):
    f = lambda v: f"color:{VIEW_COLOR.get(v, TEXT)};font-weight:800" if v in VIEW_COLOR else ""
    return styler.map(f, subset=["View"]) if hasattr(styler, "map") else styler.applymap(f, subset=["View"])


# ===================================================================== cached data loaders
@st.cache_data(ttl=900, show_spinner=False)
def load_prices(tickers: tuple, bench: str, period: str):
    return data.get_prices(list(tickers), bench, period)


class _NoData(Exception):
    """Raised inside cached loaders so an empty Yahoo reply is NOT cached (Streamlit never caches exceptions)."""


@st.cache_data(ttl=3600, show_spinner=False)
def _load_fund_cached(t):
    f = data.get_fundamentals(t)
    if not any(f.get(k) for k in ("Name", "Market Cap", "Sector", "Category", "P/E (fwd)")):
        raise _NoData(t)
    return f


@st.cache_data(ttl=86400, show_spinner=False)
def _load_sec_cached(t, price):
    f = data.get_sec_fundamentals(t, price)
    if not f or not any(f.get(k) for k in ("Name", "Market Cap", "Profit Margin", "P/E (ttm)")):
        raise _NoData(t)
    return f


def load_fund(t, price=None):
    """Company data: Yahoo first; if Yahoo refuses, the SEC's annual-report data; otherwise blanks."""
    try:
        f = dict(_load_fund_cached(t))
        f["Data source"] = "Yahoo"
        return f
    except _NoData:
        pass
    empty = {label: None for label in data.INFO_FIELDS.values()}
    empty.update({"PEG": None, "FCF Yield": None, "Dividend Yield": 0.0, "Asset Class": data.classify(t, {}),
                  "Category": None, "Total Assets": None, "Data source": "unavailable"})
    if empty["Asset Class"] == "Stock" and price:
        try:
            sec = _load_sec_cached(t, round(float(price), 2))
            empty.update({k: v for k, v in sec.items() if v is not None})
            empty["Data source"] = f"SEC filings (FY ending {sec.get('Fiscal year end') or '–'})"
            return empty
        except _NoData:
            pass
    st.session_state.setdefault("fund_missing", set()).add(t)
    return empty


@st.cache_data(ttl=1800, show_spinner=False)
def load_news(t):
    return sentiment.score_headlines(data.get_news(t, 12))


@st.cache_data(ttl=3600, show_spinner=False)
def load_earnings(t):
    return data.get_next_earnings(t)


@st.cache_data(ttl=900, show_spinner=False)
def _load_expiries_cached(t):
    e = data.get_expiries(t)
    if not e:
        raise _NoData(t)          # don't remember an empty answer
    return e


def load_expiries(t):
    try:
        return _load_expiries_cached(t)
    except _NoData:
        return []


@st.cache_data(ttl=60, show_spinner=False)
def load_quotes(symbols: tuple):
    return data.get_live_quotes(list(symbols))


@st.cache_data(ttl=900, show_spinner=False)
def load_market():
    return market.get_market_series("2y")


@st.cache_data(ttl=3600, show_spinner=False)
def load_long_prices(tickers: tuple, bench: str):
    return data.get_prices(list(tickers), bench, "10y")[0]


@st.cache_data(ttl=900, show_spinner=False)
def load_chain(t, expiry, spot, r, hv, q=0.0):
    """Cleaned chain for one expiry: Yahoo, else Cboe's delayed quotes, else a Black-Scholes model chain (IV = HV20)."""
    T = data.years_to(expiry)
    calls_raw, puts_raw, feed = data.get_chain(t, expiry)
    calls = opt.clean_chain(calls_raw, spot, T, r, "call", q)
    puts = opt.clean_chain(puts_raw, spot, T, r, "put", q)
    source = f"market · {feed}" if feed else "market"
    if calls.empty or puts.empty:
        step = max(round(spot * 0.025, 0), 0.5)
        ks = np.arange(max(step, round(spot * 0.6 / step) * step), spot * 1.4, step)
        mk = lambda kind: pd.DataFrame({"strike": ks, "bid": 0.0, "ask": 0.0,
                                        "lastPrice": opt.bs_price(spot, ks, T, r, hv, kind, q),
                                        "impliedVolatility": hv, "volume": 0, "openInterest": 0})
        calls, puts = opt.clean_chain(mk("call"), spot, T, r, "call", q), opt.clean_chain(mk("put"), spot, T, r, "put", q)
        source = "model (no market chain: IV set to HV20)"
    return calls, puts, T, source


@st.cache_data(ttl=3600, show_spinner=False)
def run_hedge(S0, K, T, r, si, sr, n, k, spread, pos, cost, seed):
    return simulate.hedge_simulation(S0, K, T, r, si, sr, n, k, spread, pos, cost, seed=seed)


@st.cache_data(ttl=3600, show_spinner=False)
def run_backtest(prices, tickers, bench, rf, sma, mom, cost, top):
    return backtest.run(prices, list(tickers), bench, rf, sma, mom, 21, cost, top)


# ===================================================================== sidebar
DEFAULT_SCEN = {
    "Baseline": {"rf": 0.040, "haircut": 0.00, "vol": 1.00, "fee": 0.000},
    "Less favorable": {"rf": 0.050, "haircut": 0.08, "vol": 1.50, "fee": 0.000},
    "Added question: high fees": {"rf": 0.040, "haircut": 0.00, "vol": 1.00, "fee": 0.020},
}
if "scen" not in st.session_state:
    st.session_state.scen = {k: dict(v) for k, v in DEFAULT_SCEN.items()}
if "run_args" not in st.session_state:
    st.session_state.run_args = (("AAPL", "MSFT", "NVDA", "JPM", "XOM", "KO"), "SPY", "5y")

with st.sidebar:
    st.markdown(f"<div class='qd-title' style='font-size:1.2rem'>▌ INPUTS</div>", unsafe_allow_html=True)
    with st.form("load"):
        txt = st.text_area("Tickers (max 20)", ", ".join(st.session_state.run_args[0]), height=90,
                           help="Stocks (AAPL), ETFs (SPY, GLD), crypto (BTC-USD), futures (GC=F), indexes (^GSPC). Comma or space separated.")
        add_groups = st.multiselect("Quick add asset groups", list(data.PRESETS),
                                    help="Adds these tickers to the list above when you press RUN.")
        bench_in = st.text_input("Benchmark", st.session_state.run_args[1])
        period_in = st.selectbox("Price history", ["2y", "3y", "5y", "10y"],
                                 index=["2y", "3y", "5y", "10y"].index(st.session_state.run_args[2]))
        if st.form_submit_button("▶  RUN ANALYSIS", width="stretch", type="primary"):
            parsed = [t.strip().upper() for t in txt.replace(",", " ").split() if t.strip()]
            for g in add_groups:
                parsed += data.PRESETS[g]
            uniq = list(dict.fromkeys(parsed))
            st.session_state.truncated = uniq[20:]
            st.session_state.run_args = (tuple(uniq[:20]), bench_in.strip().upper() or "SPY", period_in)

    st.markdown("**Scenario**")
    scen_names = list(st.session_state.scen)
    active = st.radio("Active scenario", scen_names, label_visibility="collapsed")
    with st.expander("Edit scenario assumptions"):
        for name in scen_names:
            s = st.session_state.scen[name]
            st.markdown(f"<span style='color:{AMBER}'>{name}</span>", unsafe_allow_html=True)
            c1, c2 = st.columns(2)
            s["rf"] = c1.number_input("Risk-free", 0.0, 0.15, s["rf"], 0.0025, format="%.4f", key=f"rf{name}")
            s["haircut"] = c2.number_input("Return cut", -0.2, 0.5, s["haircut"], 0.01, format="%.2f", key=f"hc{name}")
            s["vol"] = c1.number_input("Vol ×", 0.5, 3.0, s["vol"], 0.05, key=f"vm{name}")
            s["fee"] = c2.number_input("Annual fee", 0.0, 0.1, s["fee"], 0.0025, format="%.4f", key=f"fe{name}")
        live_rf_on = st.checkbox("Use live 3-month T-bill as risk-free", True,
                                 help="Baseline and Added question use the live T-bill yield; Less favorable uses it + 1 point.")
        st.caption("Return cut and fee are subtracted from the expected return; Vol × scales volatility.")
    with st.expander("Expected-return model"):
        st.caption("Blend of three estimates of next-year return (weights re-normalize if one is missing).")
        er_w = {"Historical": st.slider("Historical average", 0, 100, 20, 5),
                "CAPM": st.slider("CAPM (rf + β × equity premium)", 0, 100, 50, 5),
                "Analyst target": st.slider("Analyst price target", 0, 100, 30, 5)}
        erp = st.number_input("Equity risk premium", 0.0, 0.12, 0.05, 0.005, format="%.3f",
                              help="Extra annual return investors expect from the stock market over T-bills.")
    with st.expander("Signal weights & thresholds"):
        weights = {f: st.slider(f, 0, 50, scoring.DEFAULT_WEIGHTS[f], 5) for f in scoring.FACTORS}
        buy_th = st.slider("BUY if score ≥", 50, 90, 65)
        avoid_th = st.slider("AVOID if score <", 10, 50, 40)
        cheap = st.slider("Options 'cheap' if IV/HV <", 0.6, 1.0, 0.95, 0.05)
        rich = st.slider("Options 'rich' if IV/HV >", 1.0, 2.0, 1.25, 0.05)
    with st.expander("Options settings"):
        target_dte = st.slider("Target days to expiry", 7, 180, 45)
    st.markdown("**Live prices**")
    auto_quotes = st.toggle("Auto-refresh quotes every 60 s", True)
    if st.button("↻  Refresh all prices & analysis", width="stretch"):
        load_prices.clear()
        load_quotes.clear()
        load_market.clear()
        st.rerun()
    st.markdown(f"<div class='qd-note'>Data: Yahoo Finance (free, slightly delayed).<br>Education only · not financial advice.<br>"
                f"<span style='color:{AMBER}'>QuantDesk {APP_VERSION}</span></div>", unsafe_allow_html=True)

tick_req, BENCH, PERIOD = st.session_state.run_args

# ===================================================================== header
st.markdown(f"""<div class='qd-head'><div><span class='qd-title'>QUANT DESK<span class='qd-cursor'></span></span><br>
<span class='qd-sub'>multi-factor stock signals · options greeks · market-maker hedging lab</span></div>
<div class='qd-sub' style='text-align:right'>{APP_VERSION} · scenario: <span style='color:{AMBER}'>{active}</span><br>{pd.Timestamp.now(tz="America/New_York"):%Y-%m-%d %I:%M %p} ET</div></div>""",
            unsafe_allow_html=True)

# ===================================================================== load & compute
with st.spinner("Downloading prices…"):
    prices, missing, LATEST, PSTATUS = load_prices(tick_req, BENCH, PERIOD)
if prices.empty or BENCH not in prices.columns:
    st.error(f"Could not download prices for the benchmark {BENCH}. Check your internet connection or the ticker, then press RUN.")
    st.stop()
if missing:
    st.warning(f"No price data for: {', '.join(missing)} (check spelling). They were left out.")
TICKERS = [t for t in tick_req if t in prices.columns and t != BENCH]
if not TICKERS:
    st.error("None of the tickers returned data.")
    st.stop()

# ---- near-real-time quotes: refresh today's bar so every calculation uses the latest price
QUOTES = load_quotes(tuple(dict.fromkeys(TICKERS + [BENCH])))
_stock_times = [v["regular_time"] for k, v in QUOTES.items() if k in prices.columns and not k.endswith("-USD")]
if _stock_times:
    _d = pd.Timestamp(max(_stock_times).date())
    if prices.index.tz is not None:
        _d = _d.tz_localize(prices.index.tz)
    if _d > prices.index[-1] and _d.dayofweek < 5:
        prices.loc[_d] = pd.Series({c: QUOTES[c]["regular"] if c in QUOTES else np.nan for c in prices.columns})
        prices = prices.sort_index().ffill(limit=3)
    elif _d == prices.index[-1]:
        # market open: today's daily bar is still moving, so use the fresher 1-minute price.
        # after the close the daily bar is the official closing price, so keep it.
        for c in prices.columns:
            if c in QUOTES and QUOTES[c]["session"] == "Regular" and QUOTES[c]["regular_time"].date() == _d.date():
                prices.loc[_d, c] = QUOTES[c]["regular"]
ANALYSIS_TIME = max((v["regular_time"] for v in QUOTES.values()), default=None)
EXPECTED_DAY = data.expected_session_date()
LAST_DAY = prices.index[-1]
if LAST_DAY.tz is not None:
    LAST_DAY = LAST_DAY.tz_localize(None)
if LAST_DAY.normalize() < EXPECTED_DAY:
    st.warning(f"Yahoo hasn't sent prices for {EXPECTED_DAY:%a %b %d} yet; the newest prices available are from "
               f"{LAST_DAY:%a %b %d}. (If {EXPECTED_DAY:%b %d} was a market holiday, this is expected.) "
               "Press ↻ Refresh all prices & analysis in the sidebar to try again.")

tech = metrics.technicals(prices, BENCH)
TICKERS = [t for t in TICKERS if t in tech.index]
PRICE_SRC = {}
for t in TICKERS:
    # Official daily close by default. Use the 1-minute quote only when it is newer information:
    # crypto (trades 24/7), market currently open, or a newer day than the daily data has.
    q = QUOTES.get(t)
    last_daily = PSTATUS.get(t, {}).get("last_date")
    newer = q is not None and last_daily is not None and q["regular_time"].tz_localize(None).normalize() > pd.Timestamp(last_daily).normalize()
    if q is not None and (t.endswith("-USD") or q["session"] == "Regular" or newer):
        px_now, PRICE_SRC[t] = q["regular"], ("live 1-min quote" if q["session"] in ("Regular", "24/7") else "1-min quote (newer day)")
    else:
        px_now, PRICE_SRC[t] = LATEST.get(t), "official daily close"
    if px_now is not None and np.isfinite(px_now):
        tech.loc[t, "Price"] = px_now

# ---- market regime & live risk-free rate
MKT = load_market()
REG = market.regime(MKT, prices[BENCH])
LIVE_RF = REG["readings"].get("3m T-bill")
SCEN = {k: dict(v) for k, v in st.session_state.scen.items()}
if live_rf_on and LIVE_RF is not None and np.isfinite(LIVE_RF):
    for k in SCEN:
        SCEN[k]["rf"] = LIVE_RF + (0.01 if k == "Less favorable" else 0.0)
SC = SCEN[active]
RF = SC["rf"]
RF0 = SCEN["Baseline"]["rf"]

FUND, NEWS, SENT, EARN, SNAP, VOLF, QDIV = {}, {}, {}, {}, {}, {}, {}
bar = st.progress(0.0, text="Loading fundamentals, news and option chains…")
for i, t in enumerate(TICKERS):
    FUND[t] = load_fund(t, float(tech.loc[t, "Price"]))
    SENT[t], NEWS[t] = load_news(t)
    EARN[t] = load_earnings(t)
    exps = load_expiries(t)
    spot, hv = float(tech.loc[t, "Price"]), float(tech.loc[t, "HV 20d"])
    QDIV[t] = float(FUND[t].get("Dividend Yield") or 0.0)
    VOLF[t] = forecast.ewma_vol(prices[t])
    exp = data.pick_expiry(exps, target_dte) if exps else (pd.Timestamp.today() + pd.Timedelta(days=target_dte)).strftime("%Y-%m-%d")
    calls, puts, T, src = load_chain(t, exp, spot, RF0, hv, QDIV[t])
    iv = opt.atm_iv(calls, puts, spot)
    e = EARN[t]
    SNAP[t] = {"Expiry": exp, "Days": round(T * 365), "ATM IV": iv, "HV 20d": hv, "IV / HV": iv / hv if hv else np.nan,
               "Exp. move $": opt.expected_move(spot, iv, T), "Exp. move %": iv * np.sqrt(T), "Chain": src,
               "Earnings before expiry": bool(e is not None and pd.Timestamp.today() <= e <= pd.Timestamp(exp))}
    bar.progress((i + 1) / len(TICKERS), text=f"Loaded {t}")
bar.empty()
_fm = [t for t in TICKERS if t in st.session_state.get("fund_missing", set()) and FUND[t].get("Data source") == "unavailable"
       and FUND[t].get("Asset Class") == "Stock"]
if _fm:
    st.warning(f"Neither Yahoo nor the SEC returned company data for {', '.join(_fm)}, so their valuation scores are "
               "skipped for now. Press ↻ Refresh all prices & analysis in the sidebar in a few minutes.")
_sec = [t for t in TICKERS if str(FUND[t].get("Data source", "")).startswith("SEC")]
if _sec:
    st.info(f"Yahoo refused company details for {', '.join(_sec)} (it often blocks cloud servers), so valuation numbers "
            "come from the SEC's annual-report data instead. Analyst targets and earnings dates aren't in SEC data.")
st.session_state["fund_missing"] = set()
SNAP_DF = pd.DataFrame(SNAP).T
ASSET = {t: FUND[t].get("Asset Class", "Stock") for t in TICKERS}
for t in TICKERS:                     # only companies report earnings
    if ASSET[t] != "Stock":
        EARN[t] = None
        SNAP[t]["Earnings before expiry"] = False
SNAP_DF = pd.DataFrame(SNAP).T
INVESTABLE = [t for t in TICKERS if ASSET[t] != "Index"]
if st.session_state.get("truncated"):
    st.warning(f"Limit is 20 tickers; left out: {', '.join(st.session_state.truncated)}")
_notes = []
if any(ASSET[t] == "Index" for t in TICKERS):
    _notes.append("Indexes (^…) can't be bought directly: they're scored for reference but left out of the portfolio. "
                  "Use an ETF that tracks them (SPY, QQQ, DIA, IWM).")
if any(ASSET[t] == "Commodity future" for t in TICKERS):
    _notes.append("Futures (=F) prices jump when contracts roll over, which distorts returns; commodity ETFs (GLD, SLV, USO, DBC) are cleaner.")
if any(ASSET[t] in ("Crypto", "Commodity future", "Index") for t in TICKERS):
    _notes.append("Crypto, futures and indexes have no company fundamentals (valuation factor skipped) and, on Yahoo, usually no "
                  "option chain (Options Lab falls back to a model chain).")


HIST = metrics.risk_table(prices, BENCH, RF0)      # unadjusted history: beta, historical mean, vol
YEARS = {t: prices[t].dropna().shape[0] / 252 for t in prices.columns}


def er_parts(t: str, rf: float) -> dict:
    tgt = FUND.get(t, {}).get("Analyst Target") if t != BENCH else None
    beta = HIST.loc[t, "Beta"] if t in HIST.index else 1.0
    return forecast.expected_return_parts(HIST.loc[t, "Hist. mean return"], beta, rf, erp,
                                          float(prices[t].dropna().iloc[-1]), tgt, YEARS[t], HIST.loc[t, "Volatility"])


def board_for(sc: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    exp_r = {t: forecast.blend(er_parts(t, sc["rf"]), er_w) for t in TICKERS + [BENCH]}
    risk = metrics.risk_table(prices, BENCH, sc["rf"], sc["haircut"], sc["vol"], sc["fee"], exp_returns=exp_r)
    b = scoring.score_universe(risk, tech, FUND, SENT, weights, buy_th, avoid_th, REG["score"])
    b["Options idea"] = [scoring.options_idea(v, SNAP[t]["IV / HV"], cheap, rich) for t, v in b["View"].items()]
    for t in b.index:
        sig = (VOLF[t] if np.isfinite(VOLF[t]) else risk.loc[t, "Volatility"] / sc["vol"]) * sc["vol"]
        prr = forecast.price_range(float(tech.loc[t, "Price"]), risk.loc[t, "Exp. Return"], sig)
        b.loc[t, "12m median"], b.loc[t, "12m low (5%)"], b.loc[t, "12m high (95%)"] = prr["median"], prr["low"], prr["high"]
        b.loc[t, "Vol forecast"] = sig
    return b, risk


BOARDS = {name: board_for(s) for name, s in SCEN.items()}
BOARD, RISK = BOARDS[active]

def render_quotes(q: dict):
    chips, times = [], []
    for sym in list(dict.fromkeys(TICKERS + [BENCH])):
        v = q.get(sym)
        if not v:
            continue
        times.append(v["last_time"])
        ch = v["regular"] / v["prev_close"] - 1 if v["prev_close"] and np.isfinite(v["prev_close"]) else np.nan
        col = GREEN if ch > 0 else RED if ch < 0 else GREY
        ext = ""
        if v["session"] in ("After hours", "Pre-market", "Closed") and abs(v["last"] / v["regular"] - 1) > 1e-6 and v["last_time"].time() >= __import__("datetime").time(16, 0):
            ext = f" <small>AH {money(v['last'])}</small>"
        elif v["session"] == "Pre-market":
            ext = f" <small>PM {money(v['last'])}</small>"
        chips.append(f"<span class='qd-chip'><b>{sym}</b> {money(v['regular'])} "
                     f"<span style='color:{col}'>{'' if not np.isfinite(ch) else f'{ch * 100:+.2f}%'}</span>{ext}</span>")
    if not chips:
        st.markdown("<div class='qd-note'>Live quotes unavailable right now (Yahoo didn't respond); prices are the latest daily closes.</div>",
                    unsafe_allow_html=True)
        return
    sessions = {v["session"] for k, v in q.items() if not k.endswith("-USD")}
    sess = "market open" if "Regular" in sessions else ("pre-market" if "Pre-market" in sessions else
                                                         "after hours" if "After hours" in sessions else "market closed")
    upd = max(times).strftime("%I:%M %p ET").lstrip("0")
    at = ANALYSIS_TIME.strftime("%I:%M %p").lstrip("0") if ANALYSIS_TIME is not None else "–"
    st.markdown(f"<div class='qd-strip'>{''.join(chips)}</div><div class='qd-note'>LIVE · {sess} · last quote {upd} · "
                f"change vs previous close · AH = after-hours price · analysis below uses prices as of {at} "
                f"(press ↻ Refresh in the sidebar to update everything)</div>", unsafe_allow_html=True)


_frag = getattr(st, "fragment", None)
if auto_quotes and _frag is not None:
    @_frag(run_every="60s")
    def live_strip():
        render_quotes(load_quotes(tuple(dict.fromkeys(TICKERS + [BENCH]))))
else:
    def live_strip():
        render_quotes(QUOTES)
live_strip()

tabs = st.tabs(["◆ SIGNAL BOARD", "STOCK TEAR SHEET", "RISK & RETURN", "TECHNICALS", "FUNDAMENTALS & NEWS", "OPTIONS LAB",
                "MARKET-MAKER LAB", "PORTFOLIO", "BACKTEST", "METHOD & CHECKS"])

# ===================================================================== 1. signal board
with tabs[0]:
    rd = REG["readings"]
    rcol = GREEN if REG["label"] == "RISK-ON" else RED if REG["label"] == "RISK-OFF" else AMBER
    section("MARKET REGIME", "Overall market conditions. Feeds the 'Market regime' factor (scaled by each stock's beta) "
            "and the suggested stock allocation in the Portfolio tab.")
    cards([("Regime", f"<span style='color:{rcol}'>{REG['label']}</span>", f"score {REG['score']:.0f} / 100"),
           ("VIX", f"{rd['VIX']:.1f}" if "VIX" in rd else "–", "fear gauge (20 ≈ normal)"),
           ("10y Treasury", pct(rd.get("10y yield"), 2), "long-term rates"),
           ("3m T-bill", pct(rd.get("3m T-bill"), 2), "risk-free used" if live_rf_on else "not used (manual rf)"),
           ("Curve 10y−3m", pct(rd.get("Curve 10y-3m"), 2), "negative = inverted"),
           (f"{BENCH} vs 200d", pct(rd.get("Market vs 200d")), "market trend"),
           ("Suggested in stocks", pct(REG["equity_allocation"], 0), "rest in T-bills")])
    counts = BOARD["View"].value_counts()
    b1y = prices[BENCH].iloc[-1] / prices[BENCH].iloc[-253] - 1 if len(prices) > 253 else np.nan
    cards([("Universe", len(TICKERS), f"vs {BENCH}"), ("BUY", counts.get("BUY", 0), f"score ≥ {buy_th}"),
           ("HOLD", counts.get("HOLD", 0), f"{avoid_th} – {buy_th}"), ("AVOID", counts.get("AVOID", 0), f"score < {avoid_th}"),
           ("Avg Sharpe", f"{RISK.loc[TICKERS, 'Sharpe'].mean():.2f}", active),
           (f"{BENCH} 1y", pct(b1y), "benchmark")])

    section("RECOMMENDATIONS", f"Composite of seven factor scores (0–100), weighted as set in the sidebar. "
            f"12-month price range = lognormal model using the blended expected return and EWMA volatility. Scenario: {active}.")
    view = BOARD[["Score", "View", "Options idea"]].join(tech[["Price"]]).join(
        BOARD[["12m median", "12m low (5%)", "12m high (95%)"]])
    view["Analyst target"] = [FUND[t].get("Analyst Target") or np.nan for t in view.index]
    view = view.join(RISK[["Exp. Return", "Volatility", "Sharpe", "Max Drawdown"]]).join(SNAP_DF[["IV / HV", "Expiry"]])
    view["Next earnings"] = [EARN[t].strftime("%Y-%m-%d") if EARN[t] is not None else "–" for t in view.index]
    view["Why"] = BOARD["Why"]
    view.insert(2, "Asset class", [ASSET[t] for t in view.index])
    view = view.sort_values("Score", ascending=False)
    disp = as_pct(view, ["Exp. Return", "Volatility", "Max Drawdown"])
    disp["IV / HV"] = disp["IV / HV"].astype(float)
    st.dataframe(color_view(disp.style), width="stretch", height=min(42 + 35 * len(disp), 740),
                 column_config={"Score": st.column_config.ProgressColumn("Score", min_value=0, max_value=100, format="%.0f"),
                                **{c: st.column_config.NumberColumn(format="$%.2f") for c in
                                   ["Price", "12m median", "12m low (5%)", "12m high (95%)", "Analyst target"]},
                                "Sharpe": st.column_config.NumberColumn(format="%.2f"),
                                "IV / HV": st.column_config.NumberColumn(format="%.2f"),
                                "Why": st.column_config.TextColumn(width="medium"),
                                **pct_cfg(["Exp. Return", "Volatility", "Max Drawdown"])})
    for n_ in _notes:
        st.markdown(f"<div class='qd-note'>ℹ {n_}</div>", unsafe_allow_html=True)
    if len(set(ASSET.values())) > 1:
        section("BY ASSET CLASS")
        ac = pd.DataFrame({"Asset class": [ASSET[t] for t in BOARD.index], "Score": BOARD["Score"],
                           "BUY": (BOARD["View"] == "BUY").astype(int), "Exp. Return": RISK.loc[BOARD.index, "Exp. Return"],
                           "Volatility": RISK.loc[BOARD.index, "Volatility"], "Beta": RISK.loc[BOARD.index, "Beta"]})
        acg = ac.groupby("Asset class").agg(Count=("Score", "size"), **{"Avg score": ("Score", "mean")}, **{"# BUY": ("BUY", "sum")},
                                            **{"Avg exp. return": ("Exp. Return", "mean")}, **{"Avg volatility": ("Volatility", "mean")},
                                            **{"Avg beta": ("Beta", "mean")})
        st.dataframe(as_pct(acg, ["Avg exp. return", "Avg volatility"]), width="stretch",
                     column_config={**pct_cfg(["Avg exp. return", "Avg volatility"]),
                                    "Avg score": st.column_config.NumberColumn(format="%.0f"),
                                    "Avg beta": st.column_config.NumberColumn(format="%.2f")})
    if SNAP_DF["Earnings before expiry"].any():
        flagged = ", ".join(SNAP_DF.index[SNAP_DF["Earnings before expiry"].astype(bool)])
        st.markdown(f"<div class='qd-note'>⚠ Earnings before the option expiry for <b>{flagged}</b>: implied vol is usually inflated "
                    f"before earnings and collapses after (IV crush). Prefer spreads, or an expiry before the report.</div>",
                    unsafe_allow_html=True)

    c1, c2 = st.columns([1.15, 1])
    with c1:
        section("FACTOR MAP")
        fm = BOARD.loc[view.index, scoring.FACTORS]
        fig = go.Figure(go.Heatmap(z=fm.values, x=fm.columns, y=fm.index, zmin=0, zmax=100,
                                   colorscale=[[0, RED], [0.5, "#2a2f38"], [1, GREEN]],
                                   text=[[f"{v:.0f}" if np.isfinite(v) else "n/a" for v in row] for row in fm.values.astype(float)],
                                   texttemplate="%{text}", hovertemplate="%{y} · %{x}: %{z:.0f}<extra></extra>",
                                   colorbar=dict(thickness=10, outlinewidth=0)))
        fig.update_yaxes(autorange="reversed")
        show(styled(fig, 60 + 34 * len(fm), legend=False))
    with c2:
        section("SCENARIO STRESS TEST", "Same stocks, different assumptions. Does the advice change?")
        comp = pd.DataFrame({n: b["Score"] for n, (b, _) in BOARDS.items()}).loc[view.index]
        fig = go.Figure()
        for j, n in enumerate(comp.columns):
            fig.add_bar(x=comp.index, y=comp[n], name=n, marker_color=[BLUE, RED, PURPLE][j % 3])
        fig.add_hline(y=buy_th, line=dict(color=GREEN, dash="dot"), annotation_text="BUY", annotation_font_color=GREEN)
        fig.add_hline(y=avoid_th, line=dict(color=RED, dash="dot"), annotation_text="AVOID", annotation_font_color=RED)
        fig.update_layout(barmode="group", yaxis_title="score")
        show(styled(fig, 60 + 34 * max(len(fm), 8)))

    views = pd.DataFrame({n: b["View"] for n, (b, _) in BOARDS.items()}).loc[view.index]
    base_name = scen_names[0]
    lines = []
    for n in scen_names[1:]:
        ch = views.index[views[n] != views[base_name]]
        if len(ch):
            lines.append(f"<b>{n}</b>: advice changes for " + ", ".join(f"{t} ({views.loc[t, base_name]}→{views.loc[t, n]})" for t in ch))
        else:
            lines.append(f"<b>{n}</b>: no recommendation changes vs {base_name}.")
    st.markdown("<div class='qd-formula'>" + "<br>".join(lines) + "</div>", unsafe_allow_html=True)
    sv = views.copy()
    for n in scen_names:
        sv[f"{n} score"] = BOARDS[n][0]["Score"].round(1)
    st.dataframe(sv, width="stretch")

# ===================================================================== 1b. stock tear sheet
with tabs[1]:
    order = list(BOARD.sort_values("Score", ascending=False).index)
    t = st.selectbox("Stock", order, key="ts_t", format_func=lambda x: f"{x} · {FUND[x].get('Name') or ''}")
    f, b, r = FUND[t], BOARD.loc[t], RISK.loc[t]
    spot = float(tech.loc[t, "Price"])
    st.markdown(f"<div style='margin:.3rem 0 .6rem 0'><span class='qd-title' style='font-size:1.6rem'>{t}</span>"
                f"<span class='qd-sub'>  {f.get('Name') or ''} · <span style='color:{AMBER}'>{ASSET[t]}</span> · "
                f"{f.get('Sector') or '–'}{' · ' + f['Industry'] if f.get('Industry') and ASSET[t] == 'Stock' else ''}</span>"
                f"  {tag(b['View'])}  <span class='qd-sub'>score <b style='color:{TEXT}'>{b['Score']:.0f}</b>/100 · {active}</span></div>",
                unsafe_allow_html=True)
    e = EARN[t]
    cards([("Price", money(spot), "latest quote · trades 24/7" if ASSET[t] == "Crypto" else f"div. yield {pct(QDIV[t])}"),
           ("12m model median", money(b["12m median"]), f"{(b['12m median'] / spot - 1) * 100:+.1f}% vs today"),
           ("12m 90% range", f"{money(b['12m low (5%)'], 0)}–{money(b['12m high (95%)'], 0)}", "5th – 95th percentile"),
           ("Analyst target", money(f.get("Analyst Target")) if f.get("Analyst Target") else "–", f"{f.get('# Analysts') or 0} analysts · {f.get('Analyst Rating') or '–'}"),
           ("Expected return", pct(r["Exp. Return"]), "blended, scenario-adjusted"),
           ("Vol forecast", pct(b["Vol forecast"]), f"β {r['Beta']:.2f} · Sharpe {r['Sharpe']:.2f}"),
           ("Next earnings", e.strftime("%b %d, %Y") if e is not None else "–", "⚠ before option expiry" if SNAP[t]["Earnings before expiry"] else "")])

    c1, c2 = st.columns([1.55, 1])
    with c1:
        px = prices[t].dropna().tail(252)
        cone = forecast.price_cone(spot, r["Exp. Return"], b["Vol forecast"], 252)
        fut = pd.bdate_range(px.index[-1], periods=253)
        fig = go.Figure()
        fig.add_scatter(x=list(fut) + list(fut[::-1]), y=list(cone["p95"]) + list(cone["p05"][::-1]), fill="toself",
                        fillcolor="rgba(245,185,66,0.08)", line=dict(width=0), name="90% range", hoverinfo="skip")
        fig.add_scatter(x=list(fut) + list(fut[::-1]), y=list(cone["p75"]) + list(cone["p25"][::-1]), fill="toself",
                        fillcolor="rgba(245,185,66,0.18)", line=dict(width=0), name="50% range", hoverinfo="skip")
        fig.add_scatter(x=fut, y=cone["p50"], name="model median", line=dict(color=AMBER, dash="dash", width=1.6))
        full = prices[t].dropna()
        fig.add_scatter(x=px.index, y=px, name=t, line=dict(color=TEXT, width=1.8))
        fig.add_scatter(x=px.index, y=full.rolling(50).mean().tail(len(px)), name="SMA 50", line=dict(color=BLUE, width=1))
        fig.add_scatter(x=px.index, y=full.rolling(200).mean().tail(len(px)), name="SMA 200", line=dict(color=PURPLE, width=1))
        if f.get("Analyst Target"):
            fig.add_scatter(x=[fut[-1]], y=[f["Analyst Target"]], mode="markers+text", text=["analyst target"],
                            textposition="middle left", marker=dict(symbol="diamond", size=11, color=GREEN), name="analyst target")
        fig.update_yaxes(title="price")
        styled(fig, 470, "PAST YEAR + 12-MONTH MODEL PRICE CONE")
        fig.update_layout(legend=dict(y=-0.12, yanchor="top", x=0, xanchor="left"))
        show(fig)
    with c2:
        sc_ = BOARD.loc[t, scoring.FACTORS].astype(float)
        vals = [v if np.isfinite(v) else 0 for v in sc_.values]
        fig = go.Figure(go.Scatterpolar(r=vals + vals[:1], theta=list(sc_.index) + [sc_.index[0]], fill="toself",
                                        line=dict(color=AMBER), fillcolor="rgba(245,185,66,0.25)", name=t))
        med = BOARD[scoring.FACTORS].astype(float).median()
        fig.add_scatterpolar(r=list(med.values) + [med.values[0]], theta=list(med.index) + [med.index[0]],
                             line=dict(color=GREY, dash="dot"), name="universe median")
        fig.update_layout(polar=dict(bgcolor=PANEL, radialaxis=dict(range=[0, 100], gridcolor=GRID, tickfont=dict(size=9)),
                                     angularaxis=dict(gridcolor=GRID)))
        show(styled(fig, 430, "FACTOR PROFILE"))

    c1, c2 = st.columns([1, 1])
    with c1:
        parts = er_parts(t, RF)
        blend_v = forecast.blend(parts, er_w)
        names_ = ["Historical", "CAPM", "Analyst target"]
        fig = go.Figure()
        fig.add_bar(x=names_ + ["Blend (before scenario)"], y=[parts[n] * 100 if np.isfinite(parts[n]) else 0 for n in names_] + [blend_v * 100],
                    marker_color=[GREY, BLUE, GREEN, AMBER],
                    error_y=dict(type="data", array=[parts["Hist. std error"] * 100, 0, 0, 0], color=RED, thickness=1.5),
                    text=[f"{er_w[n]}%" if n in er_w else "" for n in names_] + [""], textposition="outside")
        fig.update_yaxes(title="expected 1-yr return %")
        show(styled(fig, 330, "EXPECTED RETURN BUILD-UP (labels = weight)", legend=False))
        st.markdown(f"<div class='qd-note'>Red bar = ±1 standard error of the historical average ({pct(parts['Hist. std error'])}): "
                    f"the past average alone is too noisy to trust, so it gets a small weight. CAPM = {pct(RF)} + β {HIST.loc[t, 'Beta']:.2f} × "
                    f"{pct(erp)} premium.</div>", unsafe_allow_html=True)
    with c2:
        section("VALUATION vs OTHER STOCKS" if ASSET[t] == "Stock" else f"{ASSET[t].upper()} PROFILE")
        if ASSET[t] != "Stock":
            prof = {"Asset class": ASSET[t], "Category": f.get("Category") or "–",
                    "Total assets": money(f["Total Assets"] / 1e9, 1) + "B" if f.get("Total Assets") else "–",
                    "Yield": pct(QDIV[t]), "Beta vs " + BENCH: f"{HIST.loc[t, 'Beta']:.2f}",
                    "Correlation vs " + BENCH: f"{prices[[t, BENCH]].pct_change(fill_method=None).corr().iloc[0, 1]:.2f}",
                    "Volatility (EWMA)": pct(VOLF[t]), "Max drawdown": pct(HIST.loc[t, "Max Drawdown"])}
            st.dataframe(pd.DataFrame({"": prof}), width="stretch", height=330)
            st.markdown("<div class='qd-note'>Company valuation metrics don't apply here, so the Valuation factor is skipped and "
                        "the other factors are re-weighted. Low correlation with the market is what makes these useful as diversifiers.</div>",
                        unsafe_allow_html=True)
        keys = [("P/E (ttm)", False), ("P/E (fwd)", False), ("PEG", False), ("EV/EBITDA", False), ("P/B", False), ("FCF Yield", True),
                ("Profit Margin", True), ("ROE", True), ("Revenue Growth", True)]
        rows = []
        for k, higher_better in keys:
            v = pd.to_numeric(pd.Series([f.get(k)]), errors="coerce").iloc[0]
            m = pd.to_numeric(pd.Series([FUND[x].get(k) for x in TICKERS if ASSET[x] == "Stock"]), errors="coerce").median()
            verdict = "–" if not (np.isfinite(v) and np.isfinite(m)) else (
                "≈ median" if np.isclose(v, m, rtol=0.01) else "better" if (v > m) == higher_better else "worse")
            isp = k in ("FCF Yield", "Profit Margin", "ROE", "Revenue Growth")
            fmt = (lambda x: pct(x)) if isp else (lambda x: f"{x:.2f}" if np.isfinite(x) else "–")
            rows.append({"Metric": k, t: fmt(v), "Universe median": fmt(m), "": verdict})
        vt = pd.DataFrame(rows)
        vt = vt[~((vt[t] == "–") & (vt["Universe median"] == "–"))].reset_index(drop=True)
        if ASSET[t] == "Stock":
            st.caption(f"Source: {FUND[t].get('Data source', '–')}")
        if ASSET[t] == "Stock":
          st.dataframe(vt.style.map(lambda x: f"color:{GREEN}" if x == "better" else f"color:{RED}" if x == "worse" else "", subset=[""])
                     if hasattr(vt.style, "map") else vt, width="stretch", hide_index=True, height=330)

    c1, c2 = st.columns([1, 1])
    with c1:
        section("OPTIONS SNAPSHOT")
        sn = SNAP[t]
        cards([("ATM implied vol", pct(sn["ATM IV"]), f"expiry {sn['Expiry']}"), ("IV / HV20", f"{sn['IV / HV']:.2f}",
               "rich" if sn["IV / HV"] > rich else "cheap" if sn["IV / HV"] < cheap else "fair"),
               ("Expected move", f"±{money(sn['Exp. move $'])}", f"±{pct(sn['Exp. move %'])} in {sn['Days']} days")])
        st.markdown(f"<div class='qd-note' style='margin-top:.5rem'>Suggested structure: <b style='color:{AMBER}'>{b['Options idea']}</b>. "
                    f"{opt.STRATEGIES.get(b['Options idea'], '')} Open the Options Lab tab for the full trade ticket.</div>", unsafe_allow_html=True)
    with c2:
        section("LATEST HEADLINES", f"average sentiment {SENT[t]:+.2f}" if np.isfinite(SENT[t]) else None)
        for n in NEWS[t][:5]:
            col = GREEN if n["sentiment"] > 0.05 else RED if n["sentiment"] < -0.05 else GREY
            title = f"<a href='{n['url']}' target='_blank'>{n['title']}</a>" if n["url"] else n["title"]
            st.markdown(f"<div class='qd-news' style='border-left-color:{col}'>{title} "
                        f"<span class='qd-note'>· <b style='color:{col}'>{n['sentiment']:+.2f}</b></span></div>", unsafe_allow_html=True)
        if not NEWS[t]:
            st.caption("No recent headlines from Yahoo.")

    section("ANALYST NOTE (auto-generated from the numbers above)")
    ranked = sc_.dropna().sort_values(ascending=False)
    strong = ", ".join(f"{k.lower()} ({v:.0f})" for k, v in ranked.head(2).items())
    weak = ", ".join(f"{k.lower()} ({v:.0f})" for k, v in ranked.tail(2).items())
    iv_word = "expensive" if sn["IV / HV"] > rich else "cheap" if sn["IV / HV"] < cheap else "fairly priced"
    tgt_txt = (f" Analysts' average target is {money(f['Analyst Target'])} ({(f['Analyst Target'] / spot - 1) * 100:+.0f}%)."
               if f.get("Analyst Target") else "")
    earn_txt = (f" Earnings on {e:%b %d} fall before the option expiry, so expect implied volatility to drop afterwards."
                if SNAP[t]["Earnings before expiry"] and e is not None else "")
    st.markdown(f"<div class='qd-formula'>{t} scores <b>{b['Score']:.0f}/100</b> under the <b>{active}</b> scenario, a "
                f"{tag(b['View'])} on the current thresholds. Its strongest factors are {strong}; the weakest are {weak}. "
                f"The model's median 12-month price is <b>{money(b['12m median'])}</b> with a 90% range of "
                f"{money(b['12m low (5%)'])}–{money(b['12m high (95%)'])}, based on a {pct(r['Exp. Return'])} expected return and "
                f"{pct(b['Vol forecast'])} volatility.{tgt_txt} Options look {iv_word} relative to recent realized volatility "
                f"(IV/HV {sn['IV / HV']:.2f}), which is why the suggested structure is <b>{b['Options idea']}</b>.{earn_txt} "
                f"The market regime is <b>{REG['label']}</b> ({REG['score']:.0f}/100); with a beta of {r['Beta']:.2f}, "
                f"{'this stock tends to move more than the market' if r['Beta'] > 1.1 else 'this stock tends to move less than the market' if r['Beta'] < 0.9 else 'this stock tends to move with the market'}."
                f"</div>", unsafe_allow_html=True)

# ===================================================================== 2. risk & return
with tabs[2]:
    section("RISK TABLE", f"Scenario-adjusted ({active}). {BENCH} shown for reference. VaR/CVaR = typical / average loss on the worst 5% of days.")
    pc = ["Exp. Return", "CAGR (hist.)", "Volatility", "Alpha (Jensen)", "Max Drawdown", "VaR 95% (1d)", "CVaR 95% (1d)"]
    st.dataframe(as_pct(RISK, pc), width="stretch",
                 column_config={**pct_cfg(pc), **{c: st.column_config.NumberColumn(format="%.2f")
                                                  for c in ["Sharpe", "Sortino", "Beta", "Calmar", "Skew", "Excess Kurtosis"]}})
    rets = metrics.daily_returns(prices)
    c1, c2 = st.columns(2)
    with c1:
        fig = go.Figure()
        for t in TICKERS:
            fig.add_scatter(x=prices.index, y=prices[t] / prices[t].dropna().iloc[0], name=t, mode="lines", line=dict(width=1.4))
        fig.add_scatter(x=prices.index, y=prices[BENCH] / prices[BENCH].iloc[0], name=BENCH, line=dict(color="white", width=2, dash="dot"))
        fig.update_yaxes(type="log", title="growth of $1 (log)")
        show(styled(fig, 400, "GROWTH OF $1"))
    with c2:
        fig = go.Figure()
        for t in TICKERS:
            fig.add_scatter(x=rets.index, y=metrics.drawdown_series(rets[t].fillna(0)) * 100, name=t, mode="lines", line=dict(width=1))
        fig.update_yaxes(title="% below previous peak")
        show(styled(fig, 400, "DRAWDOWNS"))
    c1, c2 = st.columns(2)
    with c1:
        r = RISK.loc[TICKERS]
        fig = go.Figure()
        xs = np.linspace(0, max(r["Volatility"].max() * 1.15, 0.1), 50)
        for sh, dash in ((0.5, "dot"), (1.0, "dash")):
            fig.add_scatter(x=xs * 100, y=(RF + sh * xs) * 100, mode="lines", line=dict(color=GREY, dash=dash, width=1),
                            name=f"Sharpe = {sh}", hoverinfo="skip")
        fig.add_scatter(x=r["Volatility"] * 100, y=r["Exp. Return"] * 100, mode="markers+text", text=r.index,
                        textposition="top center", name="stocks",
                        marker=dict(size=14, color=[VIEW_COLOR[BOARD.loc[t, "View"]] for t in r.index], line=dict(color="white", width=1)))
        b = RISK.loc[BENCH]
        fig.add_scatter(x=[b["Volatility"] * 100], y=[b["Exp. Return"] * 100], mode="markers+text", text=[BENCH],
                        textposition="bottom center", name=BENCH, marker=dict(symbol="diamond", size=13, color="white"))
        fig.update_xaxes(title="volatility %")
        fig.update_yaxes(title="expected return %")
        show(styled(fig, 420, "RISK vs RETURN  (color = view)"))
    with c2:
        cm = rets[TICKERS + [BENCH]].corr()
        fig = go.Figure(go.Heatmap(z=cm.values, x=cm.columns, y=cm.index, zmin=-1, zmax=1,
                                   colorscale=[[0, BLUE], [0.5, PANEL], [1, AMBER]], texttemplate="%{z:.2f}",
                                   colorbar=dict(thickness=10, outlinewidth=0)))
        fig.update_yaxes(autorange="reversed")
        show(styled(fig, 420, "CORRELATION (daily returns)", legend=False))
    fig = go.Figure()
    for t in TICKERS:
        fig.add_scatter(x=rets.index, y=rets[t].rolling(63).std() * np.sqrt(252) * 100, name=t, mode="lines", line=dict(width=1.2))
    fig.update_yaxes(title="annualized vol %")
    show(styled(fig, 330, "ROLLING 3-MONTH VOLATILITY"))

# ===================================================================== 3. technicals
with tabs[3]:
    section("TREND & MOMENTUM BOARD")
    tp = ["Mom 12-1", "Return 3m", "Rel. strength 6m", "HV 20d", "HV 60d", "HV percentile 1y", "% off 52w high"]
    st.dataframe(as_pct(tech.loc[TICKERS], tp), width="stretch",
                 column_config={**pct_cfg(tp), "Price": st.column_config.NumberColumn(format="$%.2f"),
                                "SMA 50": st.column_config.NumberColumn(format="$%.2f"),
                                "SMA 200": st.column_config.NumberColumn(format="$%.2f"),
                                "RSI 14": st.column_config.NumberColumn(format="%.1f"),
                                "MACD hist": st.column_config.NumberColumn(format="%.3f")})
    t = st.selectbox("Chart ticker", TICKERS, key="tech_t")
    px = prices[t].dropna().tail(504)
    full = prices[t].dropna()
    m = metrics.macd(full).tail(len(px))
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, row_heights=[0.6, 0.2, 0.2], vertical_spacing=0.03)
    fig.add_scatter(x=px.index, y=px, name=t, line=dict(color=AMBER, width=1.8), row=1, col=1)
    fig.add_scatter(x=px.index, y=full.rolling(50).mean().tail(len(px)), name="SMA 50", line=dict(color=BLUE, width=1.2), row=1, col=1)
    fig.add_scatter(x=px.index, y=full.rolling(200).mean().tail(len(px)), name="SMA 200", line=dict(color=PURPLE, width=1.2), row=1, col=1)
    fig.add_scatter(x=px.index, y=metrics.rsi(full).tail(len(px)), name="RSI 14", line=dict(color=GREEN, width=1.2), row=2, col=1)
    for lvl in (30, 70):
        fig.add_hline(y=lvl, line=dict(color=GREY, dash="dot", width=1), row=2, col=1)
    fig.add_bar(x=m.index, y=m["Hist"], name="MACD hist", marker_color=np.where(m["Hist"] >= 0, GREEN, RED), row=3, col=1)
    fig.add_scatter(x=m.index, y=m["MACD"], name="MACD", line=dict(color=BLUE, width=1), row=3, col=1)
    fig.add_scatter(x=m.index, y=m["Signal"], name="Signal", line=dict(color=AMBER, width=1), row=3, col=1)
    fig.update_yaxes(title_text="price", row=1, col=1)
    fig.update_yaxes(title_text="RSI", range=[0, 100], row=2, col=1)
    fig.update_yaxes(title_text="MACD", row=3, col=1)
    show(styled(fig, 640, f"{t} · PRICE, MOVING AVERAGES, RSI, MACD (2y)"))
    st.markdown("<div class='qd-note'>Trend score: +50 if price > 200-day average, +50 if 50-day > 200-day (golden cross). "
                "Momentum 12-1 = return from 12 months ago to 1 month ago (skipping the last month avoids short-term reversal). "
                "RSI > 70 often read as overbought, < 30 oversold.</div>", unsafe_allow_html=True)

# ===================================================================== 4. fundamentals & news
with tabs[4]:
    section("VALUATION & QUALITY")
    fdf = pd.DataFrame(FUND).T.loc[TICKERS]
    fdf["Target upside"] = [(f.get("Analyst Target") / tech.loc[t, "Price"] - 1) if f.get("Analyst Target") else np.nan
                            for t, f in FUND.items() if t in TICKERS]
    fdf["News sentiment"] = [SENT[t] for t in TICKERS]
    fdf["Asset Class"] = [ASSET[t] for t in fdf.index]
    fdf["Data source"] = [FUND[t].get("Data source", "–") for t in fdf.index]
    cols = ["Name", "Asset Class", "Data source", "Sector", "Market Cap", "P/E (ttm)", "P/E (fwd)", "PEG", "P/B", "EV/EBITDA", "FCF Yield",
            "Profit Margin", "ROE", "Revenue Growth", "Debt/Equity", "Analyst Target", "Target upside",
            "Analyst Rating", "# Analysts", "Short % Float", "News sentiment"]
    fdf = fdf[[c for c in cols if c in fdf]]
    for c in fdf.columns:
        if c not in ("Name", "Asset Class", "Data source", "Sector", "Analyst Rating"):
            fdf[c] = pd.to_numeric(fdf[c], errors="coerce")
    if "Market Cap" in fdf:
        fdf["Market Cap"] = fdf["Market Cap"] / 1e9
    pcols = ["FCF Yield", "Profit Margin", "ROE", "Revenue Growth", "Target upside", "Short % Float"]
    st.dataframe(as_pct(fdf, pcols), width="stretch",
                 column_config={**pct_cfg(pcols), "Market Cap": st.column_config.NumberColumn("Mkt Cap ($B)", format="%.1f"),
                                **{c: st.column_config.NumberColumn(format="%.2f") for c in
                                   ["P/E (ttm)", "P/E (fwd)", "PEG", "P/B", "EV/EBITDA", "Debt/Equity", "News sentiment"]},
                                "Analyst Target": st.column_config.NumberColumn(format="$%.2f")})
    c1, c2 = st.columns([1, 1.4])
    with c1:
        s = pd.Series(SENT).loc[TICKERS].sort_values()
        fig = go.Figure(go.Bar(x=s.values, y=s.index, orientation="h",
                               marker_color=[GREEN if v > 0.05 else RED if v < -0.05 else GREY for v in s.fillna(0)]))
        fig.update_xaxes(range=[-1, 1], title="average headline sentiment (−1 … +1)")
        show(styled(fig, 80 + 30 * len(s), "NEWS SENTIMENT", legend=False))
        st.markdown(f"<div class='qd-note'>Model: {sentiment.ENGINE}. Scores each headline + summary; the average feeds the Sentiment factor.</div>",
                    unsafe_allow_html=True)
    with c2:
        t = st.selectbox("Headlines for", TICKERS, key="news_t")
        if not NEWS[t]:
            st.info("Yahoo returned no recent headlines for this ticker.")
        for n in NEWS[t]:
            col = GREEN if n["sentiment"] > 0.05 else RED if n["sentiment"] < -0.05 else GREY
            when = n["time"].strftime("%b %d %H:%M") if n["time"] else ""
            title = f"<a href='{n['url']}' target='_blank'>{n['title']}</a>" if n["url"] else n["title"]
            st.markdown(f"<div class='qd-news' style='border-left-color:{col}'>{title}<br>"
                        f"<span class='qd-note'>{n['publisher'] or ''} · {when} · sentiment "
                        f"<b style='color:{col}'>{n['sentiment']:+.2f}</b></span></div>", unsafe_allow_html=True)

# ===================================================================== 5. options lab
with tabs[5]:
    c0, c00, c000 = st.columns([1, 1, 2])
    t = c0.selectbox("Underlying", TICKERS, key="opt_t")
    spot, hv = float(tech.loc[t, "Price"]), float(tech.loc[t, "HV 20d"])
    exps = load_expiries(t) or [SNAP[t]["Expiry"]]
    exp = c00.selectbox("Expiry", exps, index=exps.index(SNAP[t]["Expiry"]) if SNAP[t]["Expiry"] in exps else 0)
    calls, puts, T, src = load_chain(t, exp, spot, RF, hv, QDIV[t])
    iv = opt.atm_iv(calls, puts, spot)
    em = opt.expected_move(spot, iv, T)
    rec = BOARD.loc[t, "Options idea"]
    names = list(opt.STRATEGIES)
    strat = c000.selectbox("Strategy", names, index=names.index(rec) if rec in names else 0,
                           help=f"Signal board suggests: {rec}")
    cards([("Spot", money(spot), t), ("ATM implied vol", pct(iv), "chain: " + (src.split(" · ")[-1] if src.startswith("market") else "model")), ("Realized vol (20d)", pct(hv), "HV20"),
           ("IV / HV", f"{iv / hv:.2f}" if hv else "–", "rich" if iv / hv > rich else "cheap" if iv / hv < cheap else "fair"),
           ("Expected move", f"±{money(em)}", f"±{pct(iv * np.sqrt(T))} by {exp}"), ("Days to expiry", round(T * 365), "calendar days")])
    if "model" in src:
        why = ("Crypto, futures and most indexes have no listed options." if ASSET[t] in ("Crypto", "Commodity future", "Index")
               else "Yahoo and Cboe both failed to send this chain just now (Yahoo often blocks cloud servers).")
        st.warning(f"No market option chain for {t}. {why} The prices below are a model: Black-Scholes using the stock's "
                   "own recent volatility (HV20) as the implied volatility, so the IV/HV ratio will read 1.00.")
    elif "Cboe" in src:
        st.markdown("<div class='qd-note'>Option chain: Cboe delayed quotes (about 15 minutes old during market hours).</div>",
                    unsafe_allow_html=True)
    extra = "" if rec in names else " (no options trade suggested; the ticket below is for exploration)"
    st.markdown(f"<div class='qd-note'>Signal board: <b>{BOARD.loc[t, 'View']}</b> → suggested structure <b>{rec}</b>{extra}. "
                f"<span style='color:{AMBER}'>{strat}:</span> {opt.STRATEGIES.get(strat, '')}</div>", unsafe_allow_html=True)

    legs = opt.build_strategy(strat, calls, puts, spot)
    if not legs:
        st.info("Not enough strikes in this chain to build that strategy. Try another expiry.")
    else:
        sig_pos = float(np.mean([l["iv"] for l in legs if l["kind"] != "stock"]))
        stt = opt.strategy_stats(legs, spot, T, RF, sig_pos)
        gk = opt.strategy_greeks(legs, spot, T, RF)
        cost = opt.strategy_cost(legs)
        section(f"TRADE TICKET · {strat.upper()}")
        tk = pd.DataFrame([{"Action": "BUY" if l["qty"] > 0 else "SELL",
                            "Qty": f"{abs(l['qty']) * (100 if l['kind'] == 'stock' else 1)} {'shares' if l['kind'] == 'stock' else 'contract'}",
                            "Type": l["kind"].upper(), "Strike": l["strike"] if l["kind"] != "stock" else None,
                            "Expiry": exp if l["kind"] != "stock" else "", "Price": l["price"],
                            "IV": l["iv"] * 100 if l["kind"] != "stock" else None} for l in legs])
        st.dataframe(tk, width="stretch", hide_index=True,
                     column_config={"Strike": st.column_config.NumberColumn(format="$%.2f"),
                                    "Price": st.column_config.NumberColumn(format="$%.2f"),
                                    "IV": st.column_config.NumberColumn(format="%.1f%%")})
        cards([("Net " + ("debit" if cost > 0 else "credit"), money(abs(cost) * 100), "per 1-lot (×100)"),
               ("Max profit", money(stt["max_profit"] * 100), "at expiry"), ("Max loss", money(stt["max_loss"] * 100), "at expiry"),
               ("Breakeven(s)", " / ".join(money(b) for b in stt["breakevens"]) or "–", "stock price at expiry"),
               ("Prob. of profit", pct(stt["pop"]), "risk-neutral, lognormal"),
               ("Delta (shares)", f"{gk['delta'] * 100:+.0f}", f"θ {money(gk['theta'] * 100)}/day · Γ {gk['gamma'] * 100:.2f} · vega {money(gk['vega'] * 100)}")])

        c1, c2 = st.columns([1.2, 1])
        lo, hi = spot * max(0.5, 1 - 3.2 * iv * np.sqrt(T)), spot * (1 + 3.2 * iv * np.sqrt(T))
        S = np.linspace(lo, hi, 300)
        with c1:
            fig = go.Figure()
            fig.add_vrect(x0=spot - em, x1=spot + em, fillcolor=AMBER, opacity=0.06, line_width=0,
                          annotation_text="±1σ expected move", annotation_font_color=AMBER, annotation_position="top left")
            fig.add_scatter(x=S, y=opt.strategy_pnl(legs, S, 0, RF) * 100, name="at expiry", line=dict(color=AMBER, width=2.4))
            fig.add_scatter(x=S, y=opt.strategy_pnl(legs, S, T / 2, RF) * 100, name="halfway", line=dict(color=PURPLE, width=1.3, dash="dash"))
            fig.add_scatter(x=S, y=opt.strategy_pnl(legs, S, T, RF) * 100, name="today", line=dict(color=BLUE, width=1.6))
            fig.add_hline(y=0, line=dict(color=GREY, width=1))
            fig.add_vline(x=spot, line=dict(color="white", dash="dot", width=1), annotation_text="spot", annotation_font_color="white",
                          annotation_position="bottom right")
            for b in stt["breakevens"]:
                fig.add_scatter(x=[b], y=[0], mode="markers", marker=dict(color="white", size=8, line=dict(color=AMBER, width=2)),
                                showlegend=False, hovertemplate="breakeven $%{x:.2f}<extra></extra>")
            fig.update_xaxes(title="stock price")
            fig.update_yaxes(title="P&L per 1-lot ($)")
            show(styled(fig, 430, "PAYOFF · TODAY → EXPIRY"))
        with c2:
            days = np.linspace(0, T * 365, 40)
            S2 = np.linspace(lo, hi, 60)
            Z = np.array([opt.strategy_pnl(legs, S2, max(T - d / 365, 0), RF) * 100 for d in days])
            zmax = np.nanmax(np.abs(Z)) or 1
            fig = go.Figure(go.Surface(x=S2, y=days, z=Z, colorscale=[[0, RED], [0.5, "#161b22"], [1, GREEN]], cmin=-zmax, cmax=zmax,
                                       showscale=False, contours=dict(z=dict(show=True, start=0, end=0, size=1, color="white", width=4)),
                                       hovertemplate="S $%{x:.2f}<br>day %{y:.0f}<br>P&L $%{z:.0f}<extra></extra>"))
            fig.update_layout(scene=dict(xaxis_title="stock", yaxis_title="days elapsed", zaxis_title="P&L $",
                                         xaxis=dict(backgroundcolor=PANEL, gridcolor=GRID), yaxis=dict(backgroundcolor=PANEL, gridcolor=GRID),
                                         zaxis=dict(backgroundcolor=PANEL, gridcolor=GRID), camera=dict(eye=dict(x=1.5, y=-1.6, z=0.9))))
            show(styled(fig, 430, "P&L LANDSCAPE (white = breakeven)", legend=False))

        fig = make_subplots(rows=1, cols=4, subplot_titles=["Δ delta (shares)", "Γ gamma", "Θ theta $/day", "vega $/vol pt"])
        G = {k: np.array([opt.strategy_greeks(legs, s, T, RF)[k] * 100 for s in S]) for k in ("delta", "gamma", "theta", "vega")}
        for j, (k, c) in enumerate(zip(G, [AMBER, PURPLE, RED, BLUE]), start=1):
            fig.add_scatter(x=S, y=G[k], line=dict(color=c, width=2), showlegend=False, row=1, col=j)
            fig.add_vline(x=spot, line=dict(color=GREY, dash="dot", width=1), row=1, col=j)
        show(styled(fig, 280, "POSITION GREEKS vs STOCK PRICE (per 1-lot)", legend=False))

    c1, c2 = st.columns([1, 1.1])
    with c1:
        fig = go.Figure()
        for d, name, c in ((calls, "calls", BLUE), (puts, "puts", AMBER)):
            if len(d):
                dd = d[(d["moneyness"] > 0.6) & (d["moneyness"] < 1.4)]
                fig.add_scatter(x=dd["strike"], y=dd["iv"] * 100, mode="lines+markers", name=name, line=dict(color=c), marker=dict(size=4))
        fig.add_hline(y=hv * 100, line=dict(color=GREEN, dash="dash"), annotation_text="HV20 (realized)", annotation_font_color=GREEN)
        fig.add_vline(x=spot, line=dict(color="white", dash="dot", width=1))
        fig.update_xaxes(title="strike")
        fig.update_yaxes(title="implied vol %")
        show(styled(fig, 380, f"VOLATILITY SMILE · {exp}"))
    with c2:
        section("CHAIN NEAR THE MONEY", "Our IV is backed out of the mid price; 'bs price' re-prices it as a check.")
        side = st.radio("Side", ["calls", "puts"], horizontal=True, label_visibility="collapsed")
        d = (calls if side == "calls" else puts)
        d = d[(d["moneyness"] > 0.85) & (d["moneyness"] < 1.15)]
        cols = ["strike", "bid", "ask", "mid", "bs price", "iv", "delta", "gamma", "theta", "vega", "openInterest", "spread %"]
        dd = d[[c for c in cols if c in d]].copy()
        dd["iv"] *= 100
        dd["spread %"] *= 100
        st.dataframe(dd, width="stretch", hide_index=True, height=300,
                     column_config={"iv": st.column_config.NumberColumn("IV", format="%.1f%%"),
                                    "spread %": st.column_config.NumberColumn(format="%.1f%%"),
                                    **{c: st.column_config.NumberColumn(format="%.2f") for c in ["strike", "bid", "ask", "mid", "bs price"]},
                                    **{c: st.column_config.NumberColumn(format="%.4f") for c in ["delta", "gamma", "theta", "vega"]}})

# ===================================================================== 6. market-maker lab
with tabs[6]:
    section("HOW MARKET MAKERS MAKE MONEY",
            "A dealer sells a call slightly above fair value, then buys Δ shares and re-hedges as the stock moves. "
            "Direction no longer matters; the result depends on realized vs implied volatility.")
    with st.container(border=True):
        st.latex(r"d\Pi \;\approx\; \tfrac12\,\Gamma\,S^2\left(\sigma_{impl}^2-\sigma_{real}^2\right)dt")
        st.markdown("<div class='qd-note' style='text-align:center'>σ impl: the volatility in the option price · σ real: how much the stock "
                    "really moves · Γ: how fast Δ changes · dt: one day. Short options earn θ when the stock is calmer than implied.</div>",
                    unsafe_allow_html=True)
    c = st.columns(4)
    mode = c[0].radio("Inputs", ["Textbook (video)", "Live ticker"], horizontal=False)
    if mode == "Live ticker":
        mt = c[0].selectbox("Ticker", TICKERS, key="mm_t")
        s0 = float(tech.loc[mt, "Price"])
        si_def = float(SNAP[mt]["ATM IV"]) if np.isfinite(SNAP[mt]["ATM IV"]) else float(tech.loc[mt, "HV 20d"])
        k_def, r_def, sp_def = float(round(s0, 0 if s0 > 20 else 2)), RF, round(max(0.01, s0 * 0.001), 2)
        d_def = int(max(5, round(SNAP[mt]["Days"] * 252 / 365)))
    else:
        s0, si_def, k_def, d_def, r_def, sp_def = 100.0, 0.20, 100.0, 252, 0.05, 0.10
    S0 = c[1].number_input("Spot S₀", 0.01, 100000.0, s0, 1.0, key=f"s0{mode}")
    K = c[1].number_input("Strike K", 0.01, 100000.0, k_def, 1.0, key=f"k{mode}")
    days = c[1].number_input("Days to expiry (trading)", 5, 756, d_def, 5, key=f"d{mode}")
    r_mm = c[2].number_input("Rate r", 0.0, 0.2, float(r_def), 0.005, format="%.3f", key=f"r{mode}")
    si = c[2].number_input("Implied vol σ impl", 0.02, 3.0, float(round(si_def, 4)), 0.01, format="%.3f", key=f"si{mode}")
    spread = c[2].number_input("Edge vs fair ($/share)", 0.0, 50.0, float(sp_def), 0.01, key=f"sp{mode}")
    pos = c[3].radio("Dealer position", ["short", "long"], horizontal=True, format_func=lambda x: f"{x} the call")
    rehedge = c[3].select_slider("Re-hedge every N days", [1, 2, 5, 10, 21], 1)
    cost = c[3].number_input("Hedge cost (bps)", 0.0, 50.0, 0.0, 0.5)
    c = st.columns(4)
    rv = [c[0].number_input("Realized vol A", 0.01, 3.0, round(si * 0.8, 3), 0.01, key=f"rva{mode}{si}"),
          c[1].number_input("Realized vol B", 0.01, 3.0, round(si, 3), 0.01, key=f"rvb{mode}{si}"),
          c[2].number_input("Realized vol C", 0.01, 3.0, round(si * 1.2, 3), 0.01, key=f"rvc{mode}{si}")]
    n_paths = c[3].select_slider("Monte Carlo paths", [500, 1000, 2000, 4000], 2000)
    T_mm = days / 252

    sims = [run_hedge(S0, K, T_mm, r_mm, si, v, n_paths, rehedge, spread, pos, cost, 35) for v in rv]

    c1, c2 = st.columns(2)
    S = np.linspace(S0 * 0.8, S0 * 1.2, 200)
    C0 = float(opt.bs_price(S0, K, T_mm, r_mm, si))
    D0 = float(opt.bs_greeks(S0, K, T_mm, r_mm, si)["delta"])
    with c1:
        fig = go.Figure()
        fig.add_scatter(x=S, y=opt.bs_price(S, K, T_mm, r_mm, si), name="call price", line=dict(color=BLUE, width=2.4))
        fig.add_scatter(x=S, y=C0 + D0 * (S - S0), name=f"tangent: Δ = {D0:.4f}", line=dict(color=AMBER, width=1.6))
        fig.add_scatter(x=S, y=np.maximum(S - K, 0), name="payoff at expiry", line=dict(color=GREY, width=1, dash="dot"))
        fig.add_scatter(x=[S0], y=[C0], mode="markers+text", text=[f"C = ${C0:.2f}"], textposition="top left",
                        marker=dict(color=BLUE, size=10, line=dict(color="white", width=1.5)), showlegend=False)
        fig.update_xaxes(title="stock price")
        fig.update_yaxes(title="call value")
        show(styled(fig, 380, "CALL PRICE & DELTA (slope)"))
    with c2:
        sign = -1 if pos == "short" else 1
        opt_leg = sign * (opt.bs_price(S, K, T_mm, r_mm, si) - C0)
        hedge_leg = -sign * D0 * (S - S0)
        fig = go.Figure()
        fig.add_scatter(x=S, y=opt_leg, name=f"{pos} call", line=dict(color=RED, width=2))
        fig.add_scatter(x=S, y=hedge_leg, name=f"{-sign * D0:+.2f} sh. Δ hedge", line=dict(color=AMBER, width=2))
        fig.add_scatter(x=S, y=opt_leg + hedge_leg, name="hedged book", line=dict(color=BLUE, width=2.6))
        fig.add_hline(y=0, line=dict(color=GREY, width=1))
        fig.update_xaxes(title="stock price right after the trade")
        fig.update_yaxes(title="P&L per share")
        show(styled(fig, 380, f"{pos.upper()} THE CALL, {'BUY' if sign < 0 else 'SELL'} DELTA SHARES"))

    section("HISTOGRAMS · P&L PER CALL AT EXPIRY", f"{n_paths:,} simulated paths each, implied vol {pct(si)}, edge ${spread:.2f}, "
            f"re-hedged every {rehedge} day(s), cost {cost:.1f} bps.")
    fig = make_subplots(rows=1, cols=3, subplot_titles=[f"realized vol {pct(v, 0)}" for v in rv], shared_yaxes=True)
    for j, (v, res) in enumerate(zip(rv, sims), start=1):
        mu_ = res["summary"]["mean P&L"]
        col = GREEN if mu_ > 0.0 else RED
        fig.add_histogram(x=res["pnl"], nbinsx=60, marker_color=col, opacity=0.85, showlegend=False, row=1, col=j)
        fig.add_vline(x=0, line=dict(color="white", dash="dash", width=1), row=1, col=j)
        fig.add_annotation(text=f"mean {money(mu_)}<br>{pct(res['summary']['% profitable'], 0)} profitable",
                           xref=f"x{j if j > 1 else ''} domain", yref=f"y{j if j > 1 else ''} domain", x=0.02, y=0.98, showarrow=False,
                           align="left", font=dict(color=col, size=11))
    show(styled(fig, 320, None, legend=False))
    summ = pd.DataFrame({pct(v, 0): r_["summary"] for v, r_ in zip(rv, sims)}).T
    summ.index.name = "realized vol"
    summ["formula mean (½ΓS²Δσ²)"] = [r_["approx_pnl"].mean() for r_ in sims]
    st.dataframe(summ, width="stretch",
                 column_config={**{c_: st.column_config.NumberColumn(format="$%.3f") for c_ in summ.columns if c_ != "% profitable"},
                                "% profitable": st.column_config.NumberColumn(format="%.2f")})

    c1, c2 = st.columns([1.3, 1])
    mid = sims[1]
    i = mid["median_path"]
    n_show = min(int(days), 120)
    with c1:
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.62, 0.38], vertical_spacing=0.06,
                            subplot_titles=[f"stock, first {n_show} days (median path, realized vol {pct(rv[1], 0)})",
                                            "shares bought (+) or sold (−) at each re-hedge (opening Δ hedge not shown)"])
        fig.add_scatter(y=mid["S"][i, :n_show + 1], line=dict(color=AMBER, width=2), showlegend=False, row=1, col=1)
        tr = mid["trades"][i, :n_show].copy()
        tr[0] = 0.0   # day-0 opening hedge (Δ shares) would dwarf the daily re-hedges
        fig.add_bar(y=tr, marker_color=np.where(tr >= 0, GREEN, RED), showlegend=False, row=2, col=1)
        fig.update_xaxes(title="trading day", row=2, col=1)
        show(styled(fig, 420, "BUY HIGH, SELL LOW: A LITTLE EACH TIME" if pos == "short" else "SELL HIGH, BUY LOW: GAMMA SCALPING", legend=False))
    with c2:
        res = sims[2]
        fig = go.Figure()
        fig.add_scatter(x=res["approx_pnl"], y=res["pnl"], mode="markers", marker=dict(color=PURPLE, size=4, opacity=0.45), name="paths")
        lim = [float(min(res["pnl"].min(), res["approx_pnl"].min())), float(max(res["pnl"].max(), res["approx_pnl"].max()))]
        fig.add_scatter(x=lim, y=lim, mode="lines", line=dict(color=AMBER, dash="dash"), name="perfect match")
        corr = np.corrcoef(res["pnl"], res["approx_pnl"])[0, 1]
        fig.update_xaxes(title="formula: edge + Σ ½ΓS²(σ²dt − r²)")
        fig.update_yaxes(title="simulated P&L")
        show(styled(fig, 420, f"FORMULA CHECK · correlation {corr:.3f}"))
    st.markdown(f"<div class='qd-note'>Reading it: with realized vol below implied ({pct(rv[0], 0)} < {pct(si, 0)}) a short, hedged call "
                "keeps its theta; above implied, re-hedging (buying after rises, selling after falls) costs more than theta pays. "
                "Set realized = implied with daily hedging and the average P&L ≈ the edge, which is how market makers earn the bid-ask spread. "
                "Use this to judge the Options Lab: when IV/HV is high, selling options has the edge; when low, buying them does.</div>",
                unsafe_allow_html=True)

# ===================================================================== 7. portfolio
with tabs[7]:
    PRICE_NOW = {t: float(tech.loc[t, "Price"]) for t in TICKERS}
    MU_ALL = RISK["Exp. Return"]                      # blended, scenario-adjusted (includes benchmark row)
    _, COV_ALL = portfolio.inputs(prices, list(dict.fromkeys(TICKERS + [BENCH])), 0.0, SC["vol"], 0.0)

    def pf_stats(wd: dict, cash: float = 0.0) -> dict:
        ks = [k for k, v in wd.items() if v > 0]
        wv = np.array([wd[k] for k in ks])
        ret = float(wv @ MU_ALL.loc[ks].values) + cash * RF
        vol = float(np.sqrt(wv @ COV_ALL.loc[ks, ks].values @ wv))
        hist = prices[ks].pct_change(fill_method=None).dropna() @ wv + cash * RF / 252
        return {"Exp. Return": ret, "Volatility": vol, "Sharpe": (ret - RF) / vol if vol else np.nan,
                "Beta": float(sum(wd[k] * RISK.loc[k, "Beta"] for k in ks)), "Max Drawdown (hist.)": metrics.max_drawdown(hist),
                "1-day VaR 95%": float(-np.percentile(hist, 5)) * SC["vol"], "Largest position": max(wv) if len(wv) else np.nan,
                "Holdings": len(ks), "Cash / T-bills": cash, "_hist": hist}

    section("1 · YOUR CURRENT HOLDINGS (optional)", "Type the shares you already own. Leave everything at 0 to build a new portfolio from cash.")
    hk = "hold_" + "_".join(INVESTABLE)
    base_hold = pd.DataFrame({"Ticker": INVESTABLE, "Shares owned": [0] * len(INVESTABLE), "Price": [PRICE_NOW[t] for t in INVESTABLE]})
    edited = st.data_editor(base_hold, key=hk, hide_index=True, disabled=["Ticker", "Price"], width="stretch",
                            column_config={"Shares owned": st.column_config.NumberColumn(min_value=0, step=1, format="%d"),
                                           "Price": st.column_config.NumberColumn(format="$%.2f")})
    shares_now = pd.Series(pd.to_numeric(edited["Shares owned"], errors="coerce").fillna(0).clip(lower=0).values, index=INVESTABLE)
    value_now = float(sum(shares_now[t] * PRICE_NOW[t] for t in INVESTABLE))
    cur_w = {t: shares_now[t] * PRICE_NOW[t] / value_now for t in INVESTABLE} if value_now > 0 else {}
    if value_now > 0:
        st.markdown(f"<div class='qd-note'>Current portfolio value: <b>{money(value_now, 0)}</b></div>", unsafe_allow_html=True)

    section("2 · TARGET PORTFOLIO")
    c = st.columns(5)
    uni = c[0].radio("Universe", ["BUY-rated", "BUY + HOLD", "All tickers"], index=1)
    method = c[1].selectbox("Weighting", ["Maximum Sharpe", "Minimum variance", "Inverse volatility", "Equal weight"])
    max_w = c[2].slider("Max weight per stock", 0.10, 1.0, 0.35, 0.05)
    capital = c[3].number_input("Capital ($)", 1000, 100_000_000, int(round(value_now)) if value_now >= 1000 else 100_000, 1000,
                                help="Defaults to your current portfolio value if you entered holdings.")
    use_regime = c[4].checkbox("Hold T-bills per market regime", True,
                               help=f"Regime {REG['label']}: keep {pct(1 - REG['equity_allocation'], 0)} in T-bills, rest in stocks.")
    pick = {"BUY-rated": ["BUY"], "BUY + HOLD": ["BUY", "HOLD"], "All tickers": ["BUY", "HOLD", "AVOID", "n/a"]}[uni]
    names = [t for t in BOARD.index if BOARD.loc[t, "View"] in pick and t in INVESTABLE]
    if len(names) < 2:
        st.info(f"Only {len(names)} name(s) in '{uni}' under {active}; using all tickers instead.")
        names = [t for t in BOARD.index if t in INVESTABLE]
    if len(names) < 2:
        st.info("Portfolio construction needs at least 2 tickers. Add more in the sidebar.")
    else:
        mu = MU_ALL.loc[names]
        cov = COV_ALL.loc[names, names]
        w = portfolio.weights(method, mu, cov, RF, max_w)
        eq = REG["equity_allocation"] if use_regime else 1.0
        cash = 1 - eq
        tgt_w = {t: float(wi) * eq for t, wi in zip(names, w)}
        T_ = pf_stats(tgt_w, cash)
        cards([("Holdings", T_["Holdings"], uni), ("Exp. return", pct(T_["Exp. Return"]), f"blended · {active}"),
               ("Volatility", pct(T_["Volatility"]), "annual"), ("Sharpe", f"{T_['Sharpe']:.2f}", f"rf {pct(RF)}"),
               ("In T-bills", pct(cash, 0), REG["label"] if use_regime else "regime off"),
               ("1-day VaR 95%", money(T_["1-day VaR 95%"] * capital, 0), f"on {money(capital, 0)}")])

        c1, c2 = st.columns([1.3, 1])
        with c1:
            rp = portfolio.random_portfolios(mu, cov, RF)
            fr = portfolio.frontier(mu, cov, max_w)
            ps = portfolio.stats(w, mu, cov, RF)
            fig = go.Figure()
            fig.add_scatter(x=rp["Volatility"] * 100, y=rp["Exp. Return"] * 100, mode="markers", name="random portfolios",
                            marker=dict(size=4, color=rp["Sharpe"], colorscale=[[0, "#30363d"], [1, AMBER]], opacity=0.6,
                                        colorbar=dict(title="Sharpe", thickness=10, outlinewidth=0)))
            fig.add_scatter(x=fr["Volatility"] * 100, y=fr["Exp. Return"] * 100, mode="lines", name="efficient frontier", line=dict(color=BLUE, width=3))
            ms = portfolio.stats(portfolio.weights("Maximum Sharpe", mu, cov, RF, max_w), mu, cov, RF)
            xs = np.linspace(0, fr["Volatility"].max() * 1.1, 20)
            fig.add_scatter(x=xs * 100, y=(RF + ms["Sharpe"] * xs) * 100, mode="lines", name="capital market line", line=dict(color=GREY, dash="dot"))
            for t in names:
                fig.add_scatter(x=[np.sqrt(cov.loc[t, t]) * 100], y=[mu[t] * 100], mode="markers+text", text=[t], textposition="top center",
                                marker=dict(color="white", size=7), showlegend=False)
            fig.add_scatter(x=[ps["Volatility"] * 100], y=[ps["Exp. Return"] * 100], mode="markers", name=f"stocks only: {method}",
                            marker=dict(symbol="star", size=20, color=GREEN, line=dict(color="white", width=1)))
            if cur_w:
                cs = pf_stats(cur_w)
                fig.add_scatter(x=[cs["Volatility"] * 100], y=[cs["Exp. Return"] * 100], mode="markers", name="your holdings",
                                marker=dict(symbol="x", size=14, color=RED, line=dict(color="white", width=1)))
            fig.update_xaxes(title="volatility %")
            fig.update_yaxes(title="expected return % (blended)")
            styled(fig, 500, "EFFICIENT FRONTIER")
            fig.update_layout(legend=dict(y=-0.12, yanchor="top", x=0, xanchor="left"))
            show(fig)
        with c2:
            alloc = pd.DataFrame({"Weight": [tgt_w[t] for t in names],
                                  "Risk contribution": portfolio.risk_contribution(w, cov.values)}, index=names)
            alloc = alloc.sort_values("Weight", ascending=False)
            fig = go.Figure()
            fig.add_bar(x=alloc.index, y=alloc["Weight"] * 100, name="capital weight", marker_color=AMBER)
            fig.add_bar(x=alloc.index, y=alloc["Risk contribution"] * 100, name="share of stock risk", marker_color=PURPLE)
            if cur_w:
                fig.add_bar(x=alloc.index, y=[cur_w.get(t, 0) * 100 for t in alloc.index], name="your current weight", marker_color=GREY)
            fig.update_layout(barmode="group")
            fig.update_yaxes(title="%")
            show(styled(fig, 460, "WEIGHTS vs RISK CONTRIBUTION"))

        section("3 · SIDE-BY-SIDE COMPARISON", "Expected figures use the blended expected returns under the active scenario; drawdown and VaR are historical.")
        eqw = {t: 1 / len(INVESTABLE) for t in INVESTABLE}
        cands = {f"Target ({method})": (tgt_w, cash), "Equal weight (all investable)": (eqw, 0.0)}
        if cur_w:
            cands["Your holdings"] = (cur_w, 0.0)
        cands[BENCH] = ({BENCH: 1.0}, 0.0)
        CMP = {k: pf_stats(*v) for k, v in cands.items()}
        cmp_df = pd.DataFrame({k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in CMP.items()}).T
        pcc = ["Exp. Return", "Volatility", "Max Drawdown (hist.)", "1-day VaR 95%", "Largest position", "Cash / T-bills"]
        st.dataframe(as_pct(cmp_df.astype(float), pcc), width="stretch",
                     column_config={**pct_cfg(pcc), "Sharpe": st.column_config.NumberColumn(format="%.2f"),
                                    "Beta": st.column_config.NumberColumn(format="%.2f"), "Holdings": st.column_config.NumberColumn(format="%d")})
        fig = go.Figure()
        for (k, v), col in zip(CMP.items(), [AMBER, BLUE, RED, "white"] if cur_w else [AMBER, BLUE, "white"]):
            g = (1 + v["_hist"]).cumprod()
            fig.add_scatter(x=g.index, y=g, name=k, line=dict(color=col, width=2 if k.startswith("Target") else 1.3,
                                                              dash="dot" if k == BENCH else None))
        show(styled(fig, 320, "HISTORICAL GROWTH OF $1 WITH TODAY'S WEIGHTS (in-sample: flatters optimized portfolios)"))

        c1, c2 = st.columns([1.25, 1])
        with c1:
            section("4 · REBALANCING TRADES", f"From your current holdings to the target, investing {money(capital, 0)}. Whole shares only.")
            rows = []
            for t in INVESTABLE:
                tgt_sh = int(np.floor(tgt_w.get(t, 0) * capital / PRICE_NOW[t]))
                d = tgt_sh - int(shares_now[t])
                rows.append({"Ticker": t, "Current shares": int(shares_now[t]), "Target shares": tgt_sh,
                             "Trade": f"BUY {d}" if d > 0 else f"SELL {-d}" if d < 0 else "–", "$ amount": d * PRICE_NOW[t],
                             "Target weight": tgt_w.get(t, 0) * 100})
            reb = pd.DataFrame(rows)
            invested = float((reb["Target shares"] * reb["Ticker"].map(PRICE_NOW)).sum())
            st.dataframe(reb, width="stretch", hide_index=True,
                         column_config={"$ amount": st.column_config.NumberColumn(format="$%.0f"),
                                        "Target weight": st.column_config.NumberColumn(format="%.1f%%")})
            st.markdown(f"<div class='qd-note'>Stocks after trades: {money(invested, 0)} · T-bills / cash: {money(capital - invested, 0)}"
                        f"{' (includes the regime buffer)' if use_regime and cash > 0 else ''}.</div>", unsafe_allow_html=True)
        with c2:
            section("5 · SECTOR / ASSET-CLASS EXPOSURE")
            sec = lambda wd: pd.Series({(FUND.get(t, {}).get("Sector") or "Unknown"): 0.0 for t in wd}).add(
                pd.Series([wd[t] for t in wd], index=[FUND.get(t, {}).get("Sector") or "Unknown" for t in wd]).groupby(level=0).sum(), fill_value=0)
            st_t = sec(tgt_w)
            if cash > 0:
                st_t["T-bills / cash"] = cash
            fig = go.Figure()
            fig.add_bar(y=st_t.index, x=st_t.values * 100, orientation="h", name="target", marker_color=AMBER)
            if cur_w:
                st_c = sec(cur_w).reindex(st_t.index).fillna(0)
                fig.add_bar(y=st_c.index, x=st_c.values * 100, orientation="h", name="current", marker_color=GREY)
            fig.update_layout(barmode="group")
            fig.update_xaxes(title="% of capital")
            show(styled(fig, 80 + 40 * len(st_t), None))
            top = st_t.drop("T-bills / cash", errors="ignore")
            if len(top) and top.max() > 0.4:
                st.markdown(f"<div class='qd-note' style='color:{RED}'>⚠ {top.idxmax()} is {pct(top.max(), 0)} of the portfolio, "
                            "a concentration risk.</div>", unsafe_allow_html=True)

        section("6 · 1-YEAR MONTE CARLO SIMULATION",
                "Re-samples real historical days in 5-day blocks (keeps crash days, fat tails and correlations), re-centred on the "
                "blended expected returns and scaled by the scenario's volatility multiplier.")
        c = st.columns([1.2, 1, 3])
        which = c[0].radio("Simulate", list(k for k in cands if k != BENCH))
        npaths = c[1].select_slider("Paths", [1000, 2000, 5000], 2000)
        sim_w, sim_cash = cands[which]
        start_val = value_now if which == "Your holdings" else capital
        MC = forecast.monte_carlo(prices, sim_w, MU_ALL.to_dict(), SC["vol"], sim_cash, RF, n_paths=npaths)
        if MC:
            stt = MC["stats"]
            cards([("Median value in 1y", money(start_val * (1 + stt["Median 1y return"]), 0), f"{stt['Median 1y return'] * 100:+.1f}%"),
                   ("Chance of any loss", pct(stt["P(any loss)"], 0), "after 1 year"),
                   ("Chance of losing >10%", pct(stt["P(loss > 10%)"], 0), money(start_val * 0.1, 0)),
                   ("Chance of losing >20%", pct(stt["P(loss > 20%)"], 0), money(start_val * 0.2, 0)),
                   ("1-year VaR 95%", money(stt["1y VaR 95%"] * start_val, 0), "loss in a 1-in-20 year"),
                   ("1-year CVaR 95%", money(stt["1y CVaR 95%"] * start_val, 0), "average of those bad years")])
            c1, c2 = st.columns([1.5, 1])
            with c1:
                bd = MC["bands"] * start_val
                x = pd.bdate_range(prices.index[-1], periods=len(bd))
                fig = go.Figure()
                fig.add_scatter(x=list(x) + list(x[::-1]), y=list(bd["p95"]) + list(bd["p05"][::-1]), fill="toself",
                                fillcolor="rgba(88,166,255,0.10)", line=dict(width=0), name="5–95%")
                fig.add_scatter(x=list(x) + list(x[::-1]), y=list(bd["p75"]) + list(bd["p25"][::-1]), fill="toself",
                                fillcolor="rgba(88,166,255,0.25)", line=dict(width=0), name="25–75%")
                fig.add_scatter(x=x, y=bd["p50"], name="median", line=dict(color=AMBER, width=2))
                fig.add_hline(y=start_val, line=dict(color=GREY, dash="dot"))
                fig.update_yaxes(title="portfolio value $")
                show(styled(fig, 380, f"FAN CHART · {which}"))
            with c2:
                tv = MC["terminal"] * 100
                bins = dict(start=float(tv.min()), end=float(tv.max()), size=float((tv.max() - tv.min()) / 60 or 1))
                fig = go.Figure()
                fig.add_histogram(x=tv[tv < 0], xbins=bins, marker_color=RED, name="loss")
                fig.add_histogram(x=tv[tv >= 0], xbins=bins, marker_color=GREEN, name="gain")
                fig.update_layout(barmode="overlay")
                fig.add_vline(x=0, line=dict(color="white", dash="dash"))
                fig.add_vline(x=-stt["1y VaR 95%"] * 100, line=dict(color=RED, dash="dot"), annotation_text="VaR 95%",
                              annotation_font_color=RED)
                fig.update_xaxes(title="1-year return %")
                show(styled(fig, 380, "DISTRIBUTION OF 1-YEAR OUTCOMES", legend=False))

        section("7 · CRISIS REPLAY", "How today's weights would have done, buy-and-hold, through real market crashes (10 years of data).")
        with st.spinner("Loading 10 years of prices…"):
            LONG = load_long_prices(tuple(TICKERS), BENCH)
        if LONG is None or LONG.empty:
            st.info("Could not load long price history.")
        else:
            reps = {k: forecast.crisis_replay(LONG, v[0], BENCH) for k, v in cands.items() if k != BENCH}
            first = next(iter(reps.values()))
            fig = go.Figure()
            for (k, rdf), col in zip(reps.items(), [AMBER, BLUE, RED]):
                fig.add_bar(x=rdf.index, y=rdf["Portfolio"] * 100, name=k, marker_color=col)
            fig.add_bar(x=first.index, y=first[BENCH] * 100, name=BENCH, marker_color="white")
            fig.update_layout(barmode="group")
            fig.update_yaxes(title="return during crisis %")
            show(styled(fig, 340, "CRISIS RETURNS (stocks only, no T-bill buffer)"))
            tbl = reps[f"Target ({method})"].copy()
            pcr = ["Portfolio", BENCH, "Portfolio worst drawdown", "vs benchmark"]
            st.dataframe(as_pct(tbl, pcr), width="stretch", column_config=pct_cfg(pcr))
            st.markdown("<div class='qd-note'>Stocks with no price history at the time are left out and the rest re-weighted (see "
                        "Coverage). Past crises are examples, not forecasts; the next one may hit different sectors.</div>",
                        unsafe_allow_html=True)

# ===================================================================== 8. backtest
with tabs[8]:
    section("WALK-FORWARD BACKTEST · TREND + MOMENTUM RULE",
            "Each month end, hold (equal weight) every stock above its moving average with positive 12-1 momentum, using only data "
            "known at that date. Cash earns the risk-free rate. Fundamentals/news are excluded (no free history), so this tests the "
            "price-based part of the signal only.")
    c = st.columns(4)
    sma = c[0].select_slider("Moving average (days)", [50, 100, 150, 200], 200)
    mom = c[1].select_slider("Momentum lookback (months)", [3, 6, 9, 12], 12)
    bcost = c[2].number_input("Trading cost (bps per $ traded)", 0.0, 100.0, 10.0, 1.0)
    topn = c[3].select_slider("Max holdings", ["all"] + list(range(1, len(TICKERS) + 1)), "all")
    res = run_backtest(prices, tuple(TICKERS), BENCH, RF, sma, mom * 21, bcost, None if topn == "all" else int(topn))
    if not res:
        st.info("Not enough history for this setting. Choose a longer price history (5y or 10y) in the sidebar.")
    else:
        tb = res["table"]
        cards([("Strategy CAGR", pct(tb.loc["Strategy", "CAGR"]), f"{res['start']:%Y-%m} → {res['end']:%Y-%m}"),
               (f"{BENCH} CAGR", pct(tb.loc[BENCH, "CAGR"]), "buy & hold"),
               ("Strategy Sharpe", f"{tb.loc['Strategy', 'Sharpe']:.2f}", f"{BENCH} {tb.loc[BENCH, 'Sharpe']:.2f}"),
               ("Max drawdown", pct(tb.loc["Strategy", "Max Drawdown"]), f"{BENCH} {pct(tb.loc[BENCH, 'Max Drawdown'])}"),
               ("Months beating bench", pct(res["hit_rate"], 0), "hit rate"),
               ("Avg turnover", pct(tb.loc["Strategy", "Avg. turnover / rebalance"], 0), "per rebalance")])
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.68, 0.32], vertical_spacing=0.05)
        for col_, c_ in zip(res["curves"].columns, [AMBER, "white", BLUE]):
            fig.add_scatter(x=res["curves"].index, y=res["curves"][col_], name=col_, line=dict(color=c_, width=2 if col_ == "Strategy" else 1.3,
                            dash="dot" if col_ == BENCH else None), row=1, col=1)
            dd = res["curves"][col_] / res["curves"][col_].cummax() - 1
            fig.add_scatter(x=dd.index, y=dd * 100, line=dict(color=c_, width=1), showlegend=False, row=2, col=1)
        fig.update_yaxes(title_text="growth of $1", row=1, col=1)
        fig.update_yaxes(title_text="drawdown %", row=2, col=1)
        show(styled(fig, 520, "EQUITY CURVES & DRAWDOWNS (after costs)"))
        c1, c2 = st.columns([1.2, 1])
        pcb = ["CAGR", "Volatility", "Max Drawdown", "Best day", "Worst day", "Avg. turnover / rebalance"]
        c1.dataframe(as_pct(tb, pcb), width="stretch", column_config={**pct_cfg(pcb), "Sharpe": st.column_config.NumberColumn(format="%.2f")})
        c2.dataframe(res["log"].tail(12).iloc[::-1], width="stretch", hide_index=True,
                     column_config={"Date": st.column_config.DateColumn(format="YYYY-MM-DD")})
        st.markdown("<div class='qd-note'>Caveat: the ticker list itself was chosen today (survivorship / selection bias), "
                    "so past results flatter the strategy. Past performance does not guarantee future results.</div>", unsafe_allow_html=True)

# ===================================================================== 9. method & checks
with tabs[9]:
    section("DATA FRESHNESS", f"Newest trading day expected: {EXPECTED_DAY:%a %b %d, %Y}. Each price comes from the first source "
            "that has it: long history → 5-day refresh → live chart quote → 1-minute live quote.")
    _rows = []
    for sym in list(dict.fromkeys(TICKERS + [BENCH])):
        stt = PSTATUS.get(sym, {})
        lq = QUOTES.get(sym)
        ld = stt.get("last_date")
        _rows.append({"Ticker": sym, "Newest daily close": ld.strftime("%a %b %d") if ld is not None else "–",
                      "Daily source": stt.get("source", "–"),
                      "Live quote time (ET)": lq["last_time"].strftime("%b %d %I:%M %p") if lq else "unavailable",
                      "Price used": float(tech.loc[sym, "Price"]) if sym in tech.index else float(prices[sym].dropna().iloc[-1]),
                      "Price source": PRICE_SRC.get(sym, "official daily close"),
                      "Company data": FUND.get(sym, {}).get("Data source", "–") if sym in FUND else "–",
                      "Option chain": (SNAP[sym]["Chain"].split(" · ")[-1] if SNAP[sym]["Chain"].startswith("market") else "model (none available)")
                                      if sym in SNAP else "–",
                      "Up to date": bool((ld is not None and pd.Timestamp(ld).normalize() >= EXPECTED_DAY) or
                                         (lq is not None and lq["regular_time"].tz_localize(None).normalize() >= EXPECTED_DAY))})
    st.dataframe(pd.DataFrame(_rows), width="stretch", hide_index=True,
                 column_config={"Price used": st.column_config.NumberColumn(format="$%.2f"),
                                "Up to date": st.column_config.CheckboxColumn()})

    section("LIVE CALCULATION CHECKS", "Recomputed independently every time the app runs.")
    chk = []
    c_ = float(opt.bs_price(100, 100, 1, 0.05, 0.2, "call"))
    p_ = float(opt.bs_price(100, 100, 1, 0.05, 0.2, "put"))
    chk.append(("Black-Scholes textbook call (S=K=100, T=1, r=5%, σ=20%) = 10.4506", f"{c_:.4f}", abs(c_ - 10.4506) < 1e-4))
    chk.append(("Black-Scholes textbook put = 5.5735", f"{p_:.4f}", abs(p_ - 5.5735) < 1e-4))
    chk.append(("Put-call parity: C − P = S − K·e^(−rT)", f"{c_ - p_:.6f} vs {100 - 100 * np.exp(-0.05):.6f}",
                abs((c_ - p_) - (100 - 100 * np.exp(-0.05))) < 1e-9))
    ivr = opt.implied_vol(c_, 100, 100, 1, 0.05, "call")
    chk.append(("Implied vol round trip recovers 20%", pct(ivr, 4), abs(ivr - 0.2) < 1e-6))
    t0 = TICKERS[0]
    r0 = prices[t0].pct_change(fill_method=None).dropna()
    man = (r0.mean() * 252 - RF) / (r0.std() * np.sqrt(252))
    base_risk = metrics.risk_table(prices, BENCH, RF)
    chk.append((f"Sharpe for {t0} recomputed by hand (no scenario adj.)", f"{man:.4f} vs {base_risk.loc[t0, 'Sharpe']:.4f}",
                abs(man - base_risk.loc[t0, "Sharpe"]) < 1e-9))
    chk.append((f"{BENCH} beta vs itself = 1", f"{base_risk.loc[BENCH, 'Beta']:.6f}", abs(base_risk.loc[BENCH, "Beta"] - 1) < 1e-9))
    hs = run_hedge(100.0, 100.0, 1.0, 0.05, 0.2, 0.2, 2000, 1, 0.10, "short", 0.0, 1)
    chk.append(("Hedged short call with realized = implied earns ≈ edge ($0.105)", money(hs["summary"]["mean P&L"], 3),
                abs(hs["summary"]["mean P&L"] - 0.10 * np.exp(0.05)) < 0.08))
    cq = float(opt.bs_price(100, 95, 0.5, 0.04, 0.25, "call", 0.03))
    pq = float(opt.bs_price(100, 95, 0.5, 0.04, 0.25, "put", 0.03))
    rhs = 100 * np.exp(-0.03 * 0.5) - 95 * np.exp(-0.04 * 0.5)
    chk.append(("Put-call parity with 3% dividend: C − P = S·e^(−qT) − K·e^(−rT)", f"{cq - pq:.6f} vs {rhs:.6f}", abs(cq - pq - rhs) < 1e-9))
    pt = er_parts(t0, RF)
    man_b = sum(er_w[k] * pt[k] for k in er_w if np.isfinite(pt[k])) / sum(er_w[k] for k in er_w if np.isfinite(pt[k]))
    exp_chk = man_b - SC["haircut"] - SC["fee"]
    chk.append((f"Blended expected return for {t0} recomputed by hand", f"{pct(exp_chk, 3)} vs {pct(RISK.loc[t0, 'Exp. Return'], 3)}",
                abs(exp_chk - RISK.loc[t0, "Exp. Return"]) < 1e-9))
    mc_chk = forecast.monte_carlo(prices, {t0: 1.0}, {t0: 0.10}, 1.0, 0.0, RF, n_paths=4000)
    chk.append(("Monte Carlo mean ≈ target (10% expected → e^0.10 − 1 = 10.5%)", pct(mc_chk["stats"]["Mean 1y return"]),
                abs(mc_chk["stats"]["Mean 1y return"] - (np.exp(0.10) - 1)) < 0.04))
    wsum = BOARD["Score"].between(0, 100).all()
    chk.append(("All composite scores within 0–100", "yes" if wsum else "no", bool(wsum)))
    st.dataframe(pd.DataFrame(chk, columns=["Check", "Result", "Pass"]), width="stretch", hide_index=True,
                 column_config={"Pass": st.column_config.CheckboxColumn()})

    section("EXCEL EXPORT WITH HAND-CHECK SHEET",
            "The 'Hand Check' sheet recomputes a Sharpe ratio and a Black-Scholes price using live Excel formulas next to Python's numbers.")
    c1, c2 = st.columns([1, 3])
    hc = c1.selectbox("Hand-check ticker", TICKERS)
    if c1.button("Build Excel file", width="stretch"):
        sp, hvx = float(tech.loc[hc, "Price"]), float(tech.loc[hc, "HV 20d"])
        Kx, Tx = float(round(sp)), 45 / 365
        bs_in = {"S": sp, "K": Kx, "T": Tx, "r": RF, "sigma": hvx}
        bs_py = {"call": float(opt.bs_price(sp, Kx, Tx, RF, hvx, "call")), "put": float(opt.bs_price(sp, Kx, Tx, RF, hvx, "put"))}
        sv_out = pd.DataFrame({n: b["View"] for n, (b, _) in BOARDS.items()})
        for n, (b, _) in BOARDS.items():
            sv_out[f"{n} score"] = b["Score"]
        st.session_state.xlsx = export.build_workbook(
            {"Signal Board": view, "Scenarios": sv_out, "Risk": RISK, "Technicals": tech, "Fundamentals": fdf,
             "Options Snapshot": SNAP_DF,
             "Expected Returns": pd.DataFrame({t: {**er_parts(t, RF), "Blend": forecast.blend(er_parts(t, RF), er_w),
                                                   "Scenario-adjusted": RISK.loc[t, "Exp. Return"]} for t in TICKERS + [BENCH]}).T,
             "Market Regime": pd.DataFrame({"Value": {**REG["readings"], **{f"Score · {k}": v for k, v in REG["parts"].items()},
                                                      "Regime score": REG["score"], "Suggested stock allocation": REG["equity_allocation"]}})},
            prices, hc, float(base_risk.loc[hc, "Sharpe"]), RF, bs_in, bs_py)
    if "xlsx" in st.session_state:
        c2.download_button("⬇ Download QuantDesk_analysis.xlsx", st.session_state.xlsx,
                           file_name=f"QuantDesk_analysis_{datetime.now():%Y-%m-%d}.xlsx",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

    section("METHODOLOGY")
    st.markdown(r"""
| Quantity | Definition |
|---|---|
| Expected return | blend of historical mean (×252), CAPM (r<sub>f</sub> + β × equity premium) and analyst-target upside, weighted in the sidebar, − scenario return cut − annual fee |
| Volatility forecast | EWMA (RiskMetrics, λ = 0.94): σ²<sub>t</sub> = λσ²<sub>t−1</sub> + (1−λ)r²<sub>t−1</sub>, annualized |
| 12-month price range | lognormal: median = S·e<sup>(μ − σ²/2)</sup>, 90% range = median × e<sup>±1.645σ</sup> |
| Market regime | average of VIX score (35 − VIX)/(35 − 12), yield-curve score 50 + 50 × (10y − 3m)/1.5 pts, trend score 50 + 500 × (index / 200d − 1); per stock: 50 + (regime − 50) × β |
| Monte Carlo | 1-year block bootstrap (5-day blocks) of real daily returns, re-centred on expected returns |
| Crisis replay | buy-and-hold return of today's weights over 2018 Q4, Feb–Mar 2020 and 2022 |
| Volatility | stdev of daily returns × √252 × scenario vol multiplier |
| Sharpe / Sortino | (return − r<sub>f</sub>) / volatility ; Sortino uses downside deviation only |
| Beta / Jensen's alpha | cov(stock, benchmark) / var(benchmark) ; return − [r<sub>f</sub> + β(benchmark − r<sub>f</sub>)] |
| VaR / CVaR 95% | 5th-percentile daily loss / average loss beyond it (historical) |
| Momentum 12-1 | price 1 month ago / price 12 months ago − 1 |
| Black-Scholes-Merton | C = S·e<sup>−qT</sup>·N(d₁) − K·e<sup>−rT</sup>·N(d₂),  d₁ = [ln(S/K) + (r − q + σ²/2)T] / σ√T,  q = dividend yield |
| Greeks | Δ = N(d₁); Γ = φ(d₁)/(Sσ√T); vega = S·φ(d₁)√T; θ per calendar day |
| Implied vol | σ that makes Black-Scholes equal the market mid price (Brent root-finder) |
| Expected move | S × IV × √T (one standard deviation) |
| Prob. of profit | probability the expiry P&L > 0 under a lognormal distribution using the option IV |
| Hedging P&L | dΠ ≈ ½ Γ S² (σ²<sub>impl</sub> − σ²<sub>real</sub>) dt per step, simulated with Monte Carlo |
""", unsafe_allow_html=True)
    st.markdown(f"""
**Factor scores (0–100)** · Risk-adj. return = 50 + 25 × Sharpe · Trend = 50 (price > 200d) + 50 (50d > 200d) ·
Momentum = 50 + 100 × (12-1 return) · Valuation = avg of analyst-target upside (50 + 200 × upside) and PEG (100 − 40 × (PEG − 0.5)) ·
Sentiment = 50 + 50 × headline score · Stability = avg of (100 − 200 × (vol − 15%)) and (100 + 150 × max drawdown) ·
Market regime = 50 + (regime score − 50) × β.
Composite = weighted average of available factors (missing factors are skipped and weights re-normalized).

**Options structure rule** · direction from the view; structure from IV/HV: cheap (< {cheap}) → buy options, rich (> {rich}) → sell premium,
in between → spreads. Grounded in the hedging formula above: options are worth buying when realized vol is likely to exceed implied.

**Assumptions & limitations**
- No model predicts prices. Expected returns are estimates with wide error bands (see the tear sheet's standard-error bar); the scenarios show how sensitive the advice is.
- Analyst targets tend to be optimistic, which is why they are capped at ±50% and get only part of the weight.
- The market regime uses today's readings; regimes can change quickly.
- Sharpe quirk: for a stock with *negative* excess return, higher volatility makes Sharpe *less* negative. The separate Stability factor offsets this.
- Black-Scholes assumes constant volatility and European exercise (dividends are included as a continuous yield); US single-stock options are American and the smile shows vol is not constant.
- Yahoo data is free, delayed and occasionally missing or stale (especially option quotes after hours); bid/ask may be zero outside market hours.
- News sentiment is a lexicon model on headlines only; it misreads sarcasm, context and already-priced news.
- No taxes, margin requirements or early assignment are modeled. Education only, not financial advice.
""")
st.markdown(f"<hr style='border-color:{GRID}'><div class='qd-note' style='text-align:center'>values from Yahoo Finance · "
            "education only · not financial advice</div>", unsafe_allow_html=True)
