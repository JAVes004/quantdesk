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

from engine import backtest, data, export, metrics, portfolio, scoring, sentiment, simulate
from engine import options as opt

st.set_page_config(page_title="Quant Desk", page_icon="▌", layout="wide", initial_sidebar_state="expanded")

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
@st.cache_data(ttl=3600, show_spinner=False)
def load_prices(tickers: tuple, bench: str, period: str):
    return data.get_prices(list(tickers), bench, period)


@st.cache_data(ttl=3600, show_spinner=False)
def load_fund(t):
    return data.get_fundamentals(t)


@st.cache_data(ttl=1800, show_spinner=False)
def load_news(t):
    return sentiment.score_headlines(data.get_news(t, 12))


@st.cache_data(ttl=3600, show_spinner=False)
def load_earnings(t):
    return data.get_next_earnings(t)


@st.cache_data(ttl=900, show_spinner=False)
def load_expiries(t):
    return data.get_expiries(t)


@st.cache_data(ttl=900, show_spinner=False)
def load_chain(t, expiry, spot, r, hv):
    """Cleaned chain for one expiry.  Falls back to a model chain (IV = HV) if Yahoo has none."""
    T = data.years_to(expiry)
    calls_raw, puts_raw = data.get_chain(t, expiry)
    calls = opt.clean_chain(calls_raw, spot, T, r, "call")
    puts = opt.clean_chain(puts_raw, spot, T, r, "put")
    source = "market"
    if calls.empty or puts.empty:
        step = max(round(spot * 0.025, 0), 0.5)
        ks = np.arange(max(step, round(spot * 0.6 / step) * step), spot * 1.4, step)
        mk = lambda kind: pd.DataFrame({"strike": ks, "bid": 0.0, "ask": 0.0,
                                        "lastPrice": opt.bs_price(spot, ks, T, r, hv, kind),
                                        "impliedVolatility": hv, "volume": 0, "openInterest": 0})
        calls, puts = opt.clean_chain(mk("call"), spot, T, r, "call"), opt.clean_chain(mk("put"), spot, T, r, "put")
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
                           help="Comma or space separated, e.g. AAPL MSFT NVDA")
        bench_in = st.text_input("Benchmark", st.session_state.run_args[1])
        period_in = st.selectbox("Price history", ["2y", "3y", "5y", "10y"],
                                 index=["2y", "3y", "5y", "10y"].index(st.session_state.run_args[2]))
        if st.form_submit_button("▶  RUN ANALYSIS", width="stretch", type="primary"):
            parsed = [t.strip().upper() for t in txt.replace(",", " ").split() if t.strip()]
            st.session_state.run_args = (tuple(dict.fromkeys(parsed))[:20], bench_in.strip().upper() or "SPY", period_in)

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
        st.caption("Return cut and fee are subtracted from the historical annual return; Vol × scales volatility.")
    with st.expander("Signal weights & thresholds"):
        weights = {f: st.slider(f, 0, 50, scoring.DEFAULT_WEIGHTS[f], 5) for f in scoring.FACTORS}
        buy_th = st.slider("BUY if score ≥", 50, 90, 65)
        avoid_th = st.slider("AVOID if score <", 10, 50, 40)
        cheap = st.slider("Options 'cheap' if IV/HV <", 0.6, 1.0, 0.95, 0.05)
        rich = st.slider("Options 'rich' if IV/HV >", 1.0, 2.0, 1.25, 0.05)
    with st.expander("Options settings"):
        target_dte = st.slider("Target days to expiry", 7, 180, 45)
    st.markdown("<div class='qd-note'>Data: Yahoo Finance (free, ~15 min delayed).<br>Education only · not financial advice.</div>",
                unsafe_allow_html=True)

SC = st.session_state.scen[active]
RF = SC["rf"]
tick_req, BENCH, PERIOD = st.session_state.run_args

# ===================================================================== header
st.markdown(f"""<div class='qd-head'><div><span class='qd-title'>QUANT DESK<span class='qd-cursor'></span></span><br>
<span class='qd-sub'>multi-factor stock signals · options greeks · market-maker hedging lab</span></div>
<div class='qd-sub' style='text-align:right'>scenario: <span style='color:{AMBER}'>{active}</span><br>{datetime.now():%Y-%m-%d %H:%M}</div></div>""",
            unsafe_allow_html=True)

# ===================================================================== load & compute
with st.spinner("Downloading prices…"):
    prices, missing = load_prices(tick_req, BENCH, PERIOD)
if prices.empty or BENCH not in prices.columns:
    st.error(f"Could not download prices for the benchmark {BENCH}. Check your internet connection or the ticker, then press RUN.")
    st.stop()
if missing:
    st.warning(f"No price data for: {', '.join(missing)} (check spelling). They were left out.")
TICKERS = [t for t in tick_req if t in prices.columns and t != BENCH]
if not TICKERS:
    st.error("None of the tickers returned data.")
    st.stop()

tech = metrics.technicals(prices, BENCH)
TICKERS = [t for t in TICKERS if t in tech.index]
FUND, NEWS, SENT, EARN, SNAP = {}, {}, {}, {}, {}
bar = st.progress(0.0, text="Loading fundamentals, news and option chains…")
for i, t in enumerate(TICKERS):
    FUND[t] = load_fund(t)
    SENT[t], NEWS[t] = load_news(t)
    EARN[t] = load_earnings(t)
    exps = load_expiries(t)
    spot, hv = float(tech.loc[t, "Price"]), float(tech.loc[t, "HV 20d"])
    exp = data.pick_expiry(exps, target_dte) if exps else (pd.Timestamp.today() + pd.Timedelta(days=target_dte)).strftime("%Y-%m-%d")
    calls, puts, T, src = load_chain(t, exp, spot, DEFAULT_SCEN["Baseline"]["rf"], hv)
    iv = opt.atm_iv(calls, puts, spot)
    e = EARN[t]
    SNAP[t] = {"Expiry": exp, "Days": round(T * 365), "ATM IV": iv, "HV 20d": hv, "IV / HV": iv / hv if hv else np.nan,
               "Exp. move $": opt.expected_move(spot, iv, T), "Exp. move %": iv * np.sqrt(T), "Chain": src,
               "Earnings before expiry": bool(e is not None and pd.Timestamp.today() <= e <= pd.Timestamp(exp))}
    bar.progress((i + 1) / len(TICKERS), text=f"Loaded {t}")
bar.empty()
SNAP_DF = pd.DataFrame(SNAP).T


def board_for(sc: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    risk = metrics.risk_table(prices, BENCH, sc["rf"], sc["haircut"], sc["vol"], sc["fee"])
    b = scoring.score_universe(risk, tech, FUND, SENT, weights, buy_th, avoid_th)
    b["Options idea"] = [scoring.options_idea(v, SNAP[t]["IV / HV"], cheap, rich) for t, v in b["View"].items()]
    return b, risk


BOARDS = {name: board_for(s) for name, s in st.session_state.scen.items()}
BOARD, RISK = BOARDS[active]

tabs = st.tabs(["◆ SIGNAL BOARD", "RISK & RETURN", "TECHNICALS", "FUNDAMENTALS & NEWS", "OPTIONS LAB",
                "MARKET-MAKER LAB", "PORTFOLIO", "BACKTEST", "METHOD & CHECKS"])

# ===================================================================== 1. signal board
with tabs[0]:
    counts = BOARD["View"].value_counts()
    b1y = prices[BENCH].iloc[-1] / prices[BENCH].iloc[-253] - 1 if len(prices) > 253 else np.nan
    cards([("Universe", len(TICKERS), f"vs {BENCH}"), ("BUY", counts.get("BUY", 0), f"score ≥ {buy_th}"),
           ("HOLD", counts.get("HOLD", 0), f"{avoid_th} – {buy_th}"), ("AVOID", counts.get("AVOID", 0), f"score < {avoid_th}"),
           ("Avg Sharpe", f"{RISK.loc[TICKERS, 'Sharpe'].mean():.2f}", active),
           (f"{BENCH} 1y", pct(b1y), "benchmark")])

    section("RECOMMENDATIONS", f"Composite of six factor scores (0–100), weighted as set in the sidebar. Scenario: {active}.")
    view = BOARD[["Score", "View", "Options idea"]].join(tech[["Price"]]).join(
        RISK[["Exp. Return", "Volatility", "Sharpe", "Max Drawdown"]]).join(SNAP_DF[["IV / HV", "Expiry"]])
    view["Next earnings"] = [EARN[t].strftime("%Y-%m-%d") if EARN[t] is not None else "–" for t in view.index]
    view["Why"] = BOARD["Why"]
    view = view.sort_values("Score", ascending=False)
    disp = as_pct(view, ["Exp. Return", "Volatility", "Max Drawdown"])
    disp["IV / HV"] = disp["IV / HV"].astype(float)
    st.dataframe(color_view(disp.style), width="stretch", height=min(42 + 35 * len(disp), 740),
                 column_config={"Score": st.column_config.ProgressColumn("Score", min_value=0, max_value=100, format="%.0f"),
                                "Price": st.column_config.NumberColumn(format="$%.2f"),
                                "Sharpe": st.column_config.NumberColumn(format="%.2f"),
                                "IV / HV": st.column_config.NumberColumn(format="%.2f"),
                                "Why": st.column_config.TextColumn(width="medium"),
                                **pct_cfg(["Exp. Return", "Volatility", "Max Drawdown"])})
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

# ===================================================================== 2. risk & return
with tabs[1]:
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
with tabs[2]:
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
with tabs[3]:
    section("VALUATION & QUALITY")
    fdf = pd.DataFrame(FUND).T.loc[TICKERS]
    fdf["Target upside"] = [(f.get("Analyst Target") / tech.loc[t, "Price"] - 1) if f.get("Analyst Target") else np.nan
                            for t, f in FUND.items() if t in TICKERS]
    fdf["News sentiment"] = [SENT[t] for t in TICKERS]
    cols = ["Name", "Sector", "Market Cap", "P/E (ttm)", "P/E (fwd)", "PEG", "P/B", "EV/EBITDA", "FCF Yield",
            "Profit Margin", "ROE", "Revenue Growth", "Debt/Equity", "Analyst Target", "Target upside",
            "Analyst Rating", "# Analysts", "Short % Float", "News sentiment"]
    fdf = fdf[[c for c in cols if c in fdf]]
    for c in fdf.columns:
        if c not in ("Name", "Sector", "Analyst Rating"):
            fdf[c] = pd.to_numeric(fdf[c], errors="coerce")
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
with tabs[4]:
    c0, c00, c000 = st.columns([1, 1, 2])
    t = c0.selectbox("Underlying", TICKERS, key="opt_t")
    spot, hv = float(tech.loc[t, "Price"]), float(tech.loc[t, "HV 20d"])
    exps = load_expiries(t) or [SNAP[t]["Expiry"]]
    exp = c00.selectbox("Expiry", exps, index=exps.index(SNAP[t]["Expiry"]) if SNAP[t]["Expiry"] in exps else 0)
    calls, puts, T, src = load_chain(t, exp, spot, RF, hv)
    iv = opt.atm_iv(calls, puts, spot)
    em = opt.expected_move(spot, iv, T)
    rec = BOARD.loc[t, "Options idea"]
    names = list(opt.STRATEGIES)
    strat = c000.selectbox("Strategy", names, index=names.index(rec) if rec in names else 0,
                           help=f"Signal board suggests: {rec}")
    cards([("Spot", money(spot), t), ("ATM implied vol", pct(iv), f"chain: {src.split(' ')[0]}"), ("Realized vol (20d)", pct(hv), "HV20"),
           ("IV / HV", f"{iv / hv:.2f}" if hv else "–", "rich" if iv / hv > rich else "cheap" if iv / hv < cheap else "fair"),
           ("Expected move", f"±{money(em)}", f"±{pct(iv * np.sqrt(T))} by {exp}"), ("Days to expiry", round(T * 365), "calendar days")])
    if "model" in src:
        st.warning(f"No market option chain for {t}; prices below come from Black-Scholes with IV = HV20.")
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
with tabs[5]:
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
with tabs[6]:
    c = st.columns(4)
    uni = c[0].radio("Universe", ["BUY-rated", "BUY + HOLD", "All tickers"], index=1)
    method = c[1].selectbox("Weighting", ["Maximum Sharpe", "Minimum variance", "Inverse volatility", "Equal weight"])
    max_w = c[2].slider("Max weight per stock", 0.10, 1.0, 0.35, 0.05)
    capital = c[3].number_input("Capital to invest ($)", 1000, 100_000_000, 100_000, 1000)
    pick = {"BUY-rated": ["BUY"], "BUY + HOLD": ["BUY", "HOLD"], "All tickers": ["BUY", "HOLD", "AVOID", "n/a"]}[uni]
    names = [t for t in BOARD.index if BOARD.loc[t, "View"] in pick]
    if len(names) < 2:
        st.info(f"Only {len(names)} name(s) in '{uni}' under {active}; using all tickers instead.")
        names = list(BOARD.index)
    if len(names) < 2:
        st.info("Portfolio construction needs at least 2 tickers. Add more in the sidebar.")
    else:
        mu, cov = portfolio.inputs(prices, names, SC["haircut"], SC["vol"], SC["fee"])
        w = portfolio.weights(method, mu, cov, RF, max_w)
        ps = portfolio.stats(w, mu, cov, RF)
        port_r = (prices[names].pct_change(fill_method=None).dropna() @ w)
        var95 = -np.percentile(port_r, 5) * SC["vol"]
        cards([("Holdings", len(names), uni), ("Exp. return", pct(ps["Exp. Return"]), active), ("Volatility", pct(ps["Volatility"]), "annual"),
               ("Sharpe", f"{ps['Sharpe']:.2f}", f"rf {pct(RF)}"), ("Max drawdown", pct(metrics.max_drawdown(port_r)), "historical"),
               ("1-day VaR 95%", money(var95 * capital, 0), f"on {money(capital, 0)}")])
        c1, c2 = st.columns([1.3, 1])
        with c1:
            rp = portfolio.random_portfolios(mu, cov, RF)
            fr = portfolio.frontier(mu, cov, max_w)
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
            fig.add_scatter(x=[ps["Volatility"] * 100], y=[ps["Exp. Return"] * 100], mode="markers", name=f"chosen: {method}",
                            marker=dict(symbol="star", size=20, color=GREEN, line=dict(color="white", width=1)))
            fig.update_xaxes(title="volatility %")
            fig.update_yaxes(title="expected return %")
            show(styled(fig, 460, "EFFICIENT FRONTIER"))
        with c2:
            alloc = pd.DataFrame({"Weight": w, "Risk contribution": portfolio.risk_contribution(w, cov.values)}, index=names)
            alloc["$ amount"] = alloc["Weight"] * capital
            alloc["Price"] = [tech.loc[t, "Price"] for t in names]
            alloc["Shares"] = np.floor(alloc["$ amount"] / alloc["Price"]).astype(int)
            alloc = alloc.sort_values("Weight", ascending=False)
            fig = go.Figure()
            fig.add_bar(x=alloc.index, y=alloc["Weight"] * 100, name="capital weight", marker_color=AMBER)
            fig.add_bar(x=alloc.index, y=alloc["Risk contribution"] * 100, name="risk contribution", marker_color=PURPLE)
            fig.update_layout(barmode="group")
            fig.update_yaxes(title="%")
            show(styled(fig, 260, "WEIGHTS vs RISK CONTRIBUTION"))
            st.dataframe(as_pct(alloc, ["Weight", "Risk contribution"]), width="stretch",
                         column_config={**pct_cfg(["Weight", "Risk contribution"]),
                                        "$ amount": st.column_config.NumberColumn(format="$%.0f"),
                                        "Price": st.column_config.NumberColumn(format="$%.2f")})
        growth = pd.DataFrame({"Portfolio": (1 + port_r).cumprod(),
                               BENCH: (1 + prices[BENCH].pct_change(fill_method=None).loc[port_r.index]).cumprod()})
        fig = go.Figure()
        fig.add_scatter(x=growth.index, y=growth["Portfolio"], name=f"portfolio ({method})", line=dict(color=AMBER, width=2))
        fig.add_scatter(x=growth.index, y=growth[BENCH], name=BENCH, line=dict(color="white", dash="dot"))
        show(styled(fig, 320, "HISTORICAL GROWTH OF $1 WITH TODAY'S WEIGHTS (in-sample: optimistic by construction)"))

# ===================================================================== 8. backtest
with tabs[7]:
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
with tabs[8]:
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
             "Options Snapshot": SNAP_DF}, prices, hc, float(base_risk.loc[hc, "Sharpe"]), RF, bs_in, bs_py)
    if "xlsx" in st.session_state:
        c2.download_button("⬇ Download QuantDesk_analysis.xlsx", st.session_state.xlsx,
                           file_name=f"QuantDesk_analysis_{datetime.now():%Y-%m-%d}.xlsx",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

    section("METHODOLOGY")
    st.markdown(r"""
| Quantity | Definition |
|---|---|
| Expected return | mean daily return × 252 − scenario return cut − annual fee |
| Volatility | stdev of daily returns × √252 × scenario vol multiplier |
| Sharpe / Sortino | (return − r<sub>f</sub>) / volatility ; Sortino uses downside deviation only |
| Beta / Jensen's alpha | cov(stock, benchmark) / var(benchmark) ; return − [r<sub>f</sub> + β(benchmark − r<sub>f</sub>)] |
| VaR / CVaR 95% | 5th-percentile daily loss / average loss beyond it (historical) |
| Momentum 12-1 | price 1 month ago / price 12 months ago − 1 |
| Black-Scholes | C = S·N(d₁) − K·e<sup>−rT</sup>·N(d₂),  d₁ = [ln(S/K) + (r + σ²/2)T] / σ√T,  d₂ = d₁ − σ√T |
| Greeks | Δ = N(d₁); Γ = φ(d₁)/(Sσ√T); vega = S·φ(d₁)√T; θ per calendar day |
| Implied vol | σ that makes Black-Scholes equal the market mid price (Brent root-finder) |
| Expected move | S × IV × √T (one standard deviation) |
| Prob. of profit | probability the expiry P&L > 0 under a lognormal distribution using the option IV |
| Hedging P&L | dΠ ≈ ½ Γ S² (σ²<sub>impl</sub> − σ²<sub>real</sub>) dt per step, simulated with Monte Carlo |
""", unsafe_allow_html=True)
    st.markdown(f"""
**Factor scores (0–100)** · Risk-adj. return = 50 + 25 × Sharpe · Trend = 50 (price > 200d) + 50 (50d > 200d) ·
Momentum = 50 + 100 × (12-1 return) · Valuation = avg of analyst-target upside (50 + 200 × upside) and PEG (100 − 40 × (PEG − 0.5)) ·
Sentiment = 50 + 50 × headline score · Stability = avg of (100 − 200 × (vol − 15%)) and (100 + 150 × max drawdown).
Composite = weighted average of available factors (missing factors are skipped and weights re-normalized).

**Options structure rule** · direction from the view; structure from IV/HV: cheap (< {cheap}) → buy options, rich (> {rich}) → sell premium,
in between → spreads. Grounded in the hedging formula above: options are worth buying when realized vol is likely to exceed implied.

**Assumptions & limitations**
- Historical returns are a weak predictor of future returns; the scenarios exist to show how sensitive the advice is.
- Sharpe quirk: for a stock with *negative* excess return, higher volatility makes Sharpe *less* negative. The separate Stability factor offsets this.
- Black-Scholes assumes constant volatility, no dividends and European exercise; US single-stock options are American and the smile shows vol is not constant.
- Yahoo data is free, delayed and occasionally missing or stale (especially option quotes after hours); bid/ask may be zero outside market hours.
- News sentiment is a lexicon model on headlines only; it misreads sarcasm, context and already-priced news.
- No taxes, margin requirements or early assignment are modeled. Education only, not financial advice.
""")
st.markdown(f"<hr style='border-color:{GRID}'><div class='qd-note' style='text-align:center'>values from Yahoo Finance · "
            "education only · not financial advice</div>", unsafe_allow_html=True)
