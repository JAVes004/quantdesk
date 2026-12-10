# QUANT DESK ▌

An interactive stock and options analysis dashboard built in Python (Streamlit).
You enter up to 20 tickers. It scores each one on seven factors (including the overall market regime), gives a BUY, HOLD or AVOID view, suggests an
options structure with a full trade ticket, stress-tests the advice under different scenarios, and
includes a market-maker delta-hedging simulator, a portfolio optimizer, a backtest and an Excel export
for checking the math by hand.

*Education only, not financial advice. Data comes from Yahoo Finance (free, delayed).*

---

## Setup on Windows with Anaconda

1. **Unzip** this folder somewhere easy to find, such as `Documents\QuantDesk`.
2. **Double-click `1_Install_QuantDesk.bat`.** It installs the packages listed in `requirements.txt`
   (Streamlit, Plotly and the sentiment model). This takes a few minutes and only has to be done once.
3. **Double-click `2_Start_QuantDesk.bat`.** A black window opens, then your browser opens the app at
   `http://localhost:8501`. Keep the black window open while you use the app (and don't click inside it).
   Close that window to stop the app.

**If the .bat files don't work** (for example, if Anaconda is installed somewhere else), open **Anaconda Prompt** and run:

```
cd %USERPROFILE%\Documents\QuantDesk
pip install -r requirements.txt
streamlit run app.py
```

Then open `http://localhost:8501` in your browser.

The first launch can take a minute while Windows prepares the packages. After that it starts quickly.

---

## How to use it

**Sidebar**
- **Tickers**: type the tickers, then press **RUN ANALYSIS**. Loading 20 tickers takes about a minute
  the first time; after that the data is cached for an hour.
- **Scenario**: switch between *Baseline*, *Less favorable* and *Added question: high fees*. Everything
  updates instantly.
- **Edit scenario assumptions**: set the risk-free rate, return cut, volatility multiplier and annual fee for each scenario.
- **Signal weights & thresholds**: set how much each factor counts, the BUY and AVOID cut-offs, and when
  options count as cheap or rich.

**Tabs**

| Tab | What it shows |
|---|---|
| Signal Board | Market regime strip (VIX, yields, curve, trend); score, view, 12-month model price range, analyst target, options idea and reasons; factor heatmap; scenario stress test |
| Stock Tear Sheet | One page per stock: price chart with 12-month price cone, factor profile, expected-return build-up, valuation vs your universe, options snapshot, headlines, auto-written analyst note |
| Risk & Return | Sharpe, Sortino, beta, alpha, max drawdown, VaR/CVaR; growth, drawdown, correlation and rolling-volatility charts |
| Technicals | 50/200-day averages, RSI, MACD, 12-1 momentum, relative strength, volatility percentile |
| Fundamentals & News | P/E, PEG, EV/EBITDA, FCF yield, margins, analyst targets; headlines scored for sentiment |
| Options Lab | Live chain, implied vs. realized vol, expected move, volatility smile, trade ticket (max profit/loss, breakevens, probability of profit, Greeks), payoff chart, 3-D P&L landscape |
| Market-Maker Lab | Monte Carlo delta-hedging simulation (as in the reference video): dΠ ≈ ½ΓS²(σ²impl − σ²real)dt |
| Portfolio | Your current holdings; target portfolio (max-Sharpe, min-variance, inverse-vol, equal) with optional T-bill buffer from the market regime; side-by-side comparison vs equal weight and the benchmark; rebalancing trades; sector exposure; 1-year Monte Carlo fan chart with loss probabilities; crisis replay (2018, 2020, 2022) |
| Backtest | Walk-forward monthly test of the trend + momentum rule, after costs, against the benchmark |
| Method & Checks | Live calculation checks, an Excel export with a "Hand Check" sheet, formulas, assumptions and limitations |

---

## Live prices

A strip of near-real-time quotes sits above the tabs and refreshes itself every 60 seconds (toggle in the sidebar).
It shows each ticker's latest regular-session price, the change from the previous close, and the after-hours (AH) or
pre-market (PM) price when the market is closed. Quotes come from Yahoo's 1-minute data, which is usually within a minute
or two of live for US stocks (some exchanges are delayed 15 minutes). The analysis tabs use the prices from the last full
run; press **↻ Refresh all prices & analysis** in the sidebar to recompute everything with the newest prices. True
tick-by-tick data needs a paid feed or a broker API.

### How prices are kept current
Yahoo serves long daily histories from a copy that can lag a day behind, so the newest prices are rebuilt from up to
four sources, each filling only what the previous one missed: the long history → a short 5-day daily request → Yahoo's
live chart quote for anything still behind → the 1-minute live quote. After the market closes, the app uses the
**official daily close**; while the market is open it uses the live price. The **Method & Checks → Data freshness**
table shows, for every ticker, the newest close, where it came from, and a tick when it is up to date. If Yahoo has not
published the latest day anywhere yet, a yellow warning says so. The version shown in the sidebar (e.g. "v6") confirms
which build is running.

### When Yahoo refuses (common on Streamlit Cloud)
Yahoo protects its company-details and option-chain endpoints with a login cookie that it often refuses to shared
cloud servers, while price data keeps working. QuantDesk then switches automatically:
- **Option chains → Cboe's free delayed quotes** (cdn.cboe.com, ~15 minutes old, real bids/asks/IV). Only if Cboe also
  fails does the Options Lab fall back to a Black-Scholes *model* chain (IV = recent realized volatility), and it says so.
- **Company data → the SEC's free XBRL data** from each company's latest annual report (data.sec.gov): P/E, PEG, P/B,
  FCF yield, profit margin, ROE, revenue growth. Analyst targets, forward P/E and earnings dates are not in SEC data.
  The SEC asks for a contact in requests; set `SEC_CONTACT` at the top of `engine/data.py` to your name and e-mail.
- The **Data freshness** table (Method & Checks) shows the source used for every ticker's prices, company data and options.

## Asset classes

Besides stocks, you can enter ETFs (`SPY`, `QQQ`, `XLK`), bond ETFs (`TLT`, `AGG`), commodity ETFs (`GLD`, `SLV`, `USO`, `DBC`),
crypto (`BTC-USD`, `ETH-USD`), crypto ETFs (`IBIT`, `ETHA`), futures (`GC=F`, `CL=F`) and indexes (`^GSPC`, `^IXIC`).
Use **Quick add asset groups** in the sidebar to add a whole group at once. The app labels each ticker's asset class, skips
company-valuation scores where they don't apply, keeps indexes out of the portfolio (they can't be bought directly), and
shows a summary by asset class. ETFs give the most complete results (real option chains); crypto and futures have no
Yahoo option chains, so the Options Lab uses a model chain.

## Checking the math

- **In the app:** the *Method & Checks* tab re-runs eleven checks on every load, such as the textbook
  Black-Scholes value, put-call parity, an implied-vol round trip and a hand-computed Sharpe ratio.
- **In Excel:** use *Build Excel file* to download a workbook. Its **Hand Check** sheet recomputes the Sharpe
  ratio and Black-Scholes prices with Excel formulas (`STDEV.S`, `NORM.S.DIST`) next to Python's numbers.
  Each difference should be 0.
- **Automated tests:** in Anaconda Prompt, inside this folder, run `python -m pytest -q`. There are 25 tests,
  covering the textbook prices, Greeks against finite differences, the hedging simulator, portfolio
  constraints and a check that the backtest doesn't use future data.

---

## Folder layout

```
app.py                 the dashboard (layout, charts, inputs)
engine/data.py         every Yahoo Finance call (prices, fundamentals, news, options)
engine/metrics.py      returns, volatility, Sharpe, drawdown, RSI, MACD, momentum
engine/options.py      Black-Scholes, Greeks, implied vol, strategy builder, payoff stats
engine/simulate.py     market-maker delta-hedging Monte Carlo
engine/scoring.py      factor scores -> composite score -> view -> options idea
engine/market.py       market regime (VIX, Treasury yields, yield curve, trend), live T-bill rate
engine/forecast.py     EWMA volatility, blended expected return, price ranges, Monte Carlo, crisis replay
engine/sentiment.py    VADER headline sentiment + finance word list
engine/portfolio.py    optimizer and efficient frontier
engine/backtest.py     walk-forward backtest
engine/export.py       Excel workbook with the Hand Check sheet
tests/test_engine.py   independent math checks
```

## Troubleshooting

| Problem | Fix |
|---|---|
| `database is locked` | Already handled (downloads run one at a time). If it still appears, close every Python and Jupyter window and start again. |
| `YFRateLimitError` / "Too Many Requests" | Yahoo is limiting free requests. Wait a few minutes, or use fewer tickers. |
| The app hangs and the black window's title starts with "Select" | You clicked inside the window. Click it and press **Esc**. |
| "Port 8501 is in use" | The app is already running in another window. Close that window, or use the browser tab that is already open. |
| A ticker shows no options | Some stocks and ETFs have no listed options. The app falls back to a model chain priced with historical volatility and says so. |
