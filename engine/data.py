"""All market-data access goes through this file (Yahoo Finance via yfinance).

Every function fails soft: if Yahoo returns nothing, you get an empty result, not a crash.
"""
from __future__ import annotations

import re
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import requests
import yfinance as yf

ENGINE_VERSION = "v7"

# The SEC asks automated tools to identify themselves. Put your own name and e-mail here if you like.
SEC_CONTACT = "QuantDesk student project quantdesk.student@gmail.com"


def _closes(raw, syms) -> pd.DataFrame:
    """Pull the 'Close' table out of a yfinance download, with a plain (timezone-free) date index."""
    if raw is None or len(raw) == 0:
        return pd.DataFrame()
    close = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]].rename(columns={"Close": syms[0]})
    if isinstance(close, pd.Series):
        close = close.to_frame(syms[0])
    idx = pd.DatetimeIndex(close.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    close.index = idx.normalize()
    close = close[~close.index.duplicated(keep="last")]
    return close.dropna(how="all")


def expected_session_date(now: pd.Timestamp | None = None) -> pd.Timestamp:
    """The most recent US trading day that should already have a price (ignores holidays)."""
    now = now or pd.Timestamp.now(tz="America/New_York")
    d = now.tz_localize(None).normalize() if now.tz is not None else now.normalize()
    if (now.hour, now.minute) < (9, 30):
        d -= pd.Timedelta(days=1)
    while d.dayofweek >= 5:
        d -= pd.Timedelta(days=1)
    return d


def chart_quote(symbol: str):
    """Yahoo's live quote from the chart endpoint (regularMarketPrice + time). Returns (price, date) or None."""
    try:
        tk = yf.Ticker(symbol)
        h = tk.history(period="5d", interval="1d", auto_adjust=True)
        md = tk.history_metadata or {}
        px, ts = md.get("regularMarketPrice"), md.get("regularMarketTime")
        if px is None or ts is None:
            if h is None or h.empty:
                return None
            last = pd.Timestamp(h.index[-1])
            return float(h["Close"].iloc[-1]), (last.tz_localize(None) if last.tz is not None else last).normalize()
        ts = pd.Timestamp(ts, unit="s", tz="UTC") if isinstance(ts, (int, float, np.integer)) else pd.Timestamp(ts)
        if ts.tz is None:
            ts = ts.tz_localize("UTC")
        return float(px), ts.tz_convert("America/New_York").tz_localize(None).normalize()
    except Exception:
        return None


def get_prices(tickers: list[str], benchmark: str, period: str = "5y"):
    """Adjusted daily closes, kept fresh up to the latest trading day.

    Yahoo serves long daily histories (e.g. 5 years) from a copy that can lag by a day, so the newest
    rows are rebuilt from up to three sources, each only filling what the previous one missed:
        1. the long history (period)            -> the bulk of the data
        2. a short 5-day daily request          -> overwrites / adds the newest days
        3. the chart quote per symbol           -> for symbols still behind the benchmark
    Returns (closes on the benchmark's trading days, missing symbols, latest quote per symbol, status per symbol).
    threads=False avoids yfinance's 'database is locked' error.
    """
    syms = list(dict.fromkeys([t.upper() for t in tickers] + [benchmark.upper()]))
    bench = benchmark.upper()
    try:
        close = _closes(yf.download(syms, period=period, auto_adjust=True, progress=False, threads=False), syms)
    except Exception:
        close = pd.DataFrame()
    if close.empty:
        return pd.DataFrame(), syms, {}, {}
    source = {s: "long history" for s in close.columns}

    # 2) splice in the short, live daily request (recent values win)
    try:
        recent = _closes(yf.download(syms, period="5d", interval="1d", auto_adjust=True, progress=False, threads=False), syms)
    except Exception:
        recent = pd.DataFrame()
    if not recent.empty:
        before = {s: close[s].last_valid_index() if s in close else None for s in recent.columns}
        close = recent.combine_first(close)
        for s in recent.columns:
            after = close[s].last_valid_index()
            if after is not None and (before.get(s) is None or after > before[s]):
                source[s] = "5-day refresh"

    # 3) chart quote for symbols that are still behind (checked against the benchmark first, so a
    #    market holiday doesn't trigger a request for every symbol)
    def _apply_quote(s):
        q = chart_quote(s)
        last = close[s].last_valid_index() if s in close else None
        if q and (q[1].dayofweek < 5 or s.endswith("-USD")) and (last is None or q[1] > last):
            close.loc[q[1], s] = q[0]
            source[s] = "live chart quote"
            return True
        return False

    if bench in close and close[bench].last_valid_index() is not None:
        if close[bench].last_valid_index() < expected_session_date():
            _apply_quote(bench)
            close = close.sort_index()
        ref = close[bench].last_valid_index()
        behind = [s for s in close.columns if s != bench and not s.endswith("-USD")
                  and close[s].last_valid_index() is not None and close[s].last_valid_index() < ref]
        today_et = pd.Timestamp.now(tz="America/New_York").tz_localize(None).normalize()
        behind += [s for s in close.columns if s.endswith("-USD") and close[s].last_valid_index() is not None
                   and close[s].last_valid_index() < today_et]          # crypto trades every day
        for s in behind[:20]:
            _apply_quote(s)
        close = close.sort_index()

    close = close.dropna(how="all")
    # Latest quote for each symbol BEFORE aligning dates (crypto keeps trading after the stock market closes)
    latest = {c: float(close[c].dropna().iloc[-1]) for c in close.columns if close[c].notna().any()}
    status = {c: {"last_date": close[c].last_valid_index(), "source": source.get(c, "long history")}
              for c in close.columns if close[c].notna().any()}
    # Crypto trades 7 days a week; stocks don't. Keep only days the benchmark traded, so weekend
    # rows don't add fake zero-return days to stocks (crypto weekend moves roll into Monday's return).
    if bench in close.columns and close[bench].notna().sum() > 60:
        close = close[close[bench].notna()]
    missing = [s for s in syms if s not in close.columns or close[s].notna().sum() < 60]
    close = close.drop(columns=[m for m in missing if m in close.columns])
    return close.ffill(limit=3), missing, latest, status


INFO_FIELDS = {
    "shortName": "Name", "sector": "Sector", "industry": "Industry", "marketCap": "Market Cap",
    "trailingPE": "P/E (ttm)", "forwardPE": "P/E (fwd)", "trailingPegRatio": "PEG",
    "priceToBook": "P/B", "enterpriseToEbitda": "EV/EBITDA", "freeCashflow": "Free Cash Flow",
    "profitMargins": "Profit Margin", "returnOnEquity": "ROE", "debtToEquity": "Debt/Equity",
    "revenueGrowth": "Revenue Growth", "targetMeanPrice": "Analyst Target",
    "recommendationKey": "Analyst Rating", "numberOfAnalystOpinions": "# Analysts",
    "shortPercentOfFloat": "Short % Float", "currentPrice": "Info Price",
}


# ---------------------------------------------------------------- asset classes
PRESETS = {
    "Major index ETFs": ["SPY", "QQQ", "DIA", "IWM"],
    "Sector ETFs": ["XLK", "XLF", "XLE", "XLV", "XLI", "XLY", "XLP", "XLU"],
    "Bonds": ["TLT", "IEF", "AGG", "HYG"],
    "Commodities": ["GLD", "SLV", "USO", "DBC"],
    "Crypto": ["BTC-USD", "ETH-USD", "SOL-USD"],
    "Crypto ETFs": ["IBIT", "ETHA"],
    "International": ["EFA", "EEM", "VXUS"],
    "Indexes (reference only)": ["^GSPC", "^IXIC", "^DJI", "^RUT"],
}
COMMODITY_ETFS = {"GLD", "IAU", "SLV", "USO", "UNG", "DBC", "PDBC", "GSG", "DBA", "CPER", "PPLT", "GLDM", "SGOL", "BNO"}
CRYPTO_ETFS = {"IBIT", "FBTC", "GBTC", "ARKB", "BITB", "ETHA", "FETH", "ETHE", "BITO"}
BOND_ETFS = {"TLT", "IEF", "SHY", "AGG", "BND", "HYG", "LQD", "TIP", "BIL", "SGOV", "JNK", "MUB", "EMB"}
# Common equity ETFs, so they're recognised even when Yahoo refuses to send company details
EQUITY_ETFS = {"SPY", "VOO", "IVV", "VTI", "QQQ", "QQQM", "DIA", "IWM", "IWF", "IWD", "VUG", "VTV", "SCHD", "VIG",
               "XLK", "XLF", "XLE", "XLV", "XLI", "XLY", "XLP", "XLU", "XLB", "XLRE", "XLC", "SMH", "SOXX", "ARKK",
               "EFA", "EEM", "VXUS", "VEA", "VWO", "IEFA", "IEMG", "ACWI", "RSP", "MDY", "IJH", "IJR", "VNQ", "KRE"}


def classify(ticker: str, info: dict) -> str:
    """Stock, ETF, Bond ETF, Commodity ETF, Crypto ETF, Crypto, Commodity future, Index or Fund."""
    t = ticker.upper()
    qt = (info.get("quoteType") or "").upper()
    cat = (info.get("category") or "").lower()
    if t.startswith("^") or qt == "INDEX":
        return "Index"
    if t.endswith("=F") or qt == "FUTURE":
        return "Commodity future"
    if t.endswith("-USD") or qt == "CRYPTOCURRENCY":
        return "Crypto"
    if qt == "ETF" or t in COMMODITY_ETFS | CRYPTO_ETFS | BOND_ETFS | EQUITY_ETFS:
        if t in CRYPTO_ETFS or "digital" in cat:
            return "Crypto ETF"
        if t in COMMODITY_ETFS or "commodit" in cat or "precious" in cat or "energy limited" in cat:
            return "Commodity ETF"
        if t in BOND_ETFS or "bond" in cat or "treasury" in cat or "government" in cat:
            return "Bond ETF"
        return "ETF"
    if qt == "MUTUALFUND":
        return "Fund"
    return "Stock"


def get_fundamentals(ticker: str) -> dict:
    try:
        info = yf.Ticker(ticker).info or {}
    except Exception:
        info = {}
    out = {label: info.get(key) for key, label in INFO_FIELDS.items()}
    out["Asset Class"] = classify(ticker, info)
    out["Category"] = info.get("category")
    out["Total Assets"] = info.get("totalAssets")
    if out["Asset Class"] != "Stock" and not out.get("Sector"):
        out["Sector"] = out["Category"] or out["Asset Class"]
    if out["Asset Class"] in ("Index", "Crypto", "Commodity future"):
        out["Name"] = out.get("Name") or info.get("longName") or ticker
    if out.get("PEG") is None:
        out["PEG"] = info.get("pegRatio")
    mc, fcf = out.get("Market Cap"), out.get("Free Cash Flow")
    out["FCF Yield"] = fcf / mc if mc and fcf else None
    # Dividend yield as a fraction (Yahoo's own 'dividendYield' field changed units over time,
    # so compute it from the annual dividend and price instead).
    rate, px = info.get("dividendRate"), info.get("currentPrice") or info.get("regularMarketPrice")
    dy = rate / px if rate and px else (info.get("trailingAnnualDividendYield") or info.get("yield"))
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


# ---------------------------------------------------------------- option chains: Yahoo, then Cboe
# Yahoo's option endpoint needs a login cookie that it often refuses to cloud servers (Streamlit Cloud).
# Cboe publishes every listed US option as free, ~15-minute-delayed JSON (no key):
#   https://cdn.cboe.com/api/global/delayed_quotes/options/<SYMBOL>.json
#   -> {"timestamp", "symbol", "data": {"current_price", "options": [{"option": OCC symbol, "bid", "ask",
#      "last_trade_price", "volume", "open_interest", "iv", "delta", "gamma", "theta", "vega"}, ...]}}
_OCC = re.compile(r"^(?P<root>.+?)(?P<date>\d{6})(?P<cp>[CP])(?P<strike>\d{8})$")
CBOE_INDEX = {"^GSPC": "_SPX", "^SPX": "_SPX", "^RUT": "_RUT", "^VIX": "_VIX", "^NDX": "_NDX", "^XSP": "_XSP"}
_CBOE_CACHE: dict = {}


def cboe_symbol(ticker: str):
    t = ticker.upper()
    if t in CBOE_INDEX:
        return CBOE_INDEX[t]
    if t.startswith("^") or t.endswith("-USD") or "=" in t:
        return None                                   # crypto, futures, most indexes: no listed options
    return t.replace("-", "").replace(".", "")


def parse_cboe(payload: dict) -> pd.DataFrame:
    rows = []
    for o in ((payload or {}).get("data") or {}).get("options") or []:
        m = _OCC.match(str(o.get("option", "")).strip())
        if not m:
            continue
        rows.append({"expiry": datetime.strptime(m["date"], "%y%m%d").strftime("%Y-%m-%d"),
                     "kind": "call" if m["cp"] == "C" else "put", "strike": int(m["strike"]) / 1000,
                     "bid": o.get("bid"), "ask": o.get("ask"), "lastPrice": o.get("last_trade_price"),
                     "volume": o.get("volume"), "openInterest": o.get("open_interest"),
                     "impliedVolatility": o.get("iv")})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    for c in ("strike", "bid", "ask", "lastPrice", "volume", "openInterest", "impliedVolatility"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    # index options list monthly and weekly roots separately (e.g. SPX / SPXW): keep the most traded
    df = df.sort_values("openInterest").drop_duplicates(["expiry", "kind", "strike"], keep="last")
    return df.sort_values(["expiry", "kind", "strike"]).reset_index(drop=True)


def get_cboe_chain(ticker: str) -> pd.DataFrame:
    sym = cboe_symbol(ticker)
    if sym is None:
        return pd.DataFrame()
    hit = _CBOE_CACHE.get(sym)
    if hit is not None and time.time() - hit[0] < 900:
        return hit[1]
    try:
        r = requests.get(f"https://cdn.cboe.com/api/global/delayed_quotes/options/{sym}.json",
                         headers={"User-Agent": "Mozilla/5.0 (QuantDesk education app)"}, timeout=20)
        df = parse_cboe(r.json()) if r.status_code == 200 else pd.DataFrame()
    except Exception:
        df = pd.DataFrame()
    if not df.empty:
        _CBOE_CACHE[sym] = (time.time(), df)
    return df


def get_expiries(ticker: str) -> list[str]:
    try:
        exps = list(yf.Ticker(ticker).options or [])
    except Exception:
        exps = []
    if exps:
        return exps
    ch = get_cboe_chain(ticker)
    if ch.empty:
        return []
    today = pd.Timestamp.today().normalize()
    return [e for e in sorted(ch["expiry"].unique()) if pd.Timestamp(e) >= today]


def get_chain(ticker: str, expiry: str):
    """(calls, puts, source). Source is 'Yahoo', 'Cboe (15-min delayed)' or None if neither has it."""
    try:
        ch = yf.Ticker(ticker).option_chain(expiry)
        if ch.calls is not None and len(ch.calls) and ch.puts is not None and len(ch.puts):
            return ch.calls, ch.puts, "Yahoo"
    except Exception:
        pass
    cb = get_cboe_chain(ticker)
    if not cb.empty:
        sel = cb[cb["expiry"] == expiry]
        calls = sel[sel["kind"] == "call"].drop(columns=["expiry", "kind"]).reset_index(drop=True)
        puts = sel[sel["kind"] == "put"].drop(columns=["expiry", "kind"]).reset_index(drop=True)
        if len(calls) and len(puts):
            return calls, puts, "Cboe (15-min delayed)"
    return pd.DataFrame(), pd.DataFrame(), None


# ---------------------------------------------------------------- company data: SEC filings fallback
# When Yahoo refuses company details, use the SEC's free XBRL "company facts" (from 10-K annual reports).
#   https://www.sec.gov/files/company_tickers.json            ticker -> CIK
#   https://data.sec.gov/api/xbrl/companyfacts/CIK##########.json
#   https://data.sec.gov/submissions/CIK##########.json        name, industry (SIC description)
_SEC_HEADERS = {"User-Agent": SEC_CONTACT, "Accept-Encoding": "gzip, deflate"}
_SEC_MAP: dict = {}
REV_TAGS = ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet",
            "RevenueFromContractWithCustomerIncludingAssessedTax", "TotalRevenuesAndOtherIncome"]
NI_TAGS = ["NetIncomeLoss", "ProfitLoss", "NetIncomeLossAvailableToCommonStockholdersBasic"]
EPS_TAGS = ["EarningsPerShareDiluted", "EarningsPerShareBasicAndDiluted", "EarningsPerShareBasic"]
EQ_TAGS = ["StockholdersEquity", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"]
OCF_TAGS = ["NetCashProvidedByUsedInOperatingActivities", "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"]
CAPEX_TAGS = ["PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets"]


def sec_cik(ticker: str):
    if not _SEC_MAP:
        try:
            r = requests.get("https://www.sec.gov/files/company_tickers.json", headers=_SEC_HEADERS, timeout=20)
            for row in (r.json() or {}).values():
                _SEC_MAP[str(row["ticker"]).upper()] = int(row["cik_str"])
        except Exception:
            return None
    t = ticker.upper()
    return _SEC_MAP.get(t) or _SEC_MAP.get(t.replace("-", ".")) or _SEC_MAP.get(t.replace(".", "-"))


def _annual(gaap: dict, tags: list, unit: str = "USD") -> list:
    """[(period_end, value), ...] from 10-K/20-F full-year figures, oldest first."""
    for tag in tags:
        items = ((gaap.get(tag) or {}).get("units") or {}).get(unit) or []
        rows = {}
        for x in items:
            if x.get("fp") != "FY" or not str(x.get("form", "")).startswith(("10-K", "20-F", "40-F")):
                continue
            if not x.get("start") or not x.get("end"):
                continue
            days = (pd.Timestamp(x["end"]) - pd.Timestamp(x["start"])).days
            if 330 <= days <= 380:
                rows[x["end"]] = (x.get("filed", ""), x["val"])          # latest filing wins for each year
        if rows:
            return [(pd.Timestamp(e), v[1]) for e, v in sorted(rows.items())]
    return []


def _instant(src: dict, tags: list, unit: str = "USD"):
    """Most recent balance-sheet (point-in-time) value; share counts for several classes are added up."""
    for tag in tags:
        items = [x for x in ((src.get(tag) or {}).get("units") or {}).get(unit) or [] if x.get("end")]
        if items:
            last_end = max(x["end"] for x in items)
            latest = [x for x in items if x["end"] == last_end]
            accn = max(x.get("accn", "") for x in latest)
            return float(sum(x["val"] for x in latest if x.get("accn", "") == accn))
    return None


def parse_sec(facts: dict, submissions: dict, price: float) -> dict:
    gaap = ((facts or {}).get("facts") or {}).get("us-gaap") or {}
    dei = ((facts or {}).get("facts") or {}).get("dei") or {}
    rev, ni, eps = _annual(gaap, REV_TAGS), _annual(gaap, NI_TAGS), _annual(gaap, EPS_TAGS, "USD/shares")
    ocf, capex = _annual(gaap, OCF_TAGS), _annual(gaap, CAPEX_TAGS)
    equity = _instant(gaap, EQ_TAGS)
    shares = _instant(dei, ["EntityCommonStockSharesOutstanding"], "shares") or _instant(gaap, ["CommonStockSharesOutstanding"], "shares")
    out = {label: None for label in INFO_FIELDS.values()}
    out["Name"] = (submissions or {}).get("name") or (facts or {}).get("entityName")
    out["Sector"] = (submissions or {}).get("sicDescription")
    mc = price * shares if price and shares else None
    out["Market Cap"] = mc
    if eps and eps[-1][1] and eps[-1][1] > 0:
        out["P/E (ttm)"] = price / eps[-1][1]
        if len(eps) > 1 and eps[-2][1] and eps[-2][1] > 0:
            g = eps[-1][1] / eps[-2][1] - 1
            if g > 0:
                out["PEG"] = out["P/E (ttm)"] / (g * 100)
    if len(rev) > 1 and rev[-2][1]:
        out["Revenue Growth"] = rev[-1][1] / rev[-2][1] - 1
    if rev and ni and rev[-1][1]:
        out["Profit Margin"] = ni[-1][1] / rev[-1][1]
    if ni and equity and equity > 0:
        out["ROE"] = ni[-1][1] / equity
    if mc and equity and equity > 0:
        out["P/B"] = mc / equity
    if ocf and mc:
        fcf = ocf[-1][1] - (capex[-1][1] if capex else 0)
        out["Free Cash Flow"] = fcf
        out["FCF Yield"] = fcf / mc
    out["Fiscal year end"] = rev[-1][0].strftime("%Y-%m-%d") if rev else None
    return out


def get_sec_fundamentals(ticker: str, price: float) -> dict:
    cik = sec_cik(ticker)
    if cik is None:
        return {}
    try:
        facts = requests.get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json", headers=_SEC_HEADERS, timeout=30).json()
    except Exception:
        return {}
    try:
        subs = requests.get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json", headers=_SEC_HEADERS, timeout=30).json()
    except Exception:
        subs = {}
    return parse_sec(facts, subs, price)


def pick_expiry(expiries: list[str], target_days: int):
    if not expiries:
        return None
    today = pd.Timestamp.today().normalize()
    valid = [e for e in expiries if (pd.Timestamp(e) - today).days >= 5] or expiries
    return min(valid, key=lambda e: abs((pd.Timestamp(e) - today).days - target_days))


def years_to(expiry: str) -> float:
    days = (pd.Timestamp(expiry) - pd.Timestamp.today().normalize()).days
    return max(days, 1) / 365


# ---------------------------------------------------------------- near-real-time quotes
def get_live_quotes(symbols: list[str]) -> dict:
    """Latest prices from Yahoo's 1-minute bars (one request for all symbols).

    Returns, per symbol: 'regular' (latest regular-session price; for crypto the latest price),
    'last' (latest trade including pre-market/after-hours), 'prev_close', 'session' and timestamps (US Eastern).
    Yahoo's free quotes are near real time for most US stocks (usually within a minute or two).
    """
    from datetime import time as _t
    syms = list(dict.fromkeys(symbols))
    try:
        raw = yf.download(syms, period="2d", interval="1m", prepost=True, auto_adjust=False,
                          progress=False, threads=False)
    except Exception:
        return {}
    if raw is None or len(raw) == 0:
        return {}
    close = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]].rename(columns={"Close": syms[0]})
    idx = close.index
    close.index = idx.tz_convert("America/New_York") if idx.tz is not None else idx.tz_localize("UTC").tz_convert("America/New_York")
    now = pd.Timestamp.now(tz="America/New_York")
    out = {}
    for s in syms:
        if s not in close:
            continue
        x = close[s].dropna()
        if x.empty:
            continue
        last_t, last = x.index[-1], float(x.iloc[-1])
        if s.endswith("-USD"):                       # crypto: 24/7
            day_ago = x[x.index <= last_t - pd.Timedelta(hours=24)]
            out[s] = {"regular": last, "regular_time": last_t, "last": last, "last_time": last_t,
                      "prev_close": float(day_ago.iloc[-1]) if len(day_ago) else np.nan, "session": "24/7"}
            continue
        tm = np.array([ti.time() for ti in x.index])
        reg = x[(tm >= _t(9, 30)) & (tm < _t(16, 0))]
        if reg.empty:
            reg = x
        reg_t, reg_px = reg.index[-1], float(reg.iloc[-1])
        prev_days = reg[reg.index.date < reg_t.date()]
        prev = float(prev_days.iloc[-1]) if len(prev_days) else np.nan
        stale = (now - last_t) > pd.Timedelta(minutes=20)
        lt = last_t.time()
        if stale:
            session = "Closed"
        elif _t(9, 30) <= lt < _t(16, 0):
            session = "Regular"
        else:
            session = "After hours" if lt >= _t(16, 0) else "Pre-market"
        out[s] = {"regular": reg_px, "regular_time": reg_t, "last": last, "last_time": last_t,
                  "prev_close": prev, "session": session}
    return out
