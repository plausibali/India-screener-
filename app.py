from __future__ import annotations

import time

import numpy as np
import pandas as pd
import streamlit as st

from mrqt import backtest, data, fundamentals, indicators, metrics, ml_models, mutualfunds, plotting, screener, universe, valuation


APP_TITLE = "India Stock Market Dashboard"


def _inject_css() -> None:
    st.markdown(
        """
        <style>
          @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

          :root {
            /* Institutional neutral palette */
            --bg: #FFFFFF;
            --surface: #FFFFFF;
            --surface2: #F7F7F8;
            --text: #0B0F1A;
            --muted: #5B6476;
            --border: rgba(11,15,26,0.10);
            --shadow: 0 1px 2px rgba(11,15,26,0.06);
            --shadow2: 0 8px 22px rgba(11,15,26,0.06);
            --blue: #2563EB;
            --green: #16A34A;
            --red: #DC2626;
          }

          html, body, [class*="css"]  {
            font-family: Inter, ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, Helvetica, Arial, "Apple Color Emoji","Segoe UI Emoji";
            letter-spacing: 0.1px;
            font-feature-settings: "ss01" 1, "cv02" 1;
          }

          /* Remove Streamlit chrome */
          #MainMenu { visibility: hidden; }
          footer { visibility: hidden; }
          header { visibility: hidden; }
          [data-testid="stToolbar"] { visibility: hidden; height: 0px; }

          /* 8px spacing + calm max width */
          .block-container { padding-top: 24px; padding-bottom: 48px; max-width: 1280px; }
          [data-testid="stAppViewContainer"] { background: var(--bg); }
          [data-testid="stSidebar"] { background: var(--surface2); border-right: 1px solid rgba(11,15,26,0.06); }
          .stMarkdown, .stText { line-height: 1.62; color: var(--text); }

          /* Typography hygiene */
          h1, h2, h3 { letter-spacing: -0.02em; }
          code { background: rgba(11,15,26,0.04); border: 1px solid rgba(11,15,26,0.06); padding: 2px 6px; border-radius: 8px; }

          /* Make native widgets feel “carded” */
          div[data-testid="stMetric"] {
            background: var(--surface);
            border: 1px solid rgba(11,15,26,0.08);
            border-radius: 12px;
            padding: 14px 14px;
            box-shadow: var(--shadow);
            min-height: 92px;
          }
          div[data-testid="stMetric"] label {
            color: var(--muted) !important;
            font-weight: 600;
            font-size: 12px;
            line-height: 1.25;
            white-space: normal;
          }
          div[data-testid="stMetric"] [data-testid="stMetricValue"] {
            font-weight: 800;
            font-size: 21px;
            line-height: 1.12;
            font-variant-numeric: tabular-nums;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
          }
          div[data-testid="stMetric"] [data-testid="stMetricDelta"] {
            font-weight: 650;
            font-size: 12px;
            font-variant-numeric: tabular-nums;
          }

          /* Tabs: extremely restrained */
          .stTabs [data-baseweb="tab-list"] { gap: 8px; padding-left: 2px; }
          .stTabs [data-baseweb="tab"] {
            background: transparent;
            border: 1px solid rgba(11,15,26,0.10);
            border-radius: 999px;
            padding: 8px 12px;
            color: var(--muted);
            font-weight: 650;
          }
          .stTabs [aria-selected="true"] {
            background: rgba(37,99,235,0.08);
            border-color: rgba(37,99,235,0.22);
            color: var(--text);
          }

          .mr-card {
            border: 1px solid rgba(11,15,26,0.08);
            background: var(--surface);
            border-radius: 12px;
            padding: 16px 16px;
            box-shadow: var(--shadow);
          }
          .mr-h1 { font-size: 1.35rem; font-weight: 850; letter-spacing: -0.02em; margin: 0 0 6px 0; color: var(--text); }
          .mr-sub { color: var(--muted); margin: 0; line-height: 1.6; }
          .mr-pill {
            display: inline-block;
            padding: 5px 10px;
            border-radius: 999px;
            border: 1px solid rgba(11,15,26,0.10);
            background: rgba(11,15,26,0.03);
            color: var(--text);
            font-size: 12px;
            font-variant-numeric: tabular-nums;
          }
          .mr-muted { color: var(--muted); }

          /* Buttons */
          .stButton>button { border-radius: 10px; border: 1px solid rgba(11,15,26,0.12); box-shadow: var(--shadow); }
          .stButton>button[kind="primary"] { background: var(--blue); border-color: rgba(37,99,235,0.25); }

          /* Dataframes */
          [data-testid="stDataFrame"] { border: 1px solid rgba(11,15,26,0.08); border-radius: 12px; overflow: hidden; box-shadow: var(--shadow); }

          /* Inputs */
          [data-baseweb="input"] input { border-radius: 10px !important; }
          [data-baseweb="select"] > div { border-radius: 10px !important; }

          /* Top navigation bar */
          .mr-topnav {
            position: sticky;
            top: 0;
            z-index: 20;
            background: rgba(255,255,255,0.86);
            backdrop-filter: blur(8px);
            border-bottom: 1px solid rgba(11,15,26,0.06);
            padding: 14px 0;
            margin: -24px 0 24px 0;
          }
          .mr-topnav-inner { max-width: 1280px; margin: 0 auto; padding: 0 16px; }
          .mr-logo { font-weight: 850; letter-spacing: -0.02em; color: var(--text); }
          .mr-navpill { font-size: 13px; font-weight: 700; color: var(--muted); }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _fmt_inr(x: object) -> str:
    try:
        v = float(x)
    except Exception:
        return "—"
    if not np.isfinite(v):
        return "—"
    return f"₹{v:,.0f}"


def _fmt_inr_compact(x: object) -> str:
    """
    Compact INR formatting for large numbers so metric cards don't overflow.
    Keeps correctness; only changes display units.
    """
    try:
        v = float(x)
    except Exception:
        return "—"
    if not np.isfinite(v):
        return "—"

    av = abs(v)
    # Indian units
    crore = 1e7
    lakh_cr = 1e12  # 1 lakh crore
    if av >= lakh_cr:
        return f"₹{v / lakh_cr:,.2f} L Cr"
    if av >= crore:
        return f"₹{v / crore:,.2f} Cr"
    if av >= 1e5:
        return f"₹{v / 1e5:,.2f} L"
    return f"₹{v:,.0f}"

def _fmt_num(x: object, *, digits: int = 2) -> str:
    try:
        v = float(x)
    except Exception:
        return "—"
    if not np.isfinite(v):
        return "—"
    return f"{v:.{digits}f}"


def _fmt_pct(x: object, *, digits: int = 1, signed: bool = False) -> str:
    try:
        v = float(x)
    except Exception:
        return "—"
    if not np.isfinite(v):
        return "—"
    s = f"{v*100:.{digits}f}%"
    if signed and v > 0:
        s = "+" + s
    return s


def _num_df(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.copy()
    for c in out.columns:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    return out


def _scale_statement(df: pd.DataFrame, unit: str) -> tuple[pd.DataFrame, str]:
    """
    unit: 'Raw ₹', '₹ Lakhs', '₹ Crores'
    """
    num = _num_df(df)
    if num.empty:
        return num, ""
    if unit == "₹ Lakhs":
        return num / 1e5, "₹ Lakhs"
    if unit == "₹ Crores":
        return num / 1e7, "₹ Crores"
    return num, "₹"


def _add_ttm_column(annual_like: pd.DataFrame, quarterly_like: pd.DataFrame, *, label: str = "TTM (latest 4Q)") -> pd.DataFrame:
    """
    Adds a derived TTM column (sum of latest 4 quarters) to a statement.
    Works best for Income Statement lines; best-effort for Cashflow.
    """
    if annual_like is None or annual_like.empty or quarterly_like is None or quarterly_like.empty:
        return annual_like

    q = _num_df(quarterly_like)
    if q.empty:
        return annual_like

    # Ensure we have chronological columns; yfinance often uses DatetimeIndex for statements.
    if isinstance(q.columns, pd.DatetimeIndex):
        q = q.reindex(sorted(q.columns), axis=1)

    if q.shape[1] < 4:
        return annual_like

    ttm = q.iloc[:, -4:].sum(axis=1)
    out = _num_df(annual_like).copy()
    out[label] = ttm.reindex(out.index)
    return out

def _pick_latest(df: pd.DataFrame, keys: list[str]) -> float:
    """
    Pick the most recent available value from statement rows.
    """
    if df is None or df.empty:
        return float("nan")
    cols = list(df.columns)
    if not cols:
        return float("nan")
    latest_col = cols[0]
    if isinstance(df.columns, pd.DatetimeIndex):
        latest_col = max(df.columns)
    for k in keys:
        if k in df.index:
            try:
                v = float(pd.to_numeric(df.loc[k, latest_col], errors="coerce"))
                if np.isfinite(v):
                    return v
            except Exception:
                continue
    return float("nan")

def _top_nav(*, active: str, default_search: str) -> tuple[str, str]:
    """
    Returns (active_page, search_value).
    """
    st.markdown(
        """
        <div class="mr-topnav">
          <div class="mr-topnav-inner">
        """,
        unsafe_allow_html=True,
    )

    left, mid, right = st.columns([1.4, 2.0, 2.2], vertical_alignment="center")
    with left:
        st.markdown("<div class='mr-logo'>Akbar’s Institutional Screener</div>", unsafe_allow_html=True)
        st.caption("Stocks • Funds • Quant")
    with right:
        # Streamlit provides a good, minimal segmented control for primary nav.
        page = st.segmented_control(
            "Navigation",
            options=["Screener", "Stock", "Mutual Funds", "Markov Model", "Scanner", "Guide"],
            default=active,
            label_visibility="collapsed",
        )
    # Render search only when needed, based on the *current* page selection.
    with mid:
        show_search = (page or active) == "Stock"
        if show_search:
            search_value = st.text_input(
                "Search (ticker / scheme)",
                value=st.session_state.get("global_search", default_search),
                placeholder="e.g. HDFCBANK.NS, RELIANCE.NS, 500325.BO, or TCS",
                label_visibility="collapsed",
            )
            st.session_state["global_search"] = search_value
        else:
            search_value = ""
            st.markdown("&nbsp;", unsafe_allow_html=True)

    st.markdown("</div></div>", unsafe_allow_html=True)
    return (page or active), (search_value or "")

def _metric_card_row(perf: dict[str, float]) -> None:
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Total Return", f"{perf['total_return_pct']:.1f}%")
    c2.metric("Sharpe", f"{perf['sharpe']:.2f}" if np.isfinite(perf["sharpe"]) else "—")
    c3.metric("Sortino", f"{perf['sortino']:.2f}" if np.isfinite(perf["sortino"]) else "—")
    c4.metric("Max DD", f"{perf['max_drawdown_pct']:.1f}%")
    c5.metric("Win Rate", f"{perf['win_rate_pct']:.1f}%" if np.isfinite(perf["win_rate_pct"]) else "—")
    pf = perf["profit_factor"]
    c6.metric("Profit Factor", f"{pf:.2f}" if np.isfinite(pf) else ("∞" if pf == float("inf") else "—"))


def _kelly_row(trades: pd.DataFrame, capital: float, last_price: float) -> None:
    k = metrics.kelly_fraction_from_trades(trades)
    half = k["half_kelly"]
    half_capped = float(np.clip(half, 0.0, 0.25)) if np.isfinite(half) else float("nan")

    suggested_risk = (half_capped * capital) if np.isfinite(half_capped) else float("nan")
    suggested_shares = int(suggested_risk / last_price) if np.isfinite(suggested_risk) and last_price > 0 else 0

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Kelly %", f"{(k['kelly']*100):.1f}%" if np.isfinite(k["kelly"]) else "—")
    c2.metric("Half-Kelly (cap 25%)", f"{(half_capped*100):.1f}%" if np.isfinite(half_capped) else "—")
    c3.metric("Suggested ₹ / trade", f"₹{suggested_risk:,.0f}" if np.isfinite(suggested_risk) else "—")
    c4.metric("Suggested shares", f"{suggested_shares:,}" if suggested_shares > 0 else "—")


def _signal_box(sig: dict[str, object], *, entry_z: float, exit_z: float, trend_thr: float) -> None:
    state = sig.get("state", "NO_DATA")
    z = sig.get("z", np.nan)
    rsi = sig.get("rsi", np.nan)
    slope = sig.get("slope", np.nan)

    if state == "BUY":
        st.success(f"Recommendation: **BUY**  ·  Z={z:.2f}  ·  RSI={rsi:.1f}")
    elif state == "SHORT":
        st.error(f"Recommendation: **SELL**  ·  Z={z:.2f}  ·  RSI={rsi:.1f}")
    elif state == "BLOCKED":
        st.warning(f"Recommendation: **WAIT**  ·  Signals blocked by trend filter. {sig.get('reason','')}")
    elif state == "MEAN_REVERTED":
        st.info(f"Recommendation: **WAIT**  ·  Price is near the mean (|Z| < {exit_z:.2f}). Z={z:.2f}")
    elif state == "NEUTRAL":
        st.info(f"Recommendation: **WAIT**  ·  Z={z:.2f}  ·  RSI={rsi:.1f}  ·  MA50 slope={slope:.2f}%/5d")
    else:
        st.warning("Recommendation: **WAIT**  ·  No data available for this ticker/period.")

    with st.expander("Signal rules (quick reference)", expanded=False):
        st.markdown(
            f"""
            - **BUY** when \(Z < -{entry_z:.2f}\) and RSI < 40  
            - **SELL** when \(Z > +{entry_z:.2f}\) and RSI > 60  
            - **EXIT** when \(|Z| < {exit_z:.2f}\)  
            - **Trend filter** blocks all signals when \(|MA50 slope| > {trend_thr:.2f}\\% / 5d\)
            """
        )


def _weekly_confirmation_banner(weekly_df: pd.DataFrame, *, window: int, entry_z: float) -> None:
    if weekly_df is None or weekly_df.empty or len(weekly_df) < window + 5:
        st.warning("Weekly confirmation: not enough weekly history.")
        return

    w = indicators.add_indicators(weekly_df, window=window, entry_z=entry_z, exit_z=0.5)
    w_last = w.dropna(subset=["z"]).iloc[-1:] if not w.dropna(subset=["z"]).empty else None
    if w_last is None or w_last.empty:
        st.warning("Weekly confirmation: unavailable.")
        return

    wz = float(w_last["z"].iloc[0])
    if abs(wz) >= 1.0:
        st.success(f"Weekly confirmation: strong regime move (weekly Z={wz:.2f}). Higher conviction.")
    else:
        st.warning(f"Weekly confirmation: weak (weekly Z={wz:.2f}). Treat daily signals cautiously.")


def _overview_header(ticker: str, info: dict, meta: fundamentals.SnapshotMeta) -> None:
    name = info.get("shortName") or info.get("longName") or ticker
    exch = info.get("exchange") or ""
    currency = info.get("currency") or ""
    sector = info.get("sector") or "—"
    industry = info.get("industry") or "—"

    st.markdown(
        f"""
        <div class="mr-card">
          <div class="mr-h1">{name}</div>
          <div class="mr-sub">
            <span class="mr-pill">{ticker}</span>
            <span class="mr-pill">{exch} {currency}</span>
            <span class="mr-pill">{sector} · {industry}</span>
            <span class="mr-pill">Last updated: {meta.fetched_at_utc} UTC</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _key_metrics_row(info: dict, *, close_series: pd.Series | None = None) -> None:
    """
    For correctness, prefer OHLC Close series for price/prev close when available
    (so header metrics match charts).
    """
    price = info.get("currentPrice") or info.get("regularMarketPrice")
    prev = info.get("previousClose")
    if close_series is not None:
        s = close_series.dropna()
        if len(s) >= 2:
            price = float(s.iloc[-1])
            prev = float(s.iloc[-2])
    try:
        chg = float(price) - float(prev) if price is not None and prev is not None else float("nan")
    except Exception:
        chg = float("nan")
    try:
        chg_pct = (chg / float(prev) * 100.0) if prev not in (None, 0) and np.isfinite(chg) else float("nan")
    except Exception:
        chg_pct = float("nan")

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Price", _fmt_inr(price), _fmt_inr(chg) if np.isfinite(chg) else None)
    c2.metric("Day %", f"{chg_pct:+.2f}%" if np.isfinite(chg_pct) else "—")
    c3.metric("Market Cap", _fmt_inr_compact(info.get("marketCap")))
    c4.metric("P/E", _fmt_num(info.get("trailingPE"), digits=2))
    c5.metric("EPS", _fmt_num(info.get("trailingEps"), digits=2))
    dy = info.get("dividendYield")
    c6.metric("Dividend Yield", f"{float(dy)*100:.2f}%" if dy else "—")


def dashboard_page() -> None:
    st.subheader("Market Dashboard")

    with st.sidebar:
        st.markdown("### Search")
        st.caption(
            "Type any Indian stock ticker. Examples: `HDFCBANK.NS`, `RELIANCE.NS`, `500325.BO`, or just `TCS` (defaults to NSE)."
        )
        raw = st.text_input("Ticker", value=st.session_state.get("dash_ticker", "HDFCBANK.NS"))
        ticker = fundamentals.normalize_india_ticker(raw)
        st.session_state["dash_ticker"] = ticker

        st.markdown("### Live data")
        st.caption("Yahoo Finance via `yfinance` (best-effort; some fields may be missing). Cached ~5 minutes.")
        if st.button("Refresh everything now", type="primary", use_container_width=True):
            st.cache_data.clear()
            st.rerun()

        st.markdown("### Price history")
        period = st.selectbox("History", ["1mo", "3mo", "6mo", "1y", "2y", "5y"], index=4)

        st.markdown("### Quant module (Mean Reversion)")
        preset = st.radio("Preset", ["Balanced", "Conservative", "Aggressive"], horizontal=True, index=0)
        if preset == "Conservative":
            window0, entry0, exit0, trend0 = 50, 2.5, 0.5, 1.2
        elif preset == "Aggressive":
            window0, entry0, exit0, trend0 = 14, 1.5, 0.4, 1.8
        else:
            window0, entry0, exit0, trend0 = 20, 2.0, 0.5, 1.5

        window = st.slider("WINDOW", 5, 200, int(window0))
        entry_z = st.slider("ENTRY_Z", 0.5, 3.5, float(entry0), 0.1)
        exit_z = st.slider("EXIT_Z", 0.0, 1.5, float(exit0), 0.1)
        trend_thr = st.slider("TREND_THR (% / 5d)", 0.5, 3.0, float(trend0), 0.1)

        capital = st.number_input("Starting capital (₹)", min_value=10_000, value=1_000_000, step=50_000)
        use_vix = st.toggle("VIX banner", value=True)
        use_mtf = st.toggle("Weekly confirmation", value=True)
        use_walkfwd = st.toggle("Walk-forward (70/30)", value=True)
        use_rsi = st.toggle("RSI confirmation", value=True)
        use_atr_stop = st.toggle("ATR stop", value=True)

    if not ticker:
        st.info("Enter a ticker to begin.")
        return

    meta, info = fundamentals.fetch_quote_and_profile(ticker)
    px_header = data.fetch_ohlcv(ticker, period=period, interval="1d", auto_adjust=True)
    _overview_header(ticker, info, meta)
    _key_metrics_row(info, close_series=(px_header["Close"] if not px_header.empty and "Close" in px_header.columns else None))

    tab_over, tab_fund, tab_stmt, tab_val, tab_news, tab_charts, tab_quant = st.tabs(
        ["Overview", "Fundamentals", "Financial Statements", "Valuation (DCF)", "News & Events", "Charts", "Quant (Mean Reversion)"]
    )

    with tab_over:
        st.markdown("### Company summary")
        summary = info.get("longBusinessSummary") or info.get("description") or ""
        if summary:
            st.write(summary)
        else:
            st.info("Company summary unavailable for this ticker.")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("52W High", _fmt_inr(info.get("fiftyTwoWeekHigh")))
        c2.metric("52W Low", _fmt_inr(info.get("fiftyTwoWeekLow")))
        c3.metric("Beta", _fmt_num(info.get("beta"), digits=2))
        av = info.get("averageVolume")
        c4.metric("Avg Volume", f"{int(av):,}" if av else "—")

        st.markdown("### Quick facts")
        facts = {
            "Website": info.get("website"),
            "Employees": info.get("fullTimeEmployees"),
            "Country": info.get("country"),
            "City": info.get("city"),
            "Phone": info.get("phone"),
        }
        facts = {k: v for k, v in facts.items() if v}
        if not facts:
            st.info("Quick facts unavailable for this ticker.")
        else:
            left, right = st.columns(2)
            items = list(facts.items())
            half = (len(items) + 1) // 2
            for col, chunk in [(left, items[:half]), (right, items[half:])]:
                with col:
                    for k, v in chunk:
                        if k == "Website":
                            st.markdown(f"**{k}**  \n[{v}]({v})")
                        else:
                            st.markdown(f"**{k}**  \n{v}")
                        st.markdown("")

    with tab_fund:
        st.markdown("### Valuation & profitability")
        c1, c2, c3, c4, c5, c6 = st.columns(6)
        c1.metric("Forward P/E", _fmt_num(info.get("forwardPE"), digits=2))
        c2.metric("P/B", _fmt_num(info.get("priceToBook"), digits=2))
        roe = info.get("returnOnEquity")
        roa = info.get("returnOnAssets")
        # If Yahoo doesn't provide ROE/ROCE, compute best-effort from statements.
        stmts_for_ratios = fundamentals.fetch_financial_statements(ticker)
        inc_r = stmts_for_ratios.get("financials") if stmts_for_ratios else pd.DataFrame()
        bs_r = stmts_for_ratios.get("balance_sheet") if stmts_for_ratios else pd.DataFrame()

        net_income = _pick_latest(inc_r, ["Net Income", "Net Income Common Stockholders", "Net Income Applicable To Common Shares"])
        equity = _pick_latest(bs_r, ["Total Stockholder Equity", "Stockholders Equity", "Total Equity Gross Minority Interest"])
        roe_calc = (net_income / equity) if np.isfinite(net_income) and np.isfinite(equity) and equity != 0 else float("nan")

        ebit = _pick_latest(inc_r, ["EBIT", "Ebit", "Operating Income"])
        assets = _pick_latest(bs_r, ["Total Assets"])
        curr_liab = _pick_latest(bs_r, ["Total Current Liabilities", "Current Liabilities"])
        cap_employed = (assets - curr_liab) if np.isfinite(assets) and np.isfinite(curr_liab) else float("nan")
        roce_calc = (ebit / cap_employed) if np.isfinite(ebit) and np.isfinite(cap_employed) and cap_employed != 0 else float("nan")

        roe_show = (float(roe) if roe is not None else float("nan"))
        c3.metric("ROE", _fmt_pct(roe_show if np.isfinite(roe_show) else roe_calc, digits=1))
        c4.metric("ROA", f"{float(roa)*100:.1f}%" if roa else "—")
        om = info.get("operatingMargins")
        pm = info.get("profitMargins")
        c5.metric("Operating Margin", f"{float(om)*100:.1f}%" if om else "—")
        c6.metric("Profit Margin", f"{float(pm)*100:.1f}%" if pm else "—")

        r1, r2, r3 = st.columns(3)
        r1.metric("ROCE", _fmt_pct(roce_calc, digits=1))
        r2.metric("Net Income (latest FY)", _fmt_inr_compact(net_income))
        r3.metric("Equity (latest FY)", _fmt_inr_compact(equity))

        st.markdown("### Enterprise value multiples")
        ev = info.get("enterpriseValue")
        ebitda = info.get("ebitda")
        ev_ebitda = info.get("enterpriseToEbitda")
        ev_rev = info.get("enterpriseToRevenue")
        fcf_yield = info.get("freeCashflow")  # absolute, not yield; keep for display
        d1, d2, d3, d4 = st.columns(4)
        d1.metric("Enterprise Value", _fmt_inr_compact(ev))
        d2.metric("EBITDA", _fmt_inr_compact(ebitda))
        d3.metric("EV/EBITDA", _fmt_num(ev_ebitda, digits=2))
        d4.metric("EV/Revenue", _fmt_num(ev_rev, digits=2))

        st.markdown("### Balance sheet / leverage")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Cash", _fmt_inr(info.get("totalCash")))
        c2.metric("Total Debt", _fmt_inr(info.get("totalDebt")))
        c3.metric("Debt/Equity", _fmt_num(info.get("debtToEquity"), digits=2))
        c4.metric("Current Ratio", _fmt_num(info.get("currentRatio"), digits=2))

    with tab_stmt:
        st.markdown("### Statements (annual, from Yahoo Finance)")
        stmts = fundamentals.fetch_financial_statements(ticker)
        q_stmts = fundamentals.fetch_quarterly_statements(ticker)
        unit = "₹ Crores"
        st.caption("All figures shown in **₹ Crores** (best-effort, from Yahoo Finance).")
        st.markdown("#### Income statement")
        inc_raw = stmts.get("financials")
        q_inc_raw = q_stmts.get("financials")
        inc_raw = _add_ttm_column(inc_raw, q_inc_raw)
        inc = fundamentals.to_pretty_df(inc_raw)
        inc_s, suffix = _scale_statement(inc, unit)
        st.dataframe(
            inc_s.style.format("{:.2f}", na_rep="—"),
            use_container_width=True,
        )
        st.markdown("#### Balance sheet")
        bs = fundamentals.to_pretty_df(stmts.get("balance_sheet"))
        bs_s, _ = _scale_statement(bs, unit)
        st.dataframe(
            bs_s.style.format("{:.2f}", na_rep="—"),
            use_container_width=True,
        )
        st.markdown("#### Cashflow")
        cf_raw = stmts.get("cashflow")
        q_cf_raw = q_stmts.get("cashflow")
        cf_raw = _add_ttm_column(cf_raw, q_cf_raw)
        cf = fundamentals.to_pretty_df(cf_raw)
        cf_s, _ = _scale_statement(cf, unit)
        st.dataframe(
            cf_s.style.format("{:.2f}", na_rep="—"),
            use_container_width=True,
        )

    with tab_val:
        st.markdown("### Intrinsic value (simple DCF)")
        st.caption("This is a model. It is not financial advice. Inputs are adjustable.")

        stmts = fundamentals.fetch_financial_statements(ticker)
        cashflow = stmts.get("cashflow") if stmts else None
        fcf0 = valuation.extract_fcf_from_cashflow(cashflow) if cashflow is not None else float("nan")

        c1, c2, c3, c4 = st.columns(4)
        years = c1.slider("Projection years", 5, 15, 10)
        growth = c2.slider("FCF growth", 0.00, 0.30, 0.10, 0.01)
        discount = c3.slider("Discount rate", 0.06, 0.22, 0.13, 0.01)
        terminal_growth = c4.slider("Terminal growth", 0.00, 0.08, 0.04, 0.005)

        shares = info.get("sharesOutstanding")
        total_cash = info.get("totalCash")
        total_debt = info.get("totalDebt")

        d = valuation.dcf(
            valuation.DcfInputs(fcf0=fcf0, years=years, growth=growth, discount=discount, terminal_growth=terminal_growth),
            total_cash=float(total_cash) if total_cash is not None else None,
            total_debt=float(total_debt) if total_debt is not None else None,
            shares_outstanding=float(shares) if shares is not None else None,
        )

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("FCF (latest FY)", _fmt_inr_compact(fcf0))
        m2.metric("Enterprise value", _fmt_inr_compact(d.enterprise_value))
        m3.metric("Equity value", _fmt_inr_compact(d.equity_value))
        m4.metric("Intrinsic / share", _fmt_inr(d.intrinsic_per_share) if np.isfinite(d.intrinsic_per_share) else "—")

        if not d.fcf_series:
            st.warning("DCF unavailable: could not extract positive Free Cash Flow from the cashflow statement.")
        else:
            df_proj = pd.DataFrame(
                {
                    "Year": list(range(1, years + 1)),
                    "FCF": d.fcf_series,
                    "PV(FCF)": d.pv_fcf_series,
                }
            )
            st.dataframe(
                df_proj.style.format({"FCF": "₹{:,.0f}", "PV(FCF)": "₹{:,.0f}"}),
                use_container_width=True,
                hide_index=True,
            )

    with tab_news:
        st.markdown("### Corporate actions & calendar")
        ev = fundamentals.fetch_corporate_events(ticker)
        actions = ev.get("actions")
        if isinstance(actions, pd.DataFrame) and not actions.empty:
            st.dataframe(actions.tail(30), use_container_width=True)
        else:
            st.info("No corporate actions available.")

        cal = ev.get("calendar") or {}
        if cal:
            st.json(cal, expanded=False)

        st.markdown("### News (best-effort)")
        nmeta, news = fundamentals.fetch_news(ticker)
        st.caption(f"Last updated: {nmeta.fetched_at_utc} UTC")
        if not news:
            st.info("No news items available for this ticker right now.")
        else:
            for item in news[:15]:
                title = item.get("title") or "News item"
                pub = item.get("publisher") or ""
                link = item.get("link") or item.get("url")
                ts = item.get("providerPublishTime")
                when = ""
                try:
                    when = time.strftime("%Y-%m-%d %H:%M", time.gmtime(int(ts))) if ts else ""
                except Exception:
                    when = ""

                if link:
                    st.markdown(f"**[{title}]({link})**")
                else:
                    st.markdown(f"**{title}**")
                st.markdown(f"<span class='mr-muted'>{pub} · {when} UTC</span>", unsafe_allow_html=True)
                st.divider()

    with tab_charts:
        st.markdown("### Price chart")
        px = data.fetch_ohlcv(ticker, period=period, interval="1d", auto_adjust=True)
        if px.empty:
            st.warning("No price history returned for this ticker/period.")
        else:
            plotting.apply_dark_mpl_theme()
            import matplotlib.pyplot as plt

            fig, ax = plt.subplots(figsize=(12, 3.8))
            ax.plot(px.index, px["Close"], color="#E5E7EB", linewidth=1.8)
            ax.fill_between(px.index, px["Close"].values, color="#4CC9F0", alpha=0.08)
            ax.set_title(f"{ticker} — Close (adjusted)")
            st.pyplot(fig, use_container_width=True)

            st.markdown("### Raw data")
            st.dataframe(px.tail(200), use_container_width=True)

    with tab_quant:
        st.markdown("### Mean Reversion module")

        df = data.fetch_ohlcv(ticker, period="2y", interval="1d", auto_adjust=True)
        if df.empty:
            st.error("No data returned. Try a different ticker.")
            return

        if use_vix:
            vix = data.fetch_vix(period="6mo")
            latest_vix = float(vix["Close"].dropna().iloc[-1]) if not vix.empty and not vix["Close"].dropna().empty else None
            msg, level = data.vix_regime(latest_vix)
            {"success": st.success, "warning": st.warning, "error": st.error}[level](msg)

        df_i = indicators.add_indicators(df, window=window, entry_z=entry_z, exit_z=exit_z)
        sig = indicators.latest_signal(
            df_i, entry_z=entry_z, exit_z=exit_z, trend_thr=trend_thr, require_rsi_confirm=use_rsi
        )

        if use_mtf:
            weekly = data.fetch_ohlcv(ticker, period="5y", interval="1wk", auto_adjust=True)
            _weekly_confirmation_banner(weekly, window=window, entry_z=entry_z)

        _signal_box(sig, entry_z=entry_z, exit_z=exit_z, trend_thr=trend_thr)

        p = backtest.BacktestParams(
            entry_z=entry_z,
            exit_z=exit_z,
            trend_thr=trend_thr,
            use_rsi_confirm=use_rsi,
            use_atr_stop=use_atr_stop,
        )
        bt = backtest.run_backtest(df_i, starting_capital=float(capital), params=p)
        eq = bt["equity"]
        trades = bt["trades"]

        perf = metrics.compute_performance(eq, trades, starting_capital=float(capital), rf_annual=p.rf_annual)
        _metric_card_row(perf)
        _kelly_row(trades, float(capital), float(df_i["Close"].dropna().iloc[-1]))

        t1, t2, t3, t4 = st.tabs(["Master Chart", "Equity Curve", "Trades", "Walk-Forward"])
        with t1:
            fig = plotting.plot_master_chart(
                df_i,
                entry_z=entry_z,
                exit_z=exit_z,
                title=f"{ticker} — Mean Reversion Dashboard",
            )
            st.pyplot(fig, use_container_width=True)
        with t2:
            buy_hold = (df["Close"] / float(df["Close"].iloc[0])) * float(capital)
            dd = metrics.drawdown_series(eq)
            rsh = metrics.rolling_sharpe(eq, window=63, rf_annual=p.rf_annual)
            fig2 = plotting.plot_equity_bundle(
                eq,
                buy_hold=buy_hold.reindex(eq.index).ffill(),
                benchmark=None,
                drawdown=dd,
                rolling_sharpe=rsh,
                title=f"{ticker} — Equity + Risk",
            )
            st.pyplot(fig2, use_container_width=True)
        with t3:
            st.dataframe(trades, use_container_width=True, hide_index=True)
        with t4:
            if not use_walkfwd:
                st.info("Enable walk-forward in the sidebar to view.")
            else:
                n = len(df_i)
                if n < 200:
                    st.warning("Not enough history for a meaningful walk-forward split. Try a longer price history.")
                    return
                cut = int(n * 0.7)
                train = df_i.iloc[:cut].copy()
                test = df_i.iloc[cut:].copy()

                bt_tr = backtest.run_backtest(train, starting_capital=float(capital), params=p)
                bt_te = backtest.run_backtest(test, starting_capital=float(capital), params=p)
                perf_tr = metrics.compute_performance(
                    bt_tr["equity"], bt_tr["trades"], starting_capital=float(capital), rf_annual=p.rf_annual
                )
                perf_te = metrics.compute_performance(
                    bt_te["equity"], bt_te["trades"], starting_capital=float(capital), rf_annual=p.rf_annual
                )

                st.markdown("#### Train vs Test summary")
                c1, c2, c3, c4, c5, c6 = st.columns(6)
                c1.metric("Train Sharpe", f"{perf_tr['sharpe']:.2f}" if np.isfinite(perf_tr["sharpe"]) else "—")
                c2.metric("Train Win Rate", f"{perf_tr['win_rate_pct']:.1f}%" if np.isfinite(perf_tr["win_rate_pct"]) else "—")
                c3.metric("Train Max DD", f"{perf_tr['max_drawdown_pct']:.1f}%" if np.isfinite(perf_tr["max_drawdown_pct"]) else "—")
                c4.metric("Test Sharpe", f"{perf_te['sharpe']:.2f}" if np.isfinite(perf_te["sharpe"]) else "—")
                c5.metric("Test Win Rate", f"{perf_te['win_rate_pct']:.1f}%" if np.isfinite(perf_te["win_rate_pct"]) else "—")
                c6.metric("Test Max DD", f"{perf_te['max_drawdown_pct']:.1f}%" if np.isfinite(perf_te["max_drawdown_pct"]) else "—")

                ok = (np.isfinite(perf_te["sharpe"]) and perf_te["sharpe"] > 0.5) and (
                    np.isfinite(perf_te["win_rate_pct"]) and perf_te["win_rate_pct"] > 45
                )
                if ok:
                    st.success("Walk-forward check: PASS (test Sharpe > 0.5 and win rate > 45%).")
                else:
                    st.warning("Walk-forward check: FAIL / inconclusive (edge may be weak or sample too small).")

                st.markdown("#### Equity curve with split")
                import matplotlib.pyplot as plt

                eq_all = eq.dropna()
                split_date = eq_all.index[cut] if cut < len(eq_all) else eq_all.index[-1]
                figw, ax = plt.subplots(figsize=(12, 3.5))
                figw.patch.set_facecolor("white")
                ax.set_facecolor("white")
                ax.plot(eq_all.index, eq_all.values, color="#0B0F1A", linewidth=1.7)
                ax.axvline(split_date, color="#2563EB", linewidth=1.2, alpha=0.9)
                ax.text(split_date, float(eq_all.max()), "  split", color="#2563EB", va="top")
                ax.grid(True, alpha=0.12)
                ax.set_title("Strategy equity (train → test)")
                st.pyplot(figw, use_container_width=True)


def screener_page() -> None:
    st.markdown("### Screener")
    st.caption("Fast, minimal screening with institutional-grade readability. Data is cached ~5 minutes.")

    with st.sidebar:
        st.markdown("### Universe")
        group = st.selectbox("Group", options=list(universe.GROUPS.keys()), index=0)
        period = st.selectbox("History (for momentum/vol)", ["6mo", "1y", "2y"], index=1)

        st.markdown("### Filters")
        with st.expander("Price & Size", expanded=True):
            min_price, max_price = st.slider("Price range (₹)", 0.0, 10000.0, (0.0, 10000.0), step=10.0)
            min_mcap_cr, max_mcap_cr = st.slider("Market cap (₹ Cr)", 0.0, 500000.0, (0.0, 500000.0), step=100.0)
        with st.expander("Valuation", expanded=False):
            pe_max = st.slider("Max P/E", 0.0, 250.0, 80.0, step=1.0)
            pe_allow_na = st.toggle("Allow missing P/E", value=True)
        with st.expander("Risk & Momentum", expanded=True):
            mom_min = st.slider("Min Momentum (63D)", -0.5, 0.5, -0.05, step=0.01)
            vol_max = st.slider("Max Volatility (63D)", 0.0, 1.5, 0.80, step=0.01)
        with st.expander("Advanced", expanded=False):
            name_query = st.text_input("Name contains", value="")

        run = st.button("Update results", type="primary", use_container_width=True)

    tickers = universe.GROUPS.get(group, [])
    if not tickers:
        st.info("Universe is empty.")
        return

    if not run and "screener_df" in st.session_state and st.session_state.get("screener_group") == group:
        df = st.session_state["screener_df"]
        px_map = st.session_state.get("screener_px_map", {})
    else:
        # Fetch close series for stats in one pass (still per-ticker, but cached at the data layer).
        px_map: dict[str, pd.Series] = {}
        prog = st.progress(0.0, text="Building screener…")
        for i, tk in enumerate(tickers, start=1):
            df_px = data.fetch_ohlcv(tk, period=period, interval="1d", auto_adjust=True)
            if not df_px.empty and "Close" in df_px.columns:
                px_map[tk] = df_px["Close"]
            prog.progress(i / len(tickers))
        prog.empty()
        df = screener.build_screener_frame(tickers, price_history=px_map)
        st.session_state["screener_df"] = df
        st.session_state["screener_px_map"] = px_map
        st.session_state["screener_group"] = group

    # Apply filters
    dff = df.copy()
    dff = dff[(dff["Price"].fillna(-1) >= min_price) & (dff["Price"].fillna(1e18) <= max_price)]

    # Market cap in Cr
    dff["Market Cap (Cr)"] = dff["Market Cap"] / 1e7
    dff = dff[(dff["Market Cap (Cr)"].fillna(-1) >= min_mcap_cr) & (dff["Market Cap (Cr)"].fillna(1e18) <= max_mcap_cr)]

    if pe_allow_na:
        dff = dff[(dff["P/E"].isna()) | (dff["P/E"] <= pe_max)]
    else:
        dff = dff[dff["P/E"] <= pe_max]

    dff = dff[(dff["Momentum (63D)"].fillna(-1) >= mom_min)]
    dff = dff[(dff["Volatility (63D)"].fillna(1e18) <= vol_max)]

    if name_query.strip():
        q = name_query.strip().lower()
        dff = dff[dff["Name"].astype(str).str.lower().str.contains(q, na=False)]

    # Key metrics section
    k1, k2, k3, k4 = st.columns([1, 1, 1, 1])
    k1.metric("Universe", f"{len(tickers)}")
    k2.metric("Matches", f"{len(dff)}")
    k3.metric("Median Momentum (63D)", f"{dff['Momentum (63D)'].median()*100:.1f}%" if not dff.empty else "—")
    k4.metric("Median Vol (63D)", f"{dff['Volatility (63D)'].median()*100:.1f}%" if not dff.empty else "—")

    st.markdown("### Results")
    if dff.empty:
        st.info("No matches. Relax filters.")
        return

    # Table formatting (institutional: tabular nums)
    show = dff[
        [
            "Ticker",
            "Name",
            "Price",
            "Chg %",
            "Market Cap (Cr)",
            "P/E",
            "ROCE",
            "Sharpe (63D)",
            "Momentum (21D)",
            "Momentum (63D)",
            "Volatility (63D)",
        ]
    ].copy()
    show.rename(columns={"Market Cap (Cr)": "Mkt Cap (₹ Cr)"}, inplace=True)

    show.sort_values("Sharpe (63D)", ascending=False, inplace=True, na_position="last")
    tick_sel = st.selectbox("Focus ticker", options=show["Ticker"].tolist(), index=0)

    st.dataframe(
        show.style.format(
            {
                "Price": "₹{:.2f}",
                "Chg %": "{:+.2f}%",
                "Mkt Cap (₹ Cr)": "{:,.0f}",
                "P/E": "{:.2f}",
                "ROCE": "{:.1%}",
                "Sharpe (63D)": "{:.2f}",
                "Momentum (21D)": "{:+.2%}",
                "Momentum (63D)": "{:+.2%}",
                "Volatility (63D)": "{:.2%}",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("### Chart")
    px = data.fetch_ohlcv(tick_sel, period=period, interval="1d", auto_adjust=True)
    if px.empty:
        st.info("No price data.")
        return
    # Light analytical chart styling (no decorative theme)
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(12, 3.6))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.plot(px.index, px["Close"], color="#0B0F1A", linewidth=1.8)
    ax.grid(True, alpha=0.15)
    ax.set_title(f"{tick_sel} — Close")
    st.pyplot(fig, use_container_width=True)


def ml_lab_page() -> None:
    st.markdown("### Markov Model")
    st.caption("Regime + tree model research. Best-effort EOD data only. Not financial advice.")

    with st.expander("How to use this page", expanded=True):
        st.markdown(
            """
            - Pick a **Group** and a **History** window (use **5y** for best stability).
            - Click **Run models**.
            - Read the output:
              - **P(up)**: Random Forest probability of next-day up move.
              - **Markov state**: 4-state regime (Up/Down × High/Low vol).
              - **E[next ret]**: Markov expected next-day return for the current regime.
              - **Signal**:
                - **BUY** if \(P(up)\\) exceeds your threshold **and** Markov expectation is positive.
                - Otherwise **WAIT**.

            Notes:
            - This uses **end-of-day** Yahoo data. It is not true real-time.
            - Some tickers may be skipped if data is missing.
            """
        )

    with st.expander("What each column means (layman-friendly)", expanded=False):
        st.markdown(
            """
            - **Price**: latest close price (end-of-day).
            - **P(up)**: Random Forest’s estimate of how likely tomorrow is an up day (0.00–1.00).
            - **Markov state**: today’s “market mood” bucket:
              - `UL` = Up day + Low volatility
              - `UH` = Up day + High volatility
              - `DL` = Down day + Low volatility
              - `DH` = Down day + High volatility
            - **E[next ret]**: Markov model’s expected next-day return for the current mood (example: +0.20%).
            - **CV acc**: walk-forward accuracy estimate (rough sanity check; higher is better).
            - **Signal**:
              - **BUY** when `P(up)` is above your threshold **and** `E[next ret]` is positive
              - otherwise **WAIT**
            """
        )

    with st.expander("Macro & micro factors used (this page)", expanded=False):
        st.markdown("### Micro (stock-level, from OHLCV)")
        micro = pd.DataFrame(
            [
                ("ret_1d", "1-day return"),
                ("ret_5d", "5-day return"),
                ("ret_21d", "21-day return (~1 month)"),
                ("vol_21d", "21-day volatility"),
                ("vol_63d", "63-day volatility (~3 months)"),
                ("mom_21d", "21-day momentum"),
                ("mom_63d", "63-day momentum"),
                ("dist_ma20", "distance from 20-day moving average"),
                ("dist_ma50", "distance from 50-day moving average"),
                ("hl_spread", "daily range (High-Low) relative to price"),
                ("vol_chg", "volume change"),
            ],
            columns=["Factor", "Meaning"],
        )
        st.dataframe(micro, use_container_width=True, hide_index=True)

        st.markdown("### Macro (market-level, aligned by date)")
        macro = pd.DataFrame(
            [
                ("nifty_ret_1d", "Nifty 50 1-day return"),
                ("nifty_vol_21d", "Nifty 50 21-day volatility"),
                ("vix_level", "India VIX level"),
                ("vix_chg_5d", "India VIX 5-day change"),
            ],
            columns=["Factor", "Meaning"],
        )
        st.dataframe(macro, use_container_width=True, hide_index=True)
    with st.sidebar:
        st.markdown("### Universe")
        group = st.selectbox("Group", options=list(universe.GROUPS.keys()), index=0, key="ml_group")
        period = st.selectbox("History", ["1y", "2y", "5y"], index=2, key="ml_period")
        st.markdown("### Models")
        st.caption("Markov uses 4 regimes. Random Forest predicts next-day direction.")
        rf_trees = st.slider("Random Forest trees", 50, 500, 200, 50)
        rf_depth = st.slider("Max depth", 2, 12, 6, 1)
        rf_min_leaf = st.slider("Min leaf", 1, 50, 10, 1)
        threshold = st.slider("Buy threshold (P(up))", 0.50, 0.75, 0.58, 0.01)
        run = st.button("Run models", type="primary", use_container_width=True)

    tickers = universe.GROUPS.get(group, [])
    if not tickers:
        st.info("Universe is empty.")
        return

    if not run:
        st.info("Configure in the sidebar and click **Run models**.")
        return

    # Pre-fetch macro series once (faster + consistent across tickers)
    nifty = data.fetch_nifty50(period=period)
    vix = data.fetch_vix(period=period)
    nifty_close = nifty["Close"].copy() if not nifty.empty and "Close" in nifty.columns else pd.Series(dtype=float)
    vix_close = vix["Close"].copy() if not vix.empty and "Close" in vix.columns else pd.Series(dtype=float)

    nifty_ret_1d = nifty_close.pct_change()
    nifty_vol_21d = nifty_ret_1d.rolling(21).std()
    vix_level = vix_close
    vix_chg_5d = vix_close.pct_change(5)

    # Lazy import sklearn (only needed here)
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import TimeSeriesSplit

    results = []
    prog = st.progress(0.0, text="Training models…")
    for i, tk in enumerate(tickers, start=1):
        df = data.fetch_ohlcv(tk, period=period, interval="1d", auto_adjust=True)
        if df.empty or len(df) < 260:
            prog.progress(i / len(tickers))
            continue

        feat = ml_models.build_features(df)
        ds = ml_models.make_supervised_dataset(feat).dropna()
        # Feature columns (no leakage)
        cols = [
            "ret_1d",
            "ret_5d",
            "ret_21d",
            "vol_21d",
            "vol_63d",
            "mom_21d",
            "mom_63d",
            "dist_ma20",
            "dist_ma50",
            "hl_spread",
            "vol_chg",
            "nifty_ret_1d",
            "nifty_vol_21d",
            "vix_level",
            "vix_chg_5d",
        ]
        # Add macro columns aligned to the stock dataset index
        ds["nifty_ret_1d"] = nifty_ret_1d.reindex(ds.index).ffill()
        ds["nifty_vol_21d"] = nifty_vol_21d.reindex(ds.index).ffill()
        ds["vix_level"] = vix_level.reindex(ds.index).ffill()
        ds["vix_chg_5d"] = vix_chg_5d.reindex(ds.index).ffill()
        ds = ds.dropna(subset=cols + ["y"])
        if len(ds) < 260:
            prog.progress(i / len(tickers))
            continue

        X = ds[cols].astype(float)
        y = ds["y"].astype(int)

        # Walk-forward CV for probability calibration sanity
        tscv = TimeSeriesSplit(n_splits=4)
        probs = []
        ys = []
        for tr, te in tscv.split(X):
            clf = RandomForestClassifier(
                n_estimators=int(rf_trees),
                max_depth=int(rf_depth),
                min_samples_leaf=int(rf_min_leaf),
                random_state=7,
                n_jobs=-1,
            )
            clf.fit(X.iloc[tr], y.iloc[tr])
            p_up = clf.predict_proba(X.iloc[te])[:, 1]
            probs.append(p_up)
            ys.append(y.iloc[te].to_numpy())
        p_all = np.concatenate(probs) if probs else np.array([])
        y_all = np.concatenate(ys) if ys else np.array([])
        if len(p_all):
            acc = float(((p_all >= 0.5).astype(int) == y_all).mean())
        else:
            acc = float("nan")

        # Fit on full data and score latest
        clf = RandomForestClassifier(
            n_estimators=int(rf_trees),
            max_depth=int(rf_depth),
            min_samples_leaf=int(rf_min_leaf),
            random_state=7,
            n_jobs=-1,
        )
        clf.fit(X, y)
        p_up_latest = float(clf.predict_proba(X.iloc[[-1]])[:, 1][0])

        # Markov regime model
        mm = ml_models.fit_markov_regime(df["Close"])
        r = df["Close"].pct_change()
        vol = r.rolling(21).std()
        vol_thr = float(vol.quantile(0.60)) if vol.dropna().size else float("nan")
        last_r = float(r.dropna().iloc[-1]) if r.dropna().size else float("nan")
        last_vol = float(vol.dropna().iloc[-1]) if vol.dropna().size else float("nan")
        state = ("U" if np.isfinite(last_r) and last_r >= 0 else "D") + ("H" if np.isfinite(last_vol) and np.isfinite(vol_thr) and last_vol >= vol_thr else "L")
        exp_next = ml_models.expected_next_return_from_markov(mm, state)

        price = float(df["Close"].iloc[-1])
        rec = "BUY" if p_up_latest >= threshold and (np.isfinite(exp_next) and exp_next > 0) else "WAIT"

        results.append(
            {
                "Ticker": tk,
                "Price": price,
                "P(up)": p_up_latest,
                "Markov state": state,
                "E[next ret]": exp_next,
                "CV acc": acc,
                "Signal": rec,
            }
        )
        prog.progress(i / len(tickers))
    prog.empty()

    if not results:
        st.warning("No results (not enough history or downloads failed).")
        return

    out = pd.DataFrame(results)
    out.sort_values(["Signal", "P(up)"], ascending=[True, False], inplace=True)

    k1, k2, k3 = st.columns(3)
    k1.metric("Universe", f"{len(tickers)}")
    k2.metric("Scored", f"{len(out)}")
    k3.metric("BUY candidates", f"{int((out['Signal']=='BUY').sum())}")

    st.markdown("### Candidates")
    st.dataframe(
        out.style.format(
            {
                "Price": "₹{:.2f}",
                "P(up)": "{:.2f}",
                "E[next ret]": "{:+.2%}",
                "CV acc": "{:.2f}",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )


def guide_page() -> None:
    st.markdown("### Guide")
    st.caption("A simple walkthrough so anyone can use the platform confidently.")

    st.markdown("## What this app is")
    st.markdown(
        """
        This is an India-focused research dashboard for **stocks** and **mutual funds**.
        It uses free public data (Yahoo Finance for stocks; MF API for mutual funds).

        **Important**: stock data is typically **end-of-day** (not tick-by-tick live).
        """
    )

    st.markdown("## Navigation (top bar)")
    st.markdown(
        """
        - **Screener**: filter a stock universe and shortlist candidates.
        - **Stock**: deep-dive on one stock (company details, statements, news, DCF, quant).
        - **Mutual Funds**: deep-dive on one fund (NAV, returns, rolling returns).
        - **Markov Model**: experimental models (Markov regimes + Random Forest) to score stocks.
        - **Scanner**: scan groups for mean-reversion signals.
        - **Guide**: this page.
        """
    )

    st.markdown("## Screener (quick start)")
    st.markdown(
        """
        1. Open **Screener**
        2. Choose a **Group**
        3. Adjust **Filters**
        4. Click **Update results**
        5. Pick a **Focus ticker** to view its chart
        """
    )

    st.markdown("## Stock page (what each tab means)")
    st.markdown(
        """
        - **Overview**: business summary + quick facts.
        - **Fundamentals**: valuation ratios, margins, cash/debt.
        - **Financial Statements**: income statement, balance sheet, cashflow (annual).
        - **Valuation (DCF)**: a simple intrinsic value estimate you can tune.
        - **News & Events**: clickable headlines + corporate actions.
        - **Charts**: price chart and raw OHLCV table.
        - **Quant (Mean Reversion)**: signals + backtest + walk-forward validation.
        """
    )

    st.markdown("## Mutual Funds (quick start)")
    st.markdown(
        """
        1. Open **Mutual Funds**
        2. Search a scheme name (example: **Bandhan Small Cap**)
        3. Optionally toggle **Direct** / **Growth**
        4. Pick the scheme (or copy the scheme code from Top matches)
        """
    )

    st.markdown("## Markov Model (quick start)")
    st.markdown(
        """
        1. Open **Markov Model**
        2. Choose **Group** and **History** (use **5y**)
        3. Click **Run models**
        4. Focus on rows with **Signal = BUY**
        """
    )


def mutual_funds_page() -> None:
    st.subheader("Mutual Funds Dashboard (India)")
    st.caption("NAV + scheme metadata + computed performance metrics (from NAV history).")

    with st.sidebar:
        st.markdown("### Mutual fund search")
        st.caption("Search by scheme name (supports all schemes in the MF API list).")

        uni_meta, uni = mutualfunds.fetch_scheme_universe()
        st.caption(f"Scheme universe updated: {uni_meta.fetched_at_utc} UTC")

        query = st.text_input("Search", value=st.session_state.get("mf_query", "Bandhan Small Cap"))
        st.session_state["mf_query"] = query
        limit = st.slider("Results to show", 25, 300, 150, step=25)
        c1, c2 = st.columns(2)
        with c1:
            only_direct = st.toggle("Direct", value=False)
        with c2:
            only_growth = st.toggle("Growth", value=False)

        matches = uni
        if not uni.empty and query:
            q = query.strip().lower()
            # Normalization for common user typos / variants
            q = q.replace("&", " and ")
            q = q.replace("dund", "fund").replace("fnd", "fund").replace("caps", "cap").replace("cap.", "cap")

            # Remove noisy stopwords so searches like "HDFC LARGE CAP FUND" still match
            stop = {"fund", "plan", "option", "regular", "direct", "growth", "idcw", "dividend", "scheme"}
            raw_tokens = [t for t in q.replace("-", " ").replace(",", " ").split() if t]
            # Token-level normalization (avoid corrupting 'icici' -> 'iicici')
            token_map = {"cici": "icici", "icic": "icici"}
            tokens = [token_map.get(t, t) for t in raw_tokens if t not in stop]

            # Token-aware matching: all remaining tokens must be present
            m = uni["scheme_name"].str.lower()
            mask = pd.Series(True, index=uni.index)
            for t in tokens:
                mask &= m.str.contains(t, na=False)
            matches = uni[mask].copy()
        else:
            matches = uni.copy()

        # Fallback fuzzy/relaxed match when strict token match yields nothing.
        # (Keeps it fast by searching within the full list only when needed.)
        if (matches is None or matches.empty) and not uni.empty and query and query.strip():
            q = query.strip().lower()
            q = q.replace("&", " and ").replace("dund", "fund").replace("caps", "cap")
            # for fallback, normalize common whole-word typos by padding
            q = (" " + q + " ").replace(" cici ", " icici ").replace(" icic ", " icici ").strip()
            m = uni["scheme_name"].str.lower()
            matches = uni[m.str.contains(q, na=False)].copy()

        if not matches.empty:
            m = matches["scheme_name"].str.lower()
            if only_direct:
                matches = matches[m.str.contains("direct", na=False)].copy()
            if only_growth:
                matches = matches[m.str.contains("growth", na=False)].copy()

        total_matches = int(len(matches)) if matches is not None else 0
        st.caption(f"Matches: {total_matches:,}")

        # Relevance ranking (so users find the expected scheme quickly)
        if not matches.empty and query.strip():
            q = query.strip().lower()
            m = matches["scheme_name"].str.lower()
            tokens = [t for t in q.split() if t]
            score = pd.Series(0.0, index=matches.index)
            score += m.str.startswith(q).astype(float) * 10.0
            score += m.str.contains(q, na=False).astype(float) * 5.0
            for t in tokens:
                score += m.str.contains(t, na=False).astype(float) * 2.0
            matches = matches.assign(_score=score).sort_values(["_score", "scheme_name"], ascending=[False, True]).drop(
                columns=["_score"]
            )

        matches = matches.head(int(limit)) if not matches.empty else matches

        options = (
            matches[["scheme_code", "scheme_name"]].itertuples(index=False)
            if matches is not None and not matches.empty
            else []
        )

        if matches is not None and not matches.empty:
            with st.expander("Top matches (copy code)", expanded=False):
                st.dataframe(matches[["scheme_code", "scheme_name"]].head(25), use_container_width=True, hide_index=True)

        scheme_code = ""
        if options:
            scheme_code = st.selectbox(
                "Pick scheme",
                options=[o.scheme_code for o in options],
                format_func=lambda sc: f"{matches.loc[matches['scheme_code'] == sc, 'scheme_name'].iloc[0]}  —  {sc}"
                if (matches is not None and not matches.empty and (matches["scheme_code"] == sc).any())
                else str(sc),
            )
        scheme_code = str(scheme_code).strip() if scheme_code else st.text_input("Or enter scheme code", value="").strip()

        if st.button("Refresh MF data now", type="primary", use_container_width=True):
            st.cache_data.clear()
            st.rerun()

    if not scheme_code:
        st.info("Search and pick a scheme to view details.")
        return

    meta, details, nav = mutualfunds.fetch_scheme_details(str(scheme_code).strip())
    name = details.get("scheme_name") or details.get("schemeName") or f"Scheme {scheme_code}"
    fund_house = details.get("fund_house") or details.get("fundHouse") or details.get("fund_house_name") or "—"
    scheme_type = details.get("scheme_type") or details.get("schemeType") or "—"
    scheme_cat = details.get("scheme_category") or details.get("schemeCategory") or "—"

    st.markdown(
        f"""
        <div class="mr-card">
          <div class="mr-h1">{name}</div>
          <div class="mr-sub">
            <span class="mr-pill">Code: {scheme_code}</span>
            <span class="mr-pill">{fund_house}</span>
            <span class="mr-pill">{scheme_type} · {scheme_cat}</span>
            <span class="mr-pill">Last updated: {meta.fetched_at_utc} UTC</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if nav.empty:
        st.warning("NAV history unavailable for this scheme code.")
        return

    st.markdown("### Fund manager & style")
    st.caption("Manager names/styles are not consistently available from free scheme metadata. You can add your own notes here.")

    # Attempt to read manager-like fields if present (best-effort)
    mgr = (
        details.get("fund_manager")
        or details.get("fundManager")
        or details.get("fund_manager_name")
        or details.get("fundmanager")
        or ""
    )

    # Manual note storage in-session (per scheme)
    k_mgr = f"mf_mgr_{scheme_code}"
    k_note = f"mf_mgr_note_{scheme_code}"
    if k_mgr not in st.session_state:
        st.session_state[k_mgr] = str(mgr) if mgr else ""
    if k_note not in st.session_state:
        st.session_state[k_note] = ""

    c1, c2 = st.columns([1, 2])
    with c1:
        st.text_input("Fund manager (optional)", key=k_mgr, placeholder="e.g., <manager name>")
    with c2:
        st.text_area(
            "Manager note (optional)",
            key=k_note,
            placeholder="Example: conservative allocator, prefers quality + valuation discipline, avoids leverage…",
            height=70,
        )

    # Inferred style note (based on category keywords)
    cat_l = str(scheme_cat).lower()
    name_l = str(name).lower()
    style = "General diversified approach."
    if "small cap" in cat_l or "smallcap" in name_l:
        style = "Higher risk / higher volatility. Typically growth-oriented with small-company exposure; can draw down more in bad markets."
    elif "mid cap" in cat_l or "midcap" in name_l:
        style = "Moderate-high risk. Mid-sized companies; can be cyclical with meaningful drawdowns."
    elif "large cap" in cat_l or "largecap" in name_l:
        style = "Lower volatility vs small/mid. Often quality + stability; tends to track broader markets."
    elif "index" in cat_l or "index" in name_l:
        style = "Rules-based, passive exposure. Conviction comes from low cost + tracking quality, not manager skill."
    elif "debt" in cat_l or "bond" in cat_l or "gilt" in cat_l:
        style = "Interest-rate sensitive. Conviction depends on duration risk, credit quality, and the rate cycle."

    st.info(f"**Style note (inferred)**: {style}")

    with st.expander("Conviction checklist (quick)", expanded=False):
        st.markdown(
            """
            - Is the **category risk** appropriate for your time horizon?
            - Do you prefer **Direct** (lower expense) and **Growth** (compounding)?
            - Are recent returns supported by a reasonable **drawdown profile**?
            - Does the fund fit your portfolio role: **core**, **satellite**, or **tactical**?
            """
        )

    latest_nav = float(nav["nav"].iloc[-1])
    latest_date = nav["date"].iloc[-1].date().isoformat()

    m = mutualfunds.nav_metrics(nav)
    r1c1, r1c2, r1c3, r1c4 = st.columns(4)
    r1c1.metric("Latest NAV", f"₹{latest_nav:.4f}")
    r1c2.metric("NAV date", latest_date)
    r1c3.metric("1Y CAGR", _fmt_pct(m["cagr_1y"], digits=1))
    r1c4.metric("3Y CAGR", _fmt_pct(m["cagr_3y"], digits=1))

    r2c1, r2c2, r2c3, r2c4 = st.columns(4)
    r2c1.metric("5Y CAGR", _fmt_pct(m["cagr_5y"], digits=1))
    r2c2.metric("Ann. Vol", _fmt_pct(m["vol_ann"], digits=1))
    r2c3.metric("Max DD", f"{m['max_dd_pct']:.1f}%" if np.isfinite(m["max_dd_pct"]) else "—")
    r2c4.metric(
        "Sharpe / Sortino",
        f"{m['sharpe']:.2f} / {m['sortino']:.2f}" if np.isfinite(m["sharpe"]) and np.isfinite(m["sortino"]) else "—",
    )

    roll3y = mutualfunds.rolling_cagr(nav, years=3)

    tab1, tab2, tab3 = st.tabs(["NAV Chart", "Rolling 3Y returns", "NAV Table"])
    with tab1:
        plotting.apply_dark_mpl_theme()
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(12, 3.8))
        ax.plot(nav["date"], nav["nav"], color="#E5E7EB", linewidth=1.8)
        ax.fill_between(nav["date"], nav["nav"].values, color="#4CC9F0", alpha=0.08)
        ax.set_title("NAV history")
        st.pyplot(fig, use_container_width=True)

    with tab2:
        st.markdown("### Rolling 3-year CAGR (annualized)")
        if roll3y.empty:
            st.info("Not enough history to compute rolling 3-year returns.")
        else:
            latest = float(roll3y["rolling_cagr"].iloc[-1])
            mn = float(roll3y["rolling_cagr"].min())
            md = float(roll3y["rolling_cagr"].median())
            mx = float(roll3y["rolling_cagr"].max())
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Latest rolling 3Y", f"{latest*100:.1f}%")
            c2.metric("Min", f"{mn*100:.1f}%")
            c3.metric("Median", f"{md*100:.1f}%")
            c4.metric("Max", f"{mx*100:.1f}%")

            plotting.apply_dark_mpl_theme()
            import matplotlib.pyplot as plt

            figr, axr = plt.subplots(figsize=(12, 3.5))
            axr.plot(roll3y["date"], roll3y["rolling_cagr"] * 100.0, color="#A78BFA", linewidth=1.6)
            axr.axhline(0, color="#374151", linewidth=1.0, alpha=0.7)
            axr.fill_between(roll3y["date"], (roll3y["rolling_cagr"] * 100.0).values, 0, color="#A78BFA", alpha=0.08)
            axr.set_title("Rolling 3Y CAGR (%)")
            st.pyplot(figr, use_container_width=True)

            with st.expander("Rolling series (table)", expanded=False):
                st.dataframe(roll3y.tail(500), use_container_width=True, hide_index=True)

    with tab3:
        st.dataframe(nav.tail(500), use_container_width=True, hide_index=True)


def single_stock_page() -> None:
    st.subheader("Single Stock Analysis")

    with st.sidebar:
        st.markdown("### Mode")
        st.caption("Deep dive: signal → backtest → charts.")

        group = st.selectbox("Browse universe (optional)", options=["(manual)"] + list(universe.GROUPS.keys()))
        default_ticker = "HDFCBANK.NS"
        if group != "(manual)":
            tick = st.selectbox("Pick ticker", options=universe.GROUPS[group], index=0)
            ticker = st.text_input("Ticker", value=tick)
        else:
            ticker = st.text_input("Ticker", value=default_ticker)

        st.markdown("### Data")
        period = st.selectbox("History", ["6mo", "1y", "2y", "5y"], index=2)
        st.caption("Market data is cached and refreshes every ~5 minutes.")
        force_refresh = st.button("Force refresh now", use_container_width=True)

        st.markdown("### Preset")
        preset = st.radio("Parameters", ["Balanced", "Conservative", "Aggressive"], horizontal=True, index=0)

        if preset == "Conservative":
            window0, entry0, exit0, trend0 = 50, 2.5, 0.5, 1.2
        elif preset == "Aggressive":
            window0, entry0, exit0, trend0 = 14, 1.5, 0.4, 1.8
        else:
            window0, entry0, exit0, trend0 = 20, 2.0, 0.5, 1.5

        window = st.slider("WINDOW (lookback)", 5, 200, int(window0))
        entry_z = st.slider("ENTRY_Z", 0.5, 3.5, float(entry0), 0.1)
        exit_z = st.slider("EXIT_Z", 0.0, 1.5, float(exit0), 0.1)
        trend_thr = st.slider("TREND_THR (% per 5d)", 0.5, 3.0, float(trend0), 0.1)

        st.markdown("### Portfolio")
        capital = st.number_input("Starting capital (₹)", min_value=10_000, value=1_000_000, step=50_000)

        st.markdown("### Filters")
        use_vix = st.toggle("India VIX regime banner", value=True)
        use_mtf = st.toggle("Multi-timeframe weekly confirmation", value=True)
        use_walkfwd = st.toggle("Walk-forward validation (70/30)", value=True)
        use_rsi = st.toggle("RSI confirmation (40/60)", value=True)
        use_atr_stop = st.toggle("ATR stop (1.5× ATR)", value=True)

        run = st.button("RUN", type="primary", use_container_width=True)

    if force_refresh:
        st.cache_data.clear()
        st.rerun()

    if not run:
        st.info("Set your parameters in the sidebar and click **RUN**.")
        return

    ticker = ticker.strip().upper()
    if not ticker:
        st.warning("Enter a ticker (e.g. `HDFCBANK.NS`).")
        return

    # Fetch data
    df = data.fetch_ohlcv(ticker, period=period, interval="1d", auto_adjust=True)
    if df.empty:
        st.error("No data returned. Try a different ticker or shorter period.")
        return

    # VIX banner
    if use_vix:
        vix = data.fetch_vix(period="6mo")
        latest_vix = float(vix["Close"].dropna().iloc[-1]) if not vix.empty and not vix["Close"].dropna().empty else None
        msg, level = data.vix_regime(latest_vix)
        {"success": st.success, "warning": st.warning, "error": st.error}[level](msg)

    # Indicators
    df_i = indicators.add_indicators(df, window=window, entry_z=entry_z, exit_z=exit_z)
    sig = indicators.latest_signal(df_i, entry_z=entry_z, exit_z=exit_z, trend_thr=trend_thr, require_rsi_confirm=use_rsi)

    # Weekly confirmation
    if use_mtf:
        weekly = data.fetch_ohlcv(ticker, period="5y", interval="1wk", auto_adjust=True)
        _weekly_confirmation_banner(weekly, window=window, entry_z=entry_z)

    st.markdown("### Live Signal")
    _signal_box(sig, entry_z=entry_z, exit_z=exit_z, trend_thr=trend_thr)

    # Backtest
    p = backtest.BacktestParams(
        entry_z=entry_z,
        exit_z=exit_z,
        trend_thr=trend_thr,
        use_rsi_confirm=use_rsi,
        use_atr_stop=use_atr_stop,
    )
    bt = backtest.run_backtest(df_i, starting_capital=float(capital), params=p)
    eq = bt["equity"]
    trades = bt["trades"]

    perf = metrics.compute_performance(eq, trades, starting_capital=float(capital), rf_annual=p.rf_annual)

    st.markdown("### Performance Snapshot")
    _metric_card_row(perf)

    st.markdown("### Kelly Position Sizing")
    last_price = float(df_i["Close"].dropna().iloc[-1])
    _kelly_row(trades, float(capital), last_price)

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        ["Master Chart", "Equity Curve", "Trade Analysis", "Trade Log", "Walk-Forward"]
    )

    with tab1:
        fig = plotting.plot_master_chart(
            df_i,
            entry_z=entry_z,
            exit_z=exit_z,
            title=f"{ticker} — Mean Reversion Dashboard",
        )
        st.pyplot(fig, use_container_width=True)

    with tab2:
        # Buy & Hold curve
        buy_hold = (df["Close"] / float(df["Close"].iloc[0])) * float(capital)

        # Benchmark (Nifty 50)
        nifty = data.fetch_nifty50(period=period)
        nifty_curve = None
        if not nifty.empty:
            aligned = nifty["Close"].reindex(eq.index).ffill().dropna()
            if not aligned.empty:
                nifty_curve = (aligned / float(aligned.iloc[0])) * float(capital)

        dd = metrics.drawdown_series(eq)
        rsh = metrics.rolling_sharpe(eq, window=63, rf_annual=p.rf_annual)
        fig2 = plotting.plot_equity_bundle(
            eq,
            buy_hold=buy_hold.reindex(eq.index).ffill(),
            benchmark=nifty_curve,
            drawdown=dd,
            rolling_sharpe=rsh,
            title=f"{ticker} — Strategy vs Benchmarks",
        )
        st.pyplot(fig2, use_container_width=True)

    with tab3:
        if trades.empty:
            st.info("No completed trades in this period.")
        else:
            pnl = trades["pnl"].astype(float)
            st.markdown("#### Trade stats")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Trades", f"{len(trades)}")
            c2.metric("Avg PnL", f"₹{pnl.mean():,.0f}")
            c3.metric("Median PnL", f"₹{pnl.median():,.0f}")
            c4.metric("Best / Worst", f"₹{pnl.max():,.0f} / ₹{pnl.min():,.0f}")

            st.markdown("#### PnL distribution")
            import matplotlib.pyplot as plt

            plotting.apply_dark_mpl_theme()
            fig3, ax = plt.subplots(figsize=(10, 3))
            ax.hist(pnl.values, bins=30, color="#A78BFA", alpha=0.75)
            ax.axvline(0, color="#9CA3AF", linewidth=1.0, alpha=0.7)
            ax.set_xlabel("Trade PnL (₹)")
            st.pyplot(fig3, use_container_width=True)

    with tab4:
        st.dataframe(trades, use_container_width=True, hide_index=True)

    with tab5:
        if not use_walkfwd:
            st.info("Enable walk-forward in the sidebar to view.")
        else:
            # 70/30 split
            n = len(df_i)
            cut = int(n * 0.7)
            train = df_i.iloc[:cut].copy()
            test = df_i.iloc[cut:].copy()

            bt_tr = backtest.run_backtest(train, starting_capital=float(capital), params=p)
            bt_te = backtest.run_backtest(test, starting_capital=float(capital), params=p)
            perf_tr = metrics.compute_performance(bt_tr["equity"], bt_tr["trades"], starting_capital=float(capital), rf_annual=p.rf_annual)
            perf_te = metrics.compute_performance(bt_te["equity"], bt_te["trades"], starting_capital=float(capital), rf_annual=p.rf_annual)

            st.markdown("#### Train vs Test")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Train Sharpe", f"{perf_tr['sharpe']:.2f}" if np.isfinite(perf_tr["sharpe"]) else "—")
            c2.metric("Train Win Rate", f"{perf_tr['win_rate_pct']:.1f}%" if np.isfinite(perf_tr["win_rate_pct"]) else "—")
            c3.metric("Test Sharpe", f"{perf_te['sharpe']:.2f}" if np.isfinite(perf_te["sharpe"]) else "—")
            c4.metric("Test Win Rate", f"{perf_te['win_rate_pct']:.1f}%" if np.isfinite(perf_te["win_rate_pct"]) else "—")

            ok = (np.isfinite(perf_te["sharpe"]) and perf_te["sharpe"] > 0.5) and (
                np.isfinite(perf_te["win_rate_pct"]) and perf_te["win_rate_pct"] > 45
            )
            if ok:
                st.success("Walk-forward check: PASS (test Sharpe > 0.5 and win rate > 45%).")
            else:
                st.warning("Walk-forward check: FAIL / inconclusive (edge may be weak or sample too small).")

            # Plot equity with split marker
            eq_all = eq.copy()
            plotting.apply_dark_mpl_theme()
            import matplotlib.pyplot as plt

            figw, ax = plt.subplots(figsize=(12, 3.5))
            ax.plot(eq_all.index, eq_all.values, color="#4CC9F0", linewidth=1.7)
            if cut < len(eq_all):
                ax.axvline(eq_all.index[cut], color="#F97316", linewidth=1.2, alpha=0.9)
                ax.text(eq_all.index[cut], float(eq_all.max()), "  split", color="#F97316", va="top")
            ax.set_title("Equity curve with train/test split")
            st.pyplot(figw, use_container_width=True)


def scanner_page() -> None:
    st.subheader("Index / Sector Scanner")
    st.caption("Scans a group for Z-score extremes and highlights live BUY/SHORT zones.")

    with st.sidebar:
        st.markdown("### Mode")
        st.caption("Scan 1 group at a time to avoid rate limits.")

        group = st.selectbox("Group", options=list(universe.GROUPS.keys()), index=0)
        period = st.selectbox("History", ["6mo", "1y", "2y"], index=1)

        preset = st.radio("Parameters", ["Balanced", "Conservative", "Aggressive"], horizontal=True, index=0)
        if preset == "Conservative":
            window0, entry0, exit0, trend0 = 50, 2.5, 0.5, 1.2
        elif preset == "Aggressive":
            window0, entry0, exit0, trend0 = 14, 1.5, 0.4, 1.8
        else:
            window0, entry0, exit0, trend0 = 20, 2.0, 0.5, 1.5

        window = st.slider("WINDOW", 5, 200, int(window0))
        entry_z = st.slider("ENTRY_Z", 0.5, 3.5, float(entry0), 0.1)
        exit_z = st.slider("EXIT_Z", 0.0, 1.5, float(exit0), 0.1)
        trend_thr = st.slider("TREND_THR (% per 5d)", 0.5, 3.0, float(trend0), 0.1)

        use_rsi = st.toggle("RSI confirmation (40/60)", value=True)
        run = st.button("SCAN", type="primary", use_container_width=True)

    if not run:
        st.info("Pick a group and click **SCAN**.")
        return

    tickers = universe.GROUPS.get(group, [])
    if not tickers:
        st.warning("This group has no tickers configured.")
        return

    st.markdown("### Scan progress")
    prog = st.progress(0)
    status = st.empty()

    results = []
    for i, t in enumerate(tickers, start=1):
        status.caption(f"Fetching {t} ({i}/{len(tickers)})")
        df = data.fetch_ohlcv(t, period=period, interval="1d", auto_adjust=True)
        if df.empty or len(df) < window + 60:
            prog.progress(i / len(tickers))
            continue

        df_i = indicators.add_indicators(df, window=window, entry_z=entry_z, exit_z=exit_z)
        sig = indicators.latest_signal(df_i, entry_z=entry_z, exit_z=exit_z, trend_thr=trend_thr, require_rsi_confirm=use_rsi)
        state = sig.get("state")
        if state in ("BUY", "SHORT"):
            last = df_i.iloc[-1]
            results.append(
                {
                    "ticker": t,
                    "signal": state,
                    "z": float(last["z"]),
                    "rsi": float(last["rsi"]) if np.isfinite(last.get("rsi", np.nan)) else np.nan,
                    "ma50_slope_pct": float(last.get("ma50_slope_pct", np.nan)),
                    "close": float(last["Close"]),
                }
            )

        prog.progress(i / len(tickers))
        time.sleep(0.15)  # rate-limit friendly

    status.empty()

    st.markdown("### Signals")
    if not results:
        st.info("No live signals found with current thresholds.")
        return

    out = pd.DataFrame(results)
    out["abs_z"] = out["z"].abs()
    out.sort_values(["abs_z", "ticker"], ascending=[False, True], inplace=True)

    c1, c2, c3 = st.columns(3)
    c1.metric("Total signals", f"{len(out)}")
    c2.metric("BUY", f"{int((out['signal']=='BUY').sum())}")
    c3.metric("SHORT", f"{int((out['signal']=='SHORT').sum())}")

    st.dataframe(
        out[["ticker", "signal", "z", "rsi", "ma50_slope_pct", "close"]].reset_index(drop=True),
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("### Correlation filter (signals only)")
    closes = {}
    for t in out["ticker"].tolist():
        df = data.fetch_ohlcv(t, period=period, interval="1d", auto_adjust=True)
        if not df.empty and "Close" in df.columns:
            closes[t] = df["Close"].rename(t)
    if len(closes) >= 2:
        px = pd.concat(closes.values(), axis=1).dropna(how="any")
        corr = px.corr()
        st.dataframe(corr.style.background_gradient(cmap="RdYlGn_r").format("{:.2f}"), use_container_width=True)

        high_pairs = []
        cols = corr.columns.tolist()
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                v = float(corr.iloc[i, j])
                if np.isfinite(v) and v > 0.85:
                    high_pairs.append((cols[i], cols[j], v))
        if high_pairs:
            st.warning("Some signals are highly correlated (> 0.85). Consider taking only the strongest Z from each pair.")
            st.dataframe(pd.DataFrame(high_pairs, columns=["ticker_a", "ticker_b", "corr"]).sort_values("corr", ascending=False))
    else:
        st.info("Not enough simultaneous signals to compute a correlation matrix.")


def main() -> None:
    st.set_page_config(page_title=APP_TITLE, layout="wide")
    _inject_css()

    active = st.session_state.get("active_page", "Screener")
    page, q = _top_nav(active=active, default_search="HDFCBANK.NS")
    st.session_state["active_page"] = page

    # Page routing (sidebar becomes a filter panel per page)
    if page == "Screener":
        screener_page()
    elif page == "Stock":
        # If user typed a ticker in the global search, route it into the stock dashboard.
        if q:
            st.session_state["dash_ticker"] = q.strip()
        dashboard_page()
    elif page == "Mutual Funds":
        mutual_funds_page()
    elif page == "Markov Model":
        ml_lab_page()
    elif page == "Scanner":
        scanner_page()
    elif page == "Guide":
        guide_page()
    else:
        # Screener will be implemented next; for now route to the dashboard for continuity.
        if q:
            st.session_state["dash_ticker"] = q.strip()
        dashboard_page()


if __name__ == "__main__":
    main()

