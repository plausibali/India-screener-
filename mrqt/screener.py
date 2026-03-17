from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf


@dataclass(frozen=True)
class ScreenerRow:
    ticker: str
    name: str
    price: float
    chg_pct: float
    mcap: float
    pe: float
    roce: float
    momentum_63d: float
    vol_63d: float
    sharpe_63d: float
    momentum_21d: float


def _to_float(x: Any) -> float:
    try:
        v = float(x)
    except Exception:
        return float("nan")
    return v


@st.cache_data(ttl=300, show_spinner=False)
def fetch_quote_compact(ticker: str) -> dict[str, Any]:
    """
    Best-effort compact quote payload, cached 5 minutes.
    Uses fast_info where possible for speed.
    """
    t = yf.Ticker(ticker)
    out: dict[str, Any] = {"ticker": ticker}
    try:
        fi = getattr(t, "fast_info", None) or {}
        # yfinance keys vary across versions; keep robust access
        out["last_price"] = fi.get("last_price") or fi.get("lastPrice") or fi.get("regular_market_price")
        out["previous_close"] = fi.get("previous_close") or fi.get("previousClose")
        out["market_cap"] = fi.get("market_cap") or fi.get("marketCap")
    except Exception:
        pass

    try:
        info = t.info or {}
        out["shortName"] = info.get("shortName") or info.get("longName")
        out["trailingPE"] = info.get("trailingPE")
        out["currency"] = info.get("currency")
    except Exception:
        pass

    return out


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_fundamentals_compact(ticker: str) -> dict[str, Any]:
    """
    Slower fundamentals payload (P/E, ROCE proxies, etc.). Cached 1 hour.
    Yahoo fields can be missing; treat as best-effort.
    """
    t = yf.Ticker(ticker)
    try:
        info = t.info or {}
    except Exception:
        info = {}

    # ROCE is not consistently available on Yahoo; only accept explicit keys.
    roce = info.get("returnOnCapitalEmployed") or info.get("roce")

    return {
        "shortName": info.get("shortName") or info.get("longName"),
        "trailingPE": info.get("trailingPE"),
        "marketCap": info.get("marketCap"),
        "trailingEps": info.get("trailingEps"),
        "roce": roce,
        "currency": info.get("currency"),
    }


def compute_63d_stats(px: pd.Series) -> tuple[float, float, float]:
    """
    Returns (momentum_63d, vol_63d, sharpe_63d) using daily returns.
    - momentum_63d: last/first - 1 over last ~63 bars
    - vol_63d: annualized volatility over last 63 daily returns
    - sharpe_63d: mean/std * sqrt(252) (rf ignored for short window)
    """
    if px is None:
        return float("nan"), float("nan"), float("nan")
    s = px.dropna()
    if len(s) < 80:
        return float("nan"), float("nan"), float("nan")

    tail = s.iloc[-64:].copy()
    momentum = float(tail.iloc[-1] / tail.iloc[0] - 1.0) if float(tail.iloc[0]) != 0 else float("nan")

    rets = tail.pct_change().dropna()
    if rets.empty:
        return momentum, float("nan"), float("nan")
    vol = float(rets.std()) * np.sqrt(252.0)
    sharpe = float("nan")
    sd = float(rets.std())
    if sd != 0 and np.isfinite(sd):
        sharpe = float(rets.mean() / sd) * np.sqrt(252.0)
    return momentum, vol, sharpe


def compute_momentum(px: pd.Series, window_bars: int) -> float:
    s = px.dropna()
    if len(s) < window_bars + 5:
        return float("nan")
    tail = s.iloc[-(window_bars + 1) :]
    first = float(tail.iloc[0])
    last = float(tail.iloc[-1])
    if first == 0:
        return float("nan")
    return (last / first) - 1.0


def build_screener_frame(
    tickers: list[str],
    *,
    price_history: dict[str, pd.Series] | None = None,
) -> pd.DataFrame:
    """
    Build a screener dataframe for tickers.
    `price_history` can supply Close series to avoid repeated downloads.
    """
    rows = []
    for tk in tickers:
        # For correctness: derive Price/Change from the same price history series used for stats.
        px = price_history.get(tk) if price_history else None
        if px is not None and len(px.dropna()) >= 2:
            s = px.dropna()
            price = float(s.iloc[-1])
            prev = float(s.iloc[-2])
            chg_pct = ((price / prev) - 1.0) * 100.0 if prev != 0 else float("nan")
        else:
            q = fetch_quote_compact(tk)
            price = _to_float(q.get("last_price"))
            prev = _to_float(q.get("previous_close"))
            chg_pct = ((price / prev) - 1.0) * 100.0 if np.isfinite(price) and np.isfinite(prev) and prev != 0 else float("nan")

        f = fetch_fundamentals_compact(tk)
        name = str(f.get("shortName") or tk)
        mcap = _to_float(f.get("marketCap"))
        pe = _to_float(f.get("trailingPE"))
        roce = _to_float(f.get("roce"))

        mom63, vol63, sh63 = compute_63d_stats(px) if px is not None else (float("nan"), float("nan"), float("nan"))
        mom21 = compute_momentum(px, 21) if px is not None else float("nan")

        rows.append(
            {
                "Ticker": tk,
                "Name": name,
                "Price": price,
                "Chg %": chg_pct,
                "Market Cap": mcap,
                "P/E": pe,
                "ROCE": roce,
                "Momentum (21D)": mom21,
                "Momentum (63D)": mom63,
                "Volatility (63D)": vol63,
                "Sharpe (63D)": sh63,
            }
        )

    df = pd.DataFrame(rows)
    return df

