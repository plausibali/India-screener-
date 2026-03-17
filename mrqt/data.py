from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import pandas as pd
import streamlit as st
import yfinance as yf


PriceInterval = Literal["1d", "1wk"]


@dataclass(frozen=True)
class FetchResult:
    ticker: str
    interval: PriceInterval
    df: pd.DataFrame


def _clean_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()

    # yfinance sometimes returns MultiIndex columns
    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = [c[0] for c in df.columns]

    cols = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns]
    df = df[cols].copy()
    df.dropna(inplace=True)
    df.index = pd.to_datetime(df.index)
    return df


@st.cache_data(ttl=300, show_spinner=False)
def fetch_ohlcv(
    ticker: str,
    *,
    period: str = "2y",
    interval: PriceInterval = "1d",
    auto_adjust: bool = True,
) -> pd.DataFrame:
    try:
        df = yf.download(
            ticker,
            period=period,
            interval=interval,
            progress=False,
            auto_adjust=auto_adjust,
            threads=False,
        )
        return _clean_ohlcv(df)
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=300, show_spinner=False)
def fetch_vix(period: str = "6mo") -> pd.DataFrame:
    return fetch_ohlcv("^INDIAVIX", period=period, interval="1d", auto_adjust=False)


@st.cache_data(ttl=300, show_spinner=False)
def fetch_nifty50(period: str = "2y") -> pd.DataFrame:
    return fetch_ohlcv("^NSEI", period=period, interval="1d", auto_adjust=True)


def vix_regime(latest_vix: float | None) -> tuple[str, str]:
    """
    Returns (label, color_name) where color_name is one of: success/warning/error.
    """
    if latest_vix is None or pd.isna(latest_vix):
        return ("India VIX: unavailable", "warning")
    if latest_vix > 20:
        return (f"India VIX is high ({latest_vix:.1f}). Mean reversion can fail in panic regimes.", "error")
    if latest_vix >= 15:
        return (f"India VIX is elevated ({latest_vix:.1f}). Signals are usable but be selective.", "warning")
    return (f"India VIX is calm ({latest_vix:.1f}). Conditions are generally favorable.", "success")

