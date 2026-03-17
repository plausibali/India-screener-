from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import pandas as pd
import streamlit as st
import yfinance as yf


@dataclass(frozen=True)
class SnapshotMeta:
    ticker: str
    fetched_at_utc: str


def _now_utc_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def normalize_india_ticker(raw: str) -> str:
    t = (raw or "").strip().upper()
    if not t:
        return ""
    if t.startswith("^"):
        return t
    # Allow user to type "RELIANCE" and assume NSE by default.
    if "." not in t and t.isalnum():
        return f"{t}.NS"
    return t


@st.cache_data(ttl=300, show_spinner=False)
def fetch_quote_and_profile(ticker: str) -> tuple[SnapshotMeta, dict[str, Any]]:
    """
    Uses yfinance Ticker.info (best-effort; fields may be missing).
    Cached for 5 minutes.
    """
    t = yf.Ticker(ticker)
    info = {}
    try:
        info = t.info or {}
    except Exception:
        info = {}
    return SnapshotMeta(ticker=ticker, fetched_at_utc=_now_utc_iso()), info


@st.cache_data(ttl=300, show_spinner=False)
def fetch_financial_statements(ticker: str) -> dict[str, pd.DataFrame]:
    """
    Returns annual financial statements (best-effort).
    Keys: financials, balance_sheet, cashflow
    """
    t = yf.Ticker(ticker)
    out: dict[str, pd.DataFrame] = {}
    for key, attr in [
        ("financials", "financials"),
        ("balance_sheet", "balance_sheet"),
        ("cashflow", "cashflow"),
    ]:
        try:
            df = getattr(t, attr)
            if df is None:
                df = pd.DataFrame()
            out[key] = df.copy()
        except Exception:
            out[key] = pd.DataFrame()
    return out


@st.cache_data(ttl=300, show_spinner=False)
def fetch_quarterly_statements(ticker: str) -> dict[str, pd.DataFrame]:
    """
    Returns quarterly financial statements (best-effort).
    Keys: financials, balance_sheet, cashflow
    """
    t = yf.Ticker(ticker)
    out: dict[str, pd.DataFrame] = {}
    for key, attr in [
        ("financials", "quarterly_financials"),
        ("balance_sheet", "quarterly_balance_sheet"),
        ("cashflow", "quarterly_cashflow"),
    ]:
        try:
            df = getattr(t, attr)
            if df is None:
                df = pd.DataFrame()
            out[key] = df.copy()
        except Exception:
            out[key] = pd.DataFrame()
    return out


@st.cache_data(ttl=300, show_spinner=False)
def fetch_corporate_events(ticker: str) -> dict[str, Any]:
    """
    Best-effort: dividends/splits and calendar/earnings dates.
    """
    t = yf.Ticker(ticker)
    actions = pd.DataFrame()
    cal = {}
    try:
        actions = t.actions.copy() if t.actions is not None else pd.DataFrame()
    except Exception:
        actions = pd.DataFrame()
    try:
        cal = t.calendar or {}
    except Exception:
        cal = {}
    return {"actions": actions, "calendar": cal}


@st.cache_data(ttl=300, show_spinner=False)
def fetch_news(ticker: str) -> tuple[SnapshotMeta, list[dict[str, Any]]]:
    """
    Returns yfinance news items (best-effort).
    """
    t = yf.Ticker(ticker)
    items: list[dict[str, Any]] = []
    try:
        items = t.news or []
    except Exception:
        items = []
    return SnapshotMeta(ticker=ticker, fetched_at_utc=_now_utc_iso()), items


def to_pretty_df(df: pd.DataFrame) -> pd.DataFrame:
    """
    Make statements easier to read in Streamlit.
    """
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.copy()
    # yfinance statements are often columns=periods (timestamps) and rows=items.
    if isinstance(out.columns, pd.DatetimeIndex):
        out.columns = [c.date().isoformat() for c in out.columns]
    out.index = out.index.astype(str)
    return out

