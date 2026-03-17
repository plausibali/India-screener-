from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
import requests
import streamlit as st


BASE = "https://api.mfapi.in"


@dataclass(frozen=True)
class MfMeta:
    fetched_at_utc: str


def _now_utc_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


@st.cache_data(ttl=86400, show_spinner=False)
def fetch_scheme_universe() -> tuple[MfMeta, pd.DataFrame]:
    """
    Returns a dataframe with columns: schemeCode, schemeName.
    This endpoint is large; cache for 24h.
    """
    try:
        r = requests.get(f"{BASE}/mf", timeout=20)
        r.raise_for_status()
        data = r.json()
        df = pd.DataFrame(data)
        if not df.empty:
            df = df.rename(columns={"schemeCode": "scheme_code", "schemeName": "scheme_name"})
            df["scheme_code"] = df["scheme_code"].astype(str)
            df["scheme_name"] = df["scheme_name"].astype(str)
        return MfMeta(_now_utc_iso()), df
    except Exception:
        return MfMeta(_now_utc_iso()), pd.DataFrame(columns=["scheme_code", "scheme_name"])


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_scheme_details(scheme_code: str) -> tuple[MfMeta, dict[str, Any], pd.DataFrame]:
    """
    Returns (meta, details, nav_history_df).
    nav_history_df columns: date, nav (float)
    Cached for 30 mins.
    """
    try:
        r = requests.get(f"{BASE}/mf/{scheme_code}", timeout=20)
        r.raise_for_status()
        payload = r.json()
        details = payload.get("meta", {}) or {}
        nav = payload.get("data", []) or []
        df = pd.DataFrame(nav)
        if not df.empty:
            df = df.rename(columns={"date": "date", "nav": "nav"})
            df["date"] = pd.to_datetime(df["date"], format="%d-%m-%Y", errors="coerce")
            df["nav"] = pd.to_numeric(df["nav"], errors="coerce")
            df.dropna(subset=["date", "nav"], inplace=True)
            df.sort_values("date", inplace=True)
            df.reset_index(drop=True, inplace=True)
        return MfMeta(_now_utc_iso()), details, df
    except Exception:
        return MfMeta(_now_utc_iso()), {}, pd.DataFrame(columns=["date", "nav"])


def nav_metrics(nav_df: pd.DataFrame) -> dict[str, float]:
    """
    Computes return/risk metrics from NAV history.
    """
    if nav_df is None or nav_df.empty or len(nav_df) < 60:
        return {k: float("nan") for k in ["cagr_1y", "cagr_3y", "cagr_5y", "vol_ann", "max_dd_pct", "sharpe", "sortino"]}

    s = nav_df.set_index("date")["nav"].dropna()
    ret = s.pct_change().dropna()
    if ret.empty:
        return {k: float("nan") for k in ["cagr_1y", "cagr_3y", "cagr_5y", "vol_ann", "max_dd_pct", "sharpe", "sortino"]}

    def _cagr(days: int) -> float:
        end = s.iloc[-1]
        start_date = s.index[-1] - pd.Timedelta(days=days)
        sub = s[s.index >= start_date]
        if sub.empty:
            return float("nan")
        start = sub.iloc[0]
        years = (s.index[-1] - sub.index[0]).days / 365.25
        if years <= 0 or start <= 0:
            return float("nan")
        return (float(end) / float(start)) ** (1.0 / years) - 1.0

    cagr_1y = _cagr(365)
    cagr_3y = _cagr(365 * 3)
    cagr_5y = _cagr(365 * 5)

    vol_ann = float(ret.std()) * np.sqrt(252.0)

    eq = (1.0 + ret).cumprod()
    dd = eq / eq.cummax() - 1.0
    max_dd = float(dd.min()) * 100.0

    rf_daily = 0.065 / 252.0
    sharpe = float("nan")
    if float(ret.std()) != 0:
        sharpe = ((float(ret.mean()) - rf_daily) / float(ret.std())) * np.sqrt(252.0)
    downside = ret[ret < 0]
    sortino = float("nan")
    if not downside.empty and float(downside.std()) != 0:
        sortino = (float(ret.mean()) / float(downside.std())) * np.sqrt(252.0)

    return {
        "cagr_1y": cagr_1y,
        "cagr_3y": cagr_3y,
        "cagr_5y": cagr_5y,
        "vol_ann": vol_ann,
        "max_dd_pct": max_dd,
        "sharpe": sharpe,
        "sortino": sortino,
    }


def rolling_cagr(nav_df: pd.DataFrame, *, years: int = 3) -> pd.DataFrame:
    """
    Rolling CAGR over `years` (calendar years approximation).
    Returns df with columns: date, rolling_cagr
    """
    if nav_df is None or nav_df.empty:
        return pd.DataFrame(columns=["date", "rolling_cagr"])

    s = nav_df.set_index("date")["nav"].dropna().sort_index()
    if s.empty:
        return pd.DataFrame(columns=["date", "rolling_cagr"])

    window_days = int(round(365.25 * years))
    dates = s.index
    values = s.values

    out_dates = []
    out_vals = []
    # Two-pointer approach for nearest start >= date-window
    j = 0
    for i in range(len(dates)):
        end_date = dates[i]
        start_target = end_date - pd.Timedelta(days=window_days)
        # advance j to first date >= start_target
        while j < i and dates[j] < start_target:
            j += 1
        if j >= i:
            continue

        start_date = dates[j]
        start = float(values[j])
        end = float(values[i])
        if start <= 0 or end <= 0:
            continue

        yrs = (end_date - start_date).days / 365.25
        if yrs <= 0.5:  # avoid noisy tiny windows
            continue

        cagr = (end / start) ** (1.0 / yrs) - 1.0
        out_dates.append(end_date)
        out_vals.append(cagr)

    return pd.DataFrame({"date": out_dates, "rolling_cagr": out_vals})

