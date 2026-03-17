from __future__ import annotations

import numpy as np
import pandas as pd


def compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)

    avg_gain = gain.rolling(period, min_periods=period).mean()
    avg_loss = loss.rolling(period, min_periods=period).mean()

    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi


def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high = df["High"]
    low = df["Low"]
    close = df["Close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(period, min_periods=period).mean()
    return atr


def ma_slope_pct(ma: pd.Series, lookback: int = 5) -> pd.Series:
    # (MA.diff(5) / MA.shift(5)) * 100
    prev = ma.shift(lookback)
    return (ma.diff(lookback) / prev.replace(0.0, np.nan)) * 100.0


def add_indicators(
    df: pd.DataFrame,
    *,
    window: int = 20,
    entry_z: float = 2.0,
    exit_z: float = 0.5,
    rsi_period: int = 14,
    atr_period: int = 14,
    ma_period: int = 50,
    slope_lookback: int = 5,
) -> pd.DataFrame:
    out = df.copy()
    out["mean"] = out["Close"].rolling(window, min_periods=window).mean()
    out["std"] = out["Close"].rolling(window, min_periods=window).std()
    out["z"] = (out["Close"] - out["mean"]) / out["std"].replace(0.0, np.nan)

    out["bb_up"] = out["mean"] + (entry_z * out["std"])
    out["bb_dn"] = out["mean"] - (entry_z * out["std"])

    out["rsi"] = compute_rsi(out["Close"], period=rsi_period)
    out["atr"] = compute_atr(out, period=atr_period)

    out["ma50"] = out["Close"].rolling(ma_period, min_periods=ma_period).mean()
    out["ma50_slope_pct"] = ma_slope_pct(out["ma50"], lookback=slope_lookback)

    out["entry_z"] = float(entry_z)
    out["exit_z"] = float(exit_z)
    return out


def latest_signal(
    df: pd.DataFrame,
    *,
    entry_z: float,
    exit_z: float,
    trend_thr: float,
    require_rsi_confirm: bool = True,
) -> dict[str, object]:
    """
    Returns a dict describing the latest state.
    """
    if df is None or df.empty:
        return {"state": "NO_DATA"}

    last = df.iloc[-1]
    z = float(last.get("z", np.nan))
    rsi = float(last.get("rsi", np.nan))
    slope = float(last.get("ma50_slope_pct", np.nan))

    trending = bool(np.isfinite(slope) and abs(slope) > trend_thr)
    if trending:
        return {
            "state": "BLOCKED",
            "reason": f"Trend filter: MA50 slope {slope:.2f}% / 5d (thr {trend_thr:.2f}%)",
            "z": z,
            "rsi": rsi,
            "slope": slope,
        }

    buy = np.isfinite(z) and z < -entry_z
    short = np.isfinite(z) and z > entry_z

    if buy and require_rsi_confirm:
        buy = np.isfinite(rsi) and rsi < 40
    if short and require_rsi_confirm:
        short = np.isfinite(rsi) and rsi > 60

    if buy:
        return {"state": "BUY", "z": z, "rsi": rsi, "slope": slope}
    if short:
        return {"state": "SHORT", "z": z, "rsi": rsi, "slope": slope}

    # Exit condition is relevant only if in-position (handled in backtest),
    # but still useful as "mean has been reached".
    if np.isfinite(z) and abs(z) < exit_z:
        return {"state": "MEAN_REVERTED", "z": z, "rsi": rsi, "slope": slope}

    return {"state": "NEUTRAL", "z": z, "rsi": rsi, "slope": slope}

