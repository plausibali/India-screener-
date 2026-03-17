from __future__ import annotations

import numpy as np
import pandas as pd


def _safe_div(a: float, b: float) -> float:
    if b == 0 or not np.isfinite(b):
        return float("nan")
    return a / b


def compute_performance(
    equity: pd.Series,
    trades: pd.DataFrame | None = None,
    *,
    starting_capital: float,
    rf_annual: float = 0.065,
) -> dict[str, float]:
    if equity is None or equity.empty:
        return {k: float("nan") for k in [
            "total_return_pct",
            "ann_return_pct",
            "ann_vol_pct",
            "sharpe",
            "sortino",
            "max_drawdown_pct",
            "calmar",
            "win_rate_pct",
            "profit_factor",
        ]}

    eq = equity.dropna()
    daily_ret = eq.pct_change().dropna()
    if daily_ret.empty:
        daily_ret = pd.Series(dtype=float)

    total_return = (float(eq.iloc[-1]) / float(starting_capital) - 1.0) * 100.0

    ann_return = float(daily_ret.mean()) * 252.0 * 100.0 if not daily_ret.empty else float("nan")
    ann_vol = float(daily_ret.std()) * np.sqrt(252.0) * 100.0 if not daily_ret.empty else float("nan")

    rf_daily = rf_annual / 252.0
    sharpe = float("nan")
    if not daily_ret.empty and float(daily_ret.std()) != 0.0:
        sharpe = ((float(daily_ret.mean()) - rf_daily) / float(daily_ret.std())) * np.sqrt(252.0)

    downside = daily_ret[daily_ret < 0]
    sortino = float("nan")
    if not daily_ret.empty and not downside.empty and float(downside.std()) != 0.0:
        sortino = (float(daily_ret.mean()) / float(downside.std())) * np.sqrt(252.0)

    roll_max = eq.cummax()
    dd = (eq / roll_max) - 1.0
    max_dd = float(dd.min()) * 100.0
    calmar = _safe_div(ann_return, abs(max_dd)) if np.isfinite(ann_return) and np.isfinite(max_dd) else float("nan")

    win_rate = float("nan")
    profit_factor = float("nan")
    if trades is not None and not trades.empty and "pnl" in trades.columns:
        pnl = trades["pnl"].dropna().astype(float)
        if not pnl.empty:
            wins = pnl[pnl > 0]
            losses = pnl[pnl < 0]
            win_rate = (len(wins) / len(pnl)) * 100.0 if len(pnl) else float("nan")
            gp = float(wins.sum()) if not wins.empty else 0.0
            gl = float(losses.sum()) if not losses.empty else 0.0
            profit_factor = _safe_div(gp, abs(gl)) if gl != 0 else float("inf") if gp > 0 else float("nan")

    return {
        "total_return_pct": total_return,
        "ann_return_pct": ann_return,
        "ann_vol_pct": ann_vol,
        "sharpe": sharpe,
        "sortino": sortino,
        "max_drawdown_pct": max_dd,
        "calmar": calmar,
        "win_rate_pct": win_rate,
        "profit_factor": profit_factor,
    }


def rolling_sharpe(equity: pd.Series, window: int = 63, rf_annual: float = 0.065) -> pd.Series:
    eq = equity.dropna()
    ret = eq.pct_change()
    rf_daily = rf_annual / 252.0

    def _sh(x: pd.Series) -> float:
        x = x.dropna()
        if x.empty:
            return float("nan")
        sd = float(x.std())
        if sd == 0.0 or not np.isfinite(sd):
            return float("nan")
        return ((float(x.mean()) - rf_daily) / sd) * np.sqrt(252.0)

    return ret.rolling(window).apply(_sh, raw=False)


def drawdown_series(equity: pd.Series) -> pd.Series:
    eq = equity.dropna()
    roll_max = eq.cummax()
    return (eq / roll_max) - 1.0


def kelly_fraction_from_trades(trades: pd.DataFrame) -> dict[str, float]:
    """
    Half-Kelly capped at 25% by default. Returns stats for UI.
    """
    if trades is None or trades.empty or "pnl" not in trades.columns:
        return {"kelly": float("nan"), "half_kelly": float("nan"), "win_rate": float("nan"), "b": float("nan")}

    pnl = trades["pnl"].dropna().astype(float)
    if pnl.empty:
        return {"kelly": float("nan"), "half_kelly": float("nan"), "win_rate": float("nan"), "b": float("nan")}

    wins = pnl[pnl > 0]
    losses = pnl[pnl < 0].abs()

    p = len(wins) / len(pnl) if len(pnl) else float("nan")
    avg_win = float(wins.mean()) if not wins.empty else float("nan")
    avg_loss = float(losses.mean()) if not losses.empty else float("nan")
    b = avg_win / avg_loss if np.isfinite(avg_win) and np.isfinite(avg_loss) and avg_loss != 0 else float("nan")

    kelly = float("nan")
    if np.isfinite(p) and np.isfinite(b) and b != 0:
        kelly = (p * b - (1.0 - p)) / b

    half_kelly = 0.5 * kelly if np.isfinite(kelly) else float("nan")
    return {"kelly": kelly, "half_kelly": half_kelly, "win_rate": p, "b": b}

