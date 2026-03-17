from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class BacktestParams:
    entry_z: float = 2.0
    exit_z: float = 0.5
    trend_thr: float = 1.5
    use_rsi_confirm: bool = True
    use_atr_stop: bool = True
    atr_mult: float = 1.5
    allocation: float = 0.95  # fraction of available cash per trade
    rf_annual: float = 0.065


def _signal_on_day(row: pd.Series, p: BacktestParams) -> str:
    z = row.get("z", np.nan)
    rsi = row.get("rsi", np.nan)
    slope = row.get("ma50_slope_pct", np.nan)

    if np.isfinite(slope) and abs(float(slope)) > p.trend_thr:
        return "BLOCKED"

    if not np.isfinite(z):
        return "NONE"

    z = float(z)
    if z < -p.entry_z:
        if p.use_rsi_confirm and (not np.isfinite(rsi) or float(rsi) >= 40):
            return "NONE"
        return "BUY"
    if z > p.entry_z:
        if p.use_rsi_confirm and (not np.isfinite(rsi) or float(rsi) <= 60):
            return "NONE"
        return "SHORT"
    return "NONE"


def run_backtest(
    df: pd.DataFrame,
    *,
    starting_capital: float = 1_000_000.0,
    params: BacktestParams = BacktestParams(),
) -> dict[str, object]:
    """
    Realistic execution: signal on Close(T), execute at Open(T+1).
    Supports long and short, with optional ATR stop and mean-reversion exit.
    """
    if df is None or df.empty:
        return {
            "equity": pd.Series(dtype=float),
            "trades": pd.DataFrame(),
            "daily": pd.DataFrame(),
        }

    data = df.copy()
    for c in ["Open", "High", "Low", "Close"]:
        if c not in data.columns:
            raise ValueError(f"Missing column {c}")

    cash = float(starting_capital)
    position = 0  # shares, positive long, negative short
    entry_price = np.nan
    entry_date = None
    stop_price = np.nan

    equity = []
    rows_daily = []
    trades = []

    idx = data.index
    for i in range(len(data)):
        row = data.iloc[i]
        date = idx[i]

        # Mark-to-market at today's close
        close = float(row["Close"])
        mtm = cash
        if position > 0:
            mtm = cash + position * close
        elif position < 0:
            sh = abs(position)
            mtm = cash + (sh * float(entry_price)) + (float(entry_price) - close) * sh

        equity.append(mtm)
        rows_daily.append(
            {
                "date": date,
                "cash": cash,
                "position": position,
                "close": close,
                "equity": mtm,
            }
        )

        # Can't execute on last bar because we use next-day open
        if i >= len(data) - 1:
            continue

        next_open = float(data.iloc[i + 1]["Open"])

        # Manage exits first (stop / mean reversion)
        if position != 0:
            z = row.get("z", np.nan)
            exit_by_mean = bool(np.isfinite(z) and abs(float(z)) < params.exit_z)

            exit_by_stop = False
            if params.use_atr_stop and np.isfinite(stop_price):
                if position > 0 and next_open <= float(stop_price):
                    exit_by_stop = True
                if position < 0 and next_open >= float(stop_price):
                    exit_by_stop = True

            if exit_by_stop or exit_by_mean:
                exit_price = next_open
                exit_date = idx[i + 1]
                side = "LONG" if position > 0 else "SHORT"
                sh = abs(position)

                if position > 0:
                    cash += sh * exit_price
                    pnl = (exit_price - float(entry_price)) * sh
                else:
                    cash += sh * float(entry_price) + (float(entry_price) - exit_price) * sh
                    pnl = (float(entry_price) - exit_price) * sh

                trades.append(
                    {
                        "side": side,
                        "entry_date": entry_date,
                        "exit_date": exit_date,
                        "entry_price": float(entry_price),
                        "exit_price": float(exit_price),
                        "shares": int(sh),
                        "pnl": float(pnl),
                        "exit_reason": "STOP" if exit_by_stop else "MEAN",
                    }
                )

                position = 0
                entry_price = np.nan
                entry_date = None
                stop_price = np.nan

        # If flat, check for entry signal on today's close, execute next open
        if position == 0:
            sig = _signal_on_day(row, params)
            if sig in ("BUY", "SHORT"):
                exec_price = next_open
                if exec_price <= 0:
                    continue

                alloc_cash = cash * params.allocation
                shares = int(alloc_cash / exec_price)
                if shares <= 0:
                    continue

                if sig == "BUY":
                    cash -= shares * exec_price
                    position = shares
                    side = "LONG"
                else:
                    cash -= shares * exec_price
                    position = -shares
                    side = "SHORT"

                entry_price = exec_price
                entry_date = idx[i + 1]

                # ATR stop set at entry
                if params.use_atr_stop:
                    atr = row.get("atr", np.nan)
                    if np.isfinite(atr):
                        if position > 0:
                            stop_price = entry_price - (params.atr_mult * float(atr))
                        else:
                            stop_price = entry_price + (params.atr_mult * float(atr))

                trades.append(
                    {
                        "side": side,
                        "entry_date": entry_date,
                        "exit_date": pd.NaT,
                        "entry_price": float(entry_price),
                        "exit_price": np.nan,
                        "shares": int(shares),
                        "pnl": np.nan,
                        "exit_reason": None,
                    }
                )

    eq = pd.Series(equity, index=idx, name="equity")
    daily = pd.DataFrame(rows_daily).set_index("date")

    # Update open trades in log (optional), but keep trade log consistent:
    # remove the "entry stub" rows and keep only completed trades for analysis.
    trades_df = pd.DataFrame(trades)
    if not trades_df.empty:
        trades_df = trades_df[trades_df["exit_date"].notna()].copy()
        trades_df.sort_values("entry_date", inplace=True)
        trades_df.reset_index(drop=True, inplace=True)

    return {
        "equity": eq,
        "daily": daily,
        "trades": trades_df,
    }

