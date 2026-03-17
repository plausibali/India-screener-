from __future__ import annotations

import matplotlib as mpl
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def apply_dark_mpl_theme() -> None:
    mpl.rcParams.update(
        {
            "figure.facecolor": "#0B0F19",
            "axes.facecolor": "#0B0F19",
            "axes.edgecolor": "#2A3441",
            "axes.labelcolor": "#E5E7EB",
            "xtick.color": "#9CA3AF",
            "ytick.color": "#9CA3AF",
            "grid.color": "#1F2937",
            "text.color": "#E5E7EB",
            "axes.titleweight": "bold",
            "axes.grid": True,
            "grid.alpha": 0.35,
            "grid.linestyle": "-",
            "legend.frameon": False,
        }
    )


def _format_date_axis(ax):
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=3, maxticks=8))
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(ax.xaxis.get_major_locator()))


def plot_master_chart(
    df: pd.DataFrame,
    *,
    entry_z: float,
    exit_z: float,
    title: str,
    show_signals: bool = True,
) -> plt.Figure:
    apply_dark_mpl_theme()

    d = df.dropna(subset=["Close"]).copy()
    fig, axes = plt.subplots(
        5,
        1,
        figsize=(12, 10),
        sharex=True,
        gridspec_kw={"height_ratios": [3.2, 1.2, 1.2, 1.2, 1.2]},
    )
    ax_price, ax_vol, ax_z, ax_rsi, ax_atr = axes

    # Panel 1: price + BB + markers
    ax_price.plot(d.index, d["Close"], color="#E5E7EB", linewidth=1.6, label="Close")
    if "bb_up" in d.columns and "bb_dn" in d.columns and "mean" in d.columns:
        ax_price.plot(d.index, d["mean"], color="#4CC9F0", linewidth=1.0, alpha=0.9, label="Mean")
        ax_price.plot(d.index, d["bb_up"], color="#F97316", linewidth=1.0, alpha=0.9, label=f"+{entry_z:.1f}σ")
        ax_price.plot(d.index, d["bb_dn"], color="#22C55E", linewidth=1.0, alpha=0.9, label=f"-{entry_z:.1f}σ")

    if show_signals and "z" in d.columns:
        buys = d[d["z"] < -entry_z]
        shorts = d[d["z"] > entry_z]
        ax_price.scatter(buys.index, buys["Close"], s=30, marker="^", color="#22C55E", alpha=0.9, label="BUY zone")
        ax_price.scatter(shorts.index, shorts["Close"], s=30, marker="v", color="#EF4444", alpha=0.9, label="SHORT zone")

    ax_price.set_title(title)
    ax_price.legend(ncol=4, loc="upper left")

    # Panel 2: volume
    if "Volume" in d.columns:
        up = d["Close"].diff().fillna(0) >= 0
        colors = np.where(up, "#22C55E", "#EF4444")
        ax_vol.bar(d.index, d["Volume"], color=colors, alpha=0.45, width=1.0)
        vol_ma = d["Volume"].rolling(20).mean()
        ax_vol.plot(d.index, vol_ma, color="#FBBF24", linewidth=1.0, alpha=0.9, label="Vol 20D")
        ax_vol.legend(loc="upper left")

    # Panel 3: z-score
    if "z" in d.columns:
        ax_z.plot(d.index, d["z"], color="#A78BFA", linewidth=1.2)
        for y, c in [(entry_z, "#EF4444"), (-entry_z, "#22C55E"), (exit_z, "#9CA3AF"), (-exit_z, "#9CA3AF")]:
            ax_z.axhline(y, color=c, linewidth=1.0, alpha=0.65)
        ax_z.axhline(0, color="#374151", linewidth=1.0, alpha=0.8)
        ax_z.set_ylabel("Z")

    # Panel 4: RSI
    if "rsi" in d.columns:
        ax_rsi.plot(d.index, d["rsi"], color="#60A5FA", linewidth=1.2)
        ax_rsi.axhline(70, color="#EF4444", linewidth=1.0, alpha=0.6)
        ax_rsi.axhline(30, color="#22C55E", linewidth=1.0, alpha=0.6)
        ax_rsi.set_ylim(0, 100)
        ax_rsi.set_ylabel("RSI")

    # Panel 5: ATR
    if "atr" in d.columns:
        ax_atr.plot(d.index, d["atr"], color="#FBBF24", linewidth=1.2)
        ax_atr.set_ylabel("ATR")

    for ax in axes:
        _format_date_axis(ax)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.tight_layout()
    return fig


def plot_equity_bundle(
    equity: pd.Series,
    buy_hold: pd.Series | None = None,
    benchmark: pd.Series | None = None,
    drawdown: pd.Series | None = None,
    rolling_sharpe: pd.Series | None = None,
    title: str = "Equity Curve",
) -> plt.Figure:
    apply_dark_mpl_theme()

    fig, axes = plt.subplots(3, 1, figsize=(12, 7.5), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.2, 1.2]})
    ax_eq, ax_dd, ax_sh = axes

    ax_eq.plot(equity.index, equity.values, color="#4CC9F0", linewidth=1.8, label="Strategy")
    if buy_hold is not None and not buy_hold.empty:
        ax_eq.plot(buy_hold.index, buy_hold.values, color="#E5E7EB", linewidth=1.2, alpha=0.8, label="Buy & Hold")
    if benchmark is not None and not benchmark.empty:
        ax_eq.plot(benchmark.index, benchmark.values, color="#F97316", linewidth=1.2, alpha=0.85, label="Nifty 50")
    ax_eq.set_title(title)
    ax_eq.legend(ncol=3, loc="upper left")

    if drawdown is not None and not drawdown.empty:
        ax_dd.fill_between(drawdown.index, drawdown.values * 100.0, 0, color="#EF4444", alpha=0.25)
        ax_dd.plot(drawdown.index, drawdown.values * 100.0, color="#EF4444", linewidth=1.0, alpha=0.85)
        ax_dd.set_ylabel("DD %")

    if rolling_sharpe is not None and not rolling_sharpe.empty:
        ax_sh.plot(rolling_sharpe.index, rolling_sharpe.values, color="#A78BFA", linewidth=1.2)
        ax_sh.axhline(0, color="#374151", linewidth=1.0, alpha=0.7)
        ax_sh.set_ylabel("Sharpe (63D)")

    for ax in axes:
        _format_date_axis(ax)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.tight_layout()
    return fig

