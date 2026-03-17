from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class DcfInputs:
    fcf0: float  # last FY free cash flow
    years: int = 10
    growth: float = 0.10  # initial growth
    discount: float = 0.13  # discount rate
    terminal_growth: float = 0.04  # perpetuity growth


@dataclass(frozen=True)
class DcfResult:
    enterprise_value: float
    equity_value: float
    intrinsic_per_share: float
    fcf_series: list[float]
    pv_fcf_series: list[float]


def _to_float(x: Any) -> float:
    try:
        v = float(x)
    except Exception:
        return float("nan")
    return v


def extract_fcf_from_cashflow(cashflow: pd.DataFrame) -> float:
    """
    Best-effort FCF extraction from yfinance cashflow statement.
    Prefers 'Free Cash Flow', else OCF - CapEx, else NaN.
    """
    if cashflow is None or cashflow.empty:
        return float("nan")

    cf = cashflow.copy()
    # cashflow is typically rows=items, cols=periods
    # We want the most recent column.
    cols = list(cf.columns)
    if not cols:
        return float("nan")
    latest_col = cols[0]
    # yfinance sometimes orders newest->oldest, but not guaranteed; choose max if datetime
    if isinstance(cf.columns, pd.DatetimeIndex):
        latest_col = max(cf.columns)

    def _get(row_name: str) -> float:
        if row_name not in cf.index:
            return float("nan")
        return _to_float(cf.loc[row_name, latest_col])

    fcf = _get("Free Cash Flow")
    if np.isfinite(fcf):
        return float(fcf)

    ocf = _get("Operating Cash Flow")
    capex = _get("Capital Expenditure")
    if np.isfinite(ocf) and np.isfinite(capex):
        # CapEx is usually negative in statements
        return float(ocf + capex)

    return float("nan")


def dcf(
    inputs: DcfInputs,
    *,
    total_cash: float | None = None,
    total_debt: float | None = None,
    shares_outstanding: float | None = None,
) -> DcfResult:
    """
    Simple FCFF DCF:
    - Project FCF for N years
    - Discount at discount rate
    - Terminal value via Gordon growth
    - Convert EV -> Equity via cash - debt
    - Per share via shares_outstanding
    """
    fcf0 = float(inputs.fcf0)
    if not np.isfinite(fcf0) or fcf0 <= 0:
        return DcfResult(
            enterprise_value=float("nan"),
            equity_value=float("nan"),
            intrinsic_per_share=float("nan"),
            fcf_series=[],
            pv_fcf_series=[],
        )

    g = float(inputs.growth)
    r = float(inputs.discount)
    tg = float(inputs.terminal_growth)
    n = int(inputs.years)

    # Guardrails
    if r <= tg:
        return DcfResult(float("nan"), float("nan"), float("nan"), [], [])

    fcf_series: list[float] = []
    pv_series: list[float] = []
    pv_sum = 0.0

    for t in range(1, n + 1):
        fcf_t = fcf0 * ((1.0 + g) ** t)
        pv_t = fcf_t / ((1.0 + r) ** t)
        fcf_series.append(float(fcf_t))
        pv_series.append(float(pv_t))
        pv_sum += float(pv_t)

    terminal_fcf = fcf_series[-1] * (1.0 + tg)
    terminal_value = terminal_fcf / (r - tg)
    pv_terminal = terminal_value / ((1.0 + r) ** n)

    ev = pv_sum + float(pv_terminal)

    cash = float(total_cash) if total_cash is not None and np.isfinite(total_cash) else 0.0
    debt = float(total_debt) if total_debt is not None and np.isfinite(total_debt) else 0.0
    eq = ev + cash - debt

    sh = float(shares_outstanding) if shares_outstanding is not None and np.isfinite(shares_outstanding) and shares_outstanding > 0 else float("nan")
    per_share = (eq / sh) if np.isfinite(sh) else float("nan")

    return DcfResult(
        enterprise_value=float(ev),
        equity_value=float(eq),
        intrinsic_per_share=float(per_share),
        fcf_series=fcf_series,
        pv_fcf_series=pv_series,
    )

