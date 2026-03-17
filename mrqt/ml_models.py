from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class MarkovModel:
    states: list[str]
    transition: pd.DataFrame  # rows=from, cols=to
    state_return: pd.Series   # expected next-day return per state


def _to_float(x: Any) -> float:
    try:
        return float(x)
    except Exception:
        return float("nan")


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build a practical, robust feature set from OHLCV only.
    """
    out = df.copy()
    out["ret_1d"] = out["Close"].pct_change()
    out["ret_5d"] = out["Close"].pct_change(5)
    out["ret_21d"] = out["Close"].pct_change(21)
    out["vol_21d"] = out["ret_1d"].rolling(21).std()
    out["vol_63d"] = out["ret_1d"].rolling(63).std()
    out["mom_21d"] = out["Close"] / out["Close"].shift(21) - 1.0
    out["mom_63d"] = out["Close"] / out["Close"].shift(63) - 1.0
    out["ma_20"] = out["Close"].rolling(20).mean()
    out["ma_50"] = out["Close"].rolling(50).mean()
    out["dist_ma20"] = out["Close"] / out["ma_20"] - 1.0
    out["dist_ma50"] = out["Close"] / out["ma_50"] - 1.0
    out["hl_spread"] = (out["High"] - out["Low"]) / out["Close"].replace(0, np.nan)
    out["vol_chg"] = out["Volume"].pct_change().replace([np.inf, -np.inf], np.nan)
    return out


def fit_markov_regime(close: pd.Series) -> MarkovModel:
    """
    Simple Markov regime model:
    - discretize daily returns into 4 states: Down/Up x Low/High volatility
    - estimate transition matrix and expected next-day return by state
    """
    px = close.dropna()
    r = px.pct_change().dropna()
    if len(r) < 200:
        states = ["DL", "DH", "UL", "UH"]
        empty = pd.DataFrame(np.nan, index=states, columns=states)
        return MarkovModel(states=states, transition=empty, state_return=pd.Series(np.nan, index=states))

    vol = r.rolling(21).std()
    vol_thr = float(vol.quantile(0.60))
    sign = np.where(r >= 0, "U", "D")
    vol_flag = np.where(vol >= vol_thr, "H", "L")
    st = pd.Series([f"{s}{v}" for s, v in zip(sign, vol_flag)], index=r.index)
    st = st.dropna()

    # Transition counts
    prev = st.shift(1).dropna()
    curr = st.loc[prev.index]
    states = ["DL", "DH", "UL", "UH"]
    counts = pd.crosstab(prev, curr).reindex(index=states, columns=states, fill_value=0)
    trans = counts.div(counts.sum(axis=1).replace(0, np.nan), axis=0)

    # Expected next-day return conditioned on state
    next_ret = r.shift(-1).reindex(st.index)
    sr = next_ret.groupby(st).mean().reindex(states)

    return MarkovModel(states=states, transition=trans, state_return=sr)


def expected_next_return_from_markov(mm: MarkovModel, current_state: str) -> float:
    if mm.transition is None or mm.transition.empty or current_state not in mm.transition.index:
        return float("nan")
    probs = mm.transition.loc[current_state]
    if probs.isna().all():
        return float("nan")
    return float((probs * mm.state_return).sum())


def make_supervised_dataset(df_feat: pd.DataFrame) -> pd.DataFrame:
    """
    Predict next-day direction: y = 1 if ret_1d(t+1) > 0 else 0
    """
    out = df_feat.copy()
    out["y"] = (out["ret_1d"].shift(-1) > 0).astype(int)
    return out

