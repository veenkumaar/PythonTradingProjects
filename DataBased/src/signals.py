from __future__ import annotations
import numpy as np
import pandas as pd


def apply_return_threshold(pred_returns: pd.Series, threshold: float) -> pd.Series:
    """Generate position direction: 1, -1, or 0 if below threshold."""
    pos = np.where(pred_returns > threshold, 1, np.where(pred_returns < -threshold, -1, 0))
    return pd.Series(pos, index=pred_returns.index)


def volatility_position_sizing(pred_returns: pd.Series, realized_vol: pd.Series, target_risk: float = 0.001, min_vol: float = 1e-6) -> pd.Series:
    """Size positions so that |pred| / vol ~ target_risk. Returns signed size (capped)."""
    vol = realized_vol.clip(lower=min_vol)
    size = (pred_returns / vol) * target_risk
    size = size.clip(-1,1)
    return size


def combine_signal_direction_size(pred_returns: pd.Series, realized_vol: pd.Series, threshold: float, target_risk: float) -> pd.DataFrame:
    direction = apply_return_threshold(pred_returns, threshold)
    size = volatility_position_sizing(pred_returns, realized_vol, target_risk)
    return pd.DataFrame({'pred_return': pred_returns, 'direction': direction, 'size': size})
