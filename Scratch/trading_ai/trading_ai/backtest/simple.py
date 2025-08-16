from __future__ import annotations
import pandas as pd


def simple_backtest(price_df: pd.DataFrame, signal_df: pd.DataFrame, fee_bps: float = 1.0) -> pd.DataFrame:
    """Vectorized long-only backtest.

    Assumes at most 1 unit position when signal==1 else 0. Applies trading cost on position changes.
    """
    df = price_df.join(signal_df[["signal"]], how="inner")
    df["ret"] = df["Close"].pct_change().fillna(0)
    df["position"] = df["signal"].shift(1).fillna(0)
    df["trade"] = df["position"].diff().abs().fillna(df["position"])  # enters/exits
    fee = fee_bps / 10000.0
    df["strategy_ret"] = df["position"] * df["ret"] - df["trade"] * fee
    df["cum_equity"] = (1 + df["strategy_ret"]).cumprod()
    return df
