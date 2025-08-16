from __future__ import annotations
import pandas as pd
import ta
import numpy as np


def compute_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # Some data sources may return single-column DataFrames; squeeze them
    for col in ["Close", "High", "Low", "Open", "Volume"]:
        if col in df.columns and isinstance(df[col], pd.DataFrame):
            if df[col].shape[1] == 1:
                df[col] = df[col].iloc[:, 0]
            else:
                raise ValueError(f"Column {col} unexpectedly has multiple inner columns: {df[col].columns}")
    # Returns & lag structure
    df["ret_1d"] = df["Close"].pct_change()
    for lag in [2, 3, 5, 10]:
        df[f"ret_{lag}d"] = df["Close"].pct_change(lag)
    # Rolling volatility & z-scores
    def _zscore(series: pd.Series, window: int) -> pd.Series:
        m = series.rolling(window).mean()
        s = series.rolling(window).std()
        z = (series - m) / s
        return z.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    for win in [5, 10, 20]:
        df[f"vol_{win}"] = df["ret_1d"].rolling(win).std()
        df[f"close_z_{win}"] = _zscore(df["Close"], win)
    # Volume features
    for win in [5, 10, 20]:
        df[f"volu_mean_{win}"] = df["Volume"].rolling(win).mean()
        vol_std = df["Volume"].rolling(win).std()
        z = (df["Volume"] - df[f"volu_mean_{win}"]) / vol_std
        df[f"volu_z_{win}"] = z.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    df["volu_ratio_5_20"] = (df["volu_mean_5"] / df["volu_mean_20"]).replace([np.inf, -np.inf], np.nan).fillna(1.0)
    df["sma_10"] = df["Close"].rolling(10).mean()
    df["sma_20"] = df["Close"].rolling(20).mean()
    df["sma_ratio"] = df["sma_10"] / df["sma_20"]
    df["rsi_14"] = ta.momentum.RSIIndicator(df["Close"], window=14).rsi()
    macd = ta.trend.MACD(df["Close"])
    df["macd"] = macd.macd()
    df["macd_signal"] = macd.macd_signal()
    df["macd_diff"] = macd.macd_diff()
    df["atr_14"] = ta.volatility.AverageTrueRange(df["High"], df["Low"], df["Close"], window=14).average_true_range()
    df["volatility_10"] = df["ret_1d"].rolling(10).std()

    # Regime / volatility state labeler
    vol_window = 20
    vol_series = df["ret_1d"].rolling(vol_window).std()
    low, high = vol_series.quantile(0.33), vol_series.quantile(0.66)
    def classify(v):
        if np.isnan(v):
            return np.nan
        if v < low:
            return 0  # low vol regime
        if v > high:
            return 2  # high vol regime
        return 1      # mid vol
    df["vol_regime"] = vol_series.apply(classify)
    # One-hot encode regimes (optional for models)
    regime_dummies = pd.get_dummies(df["vol_regime"], prefix="reg")
    df = pd.concat([df, regime_dummies], axis=1)

    # Determine warmup length (largest rolling window + horizon buffer)
    warmup = 25  # covers max 20-day window plus margin
    df = df.iloc[warmup:]
    # Fill any remaining NaNs in derived z-score or regime dummies with 0 (non-informative)
    z_cols = [c for c in df.columns if c.endswith('_z_5') or c.endswith('_z_10') or c.endswith('_z_20') or 'close_z_' in c]
    z_cols += [c for c in df.columns if c.startswith('reg_')]
    for c in z_cols:
        if c in df.columns:
            df[c] = df[c].fillna(0.0)
    df = df.dropna()
    return df
