import pandas as pd
import numpy as np

def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df['minute'] = df['timestamp'].dt.minute
    df['hour'] = df['timestamp'].dt.hour
    df['dayofweek'] = df['timestamp'].dt.dayofweek
    return df

def add_return_features(df: pd.DataFrame, horizons=(1,3,6,12)) -> pd.DataFrame:
    df = df.copy()
    # past returns
    for h in horizons:
        df[f'ret_{h}'] = df['close'].pct_change(h)
    # future returns (for multi-horizon targets)
    for h in horizons:
        df[f'future_ret_{h}'] = df['close'].shift(-h) / df['close'] - 1
    # primary regression target (next bar)
    df['ret_1_future'] = df['close'].shift(-1) / df['close'] - 1
    return df

def add_classification_labels(df: pd.DataFrame, horizons=(1,3,6), threshold: float = 0.0) -> pd.DataFrame:
    """Add binary up/down labels for specified future horizons.
    threshold: minimal return required to label as 1 (up)."""
    df = df.copy()
    for h in horizons:
        col = f'future_ret_{h}'
        if col not in df.columns:
            df[col] = df['close'].shift(-h) / df['close'] - 1
        df[f'label_up_{h}'] = (df[col] > threshold).astype(int)
    return df

def add_rolling_stats(df: pd.DataFrame, windows=(3,6,12,24,48)) -> pd.DataFrame:
    df = df.copy()
    for w in windows:
        df[f'roll_mean_{w}'] = df['close'].rolling(w).mean()
        df[f'roll_std_{w}'] = df['close'].rolling(w).std()
    return df

def add_atr(df: pd.DataFrame, window: int = 14) -> pd.DataFrame:
    df = df.copy()
    high = df['high']
    low = df['low']
    close = df['close']
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs()
    ], axis=1).max(axis=1)
    df[f'atr_{window}'] = tr.rolling(window).mean()
    return df

def ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()

def add_ema_rsi(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for span in (5,10,20):
        df[f'ema_{span}'] = ema(df['close'], span)
        df[f'ema_gap_{span}'] = df['close']/df[f'ema_{span}'] - 1
    # RSI (14)
    delta = df['close'].diff()
    up = delta.clip(lower=0)
    down = -delta.clip(upper=0)
    roll_up = up.rolling(14).mean()
    roll_down = down.rolling(14).mean()
    rs = roll_up / (roll_down + 1e-12)
    df['rsi_14'] = 100 - (100 / (1 + rs))
    return df

def add_bollinger(df: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    df = df.copy()
    ma = df['close'].rolling(window).mean()
    sd = df['close'].rolling(window).std()
    df[f'bb_z_{window}'] = (df['close'] - ma) / (sd + 1e-12)
    return df

def add_skew_kurt(df: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    df = df.copy()
    df[f'roll_skew_{window}'] = df['close'].rolling(window).skew()
    df[f'roll_kurt_{window}'] = df['close'].rolling(window).kurt()
    return df

def add_volume_features(df: pd.DataFrame, windows=(12,24,48)) -> pd.DataFrame:
    df = df.copy()
    df['vol_delta'] = df['volume'].diff()
    for w in windows:
        mean_vol = df['volume'].rolling(w).mean()
        df[f'vol_rel_{w}'] = df['volume'] / (mean_vol + 1e-12)
    return df

def add_realized_vol(df: pd.DataFrame, windows=(6,12,24)) -> pd.DataFrame:
    df = df.copy()
    ret1 = df['close'].pct_change()
    for w in windows:
        df[f'realized_vol_{w}'] = (ret1.rolling(w).apply(lambda x: np.sqrt(np.sum(x**2)), raw=True))
    return df

def add_session_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add session flags (UTC-based) and minutes since session open.
    London approx 07:00-16:59 UTC, New York 12:00-21:59 UTC."""
    df = df.copy()
    hours = df['timestamp'].dt.hour
    df['is_london'] = ((hours >= 7) & (hours <= 16)).astype(int)
    df['is_newyork'] = ((hours >= 12) & (hours <= 21)).astype(int)
    # minutes since session open (reset when session starts else accumulate)
    df['minutes_since_london_open'] = np.where(df['is_london']==1,
        (hours - 7) * 60 + df['timestamp'].dt.minute, -1)
    df['minutes_since_newyork_open'] = np.where(df['is_newyork']==1,
        (hours - 12) * 60 + df['timestamp'].dt.minute, -1)
    return df

def add_price_position(df: pd.DataFrame, windows=(20,50)) -> pd.DataFrame:
    df = df.copy()
    for w in windows:
        roll_min = df['close'].rolling(w).min()
        roll_max = df['close'].rolling(w).max()
        df[f'price_pos_{w}'] = (df['close'] - roll_min) / (roll_max - roll_min + 1e-12)
    return df

def build_feature_matrix(df: pd.DataFrame, classification: bool = True) -> pd.DataFrame:
    df = add_time_features(df)
    df = add_return_features(df)
    df = add_rolling_stats(df)
    df = add_atr(df)
    df = add_ema_rsi(df)
    df = add_bollinger(df)
    df = add_skew_kurt(df)
    df = add_volume_features(df)
    df = add_realized_vol(df)
    df = add_session_features(df)
    df = add_price_position(df)
    if classification:
        df = add_classification_labels(df)
    df = df.dropna().reset_index(drop=True)
    return df

def select_feature_columns(df: pd.DataFrame, target_col: str) -> list[str]:
    banned_prefixes = ('future_ret_', 'label_up_')
    banned_exact = {'timestamp', target_col, 'ret_1_future'}
    cols = [c for c in df.columns if c not in banned_exact and not any(c.startswith(p) for p in banned_prefixes)]
    return cols
