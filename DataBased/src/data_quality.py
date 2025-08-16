from __future__ import annotations
import pandas as pd
from .config import HISTORICAL_CSV
from typing import Tuple

EXPECTED_FREQ = pd.Timedelta('5min')


def detect_gaps(df: pd.DataFrame, freq: str = '5min') -> pd.DataFrame:
    """Return rows where a time gap larger than expected occurs before the row."""
    if df.empty:
        return pd.DataFrame(columns=['timestamp','gap_minutes'])
    s = df['timestamp'].sort_values().reset_index(drop=True)
    deltas = s.diff()
    expected = pd.Timedelta(freq)
    mask = deltas > expected
    gaps = pd.DataFrame({
        'timestamp': s[mask].values,
        'gap_minutes': deltas[mask].dt.total_seconds() / 60.0
    })
    return gaps


def summarize_hours(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate simple stats by hour (UTC)."""
    g = df.groupby(df['timestamp'].dt.hour).agg(
        count=('close','count'),
        avg_range=('close', lambda x: (x.max()-x.min()) if len(x)>0 else 0),
        avg_volume=('volume','mean')
    )
    return g


def filter_liquid_hours(df: pd.DataFrame, keep_hours: Tuple[int,int] = (6,20)) -> pd.DataFrame:
    """Keep only rows whose hour is within inclusive keep_hours range (UTC)."""
    start, end = keep_hours
    hours = df['timestamp'].dt.hour
    if start <= end:
        mask = (hours >= start) & (hours <= end)
    else:  # wrap midnight
        mask = (hours >= start) | (hours <= end)
    return df.loc[mask].reset_index(drop=True)


def apply_basic_cleaning(df: pd.DataFrame, drop_iliquid: bool = False, keep_hours=(6,20)) -> pd.DataFrame:
    """Optionally remove low-liquidity hours."""
    if drop_iliquid:
        df = filter_liquid_hours(df, keep_hours)
    return df.reset_index(drop=True)

if __name__ == '__main__':
    import sys
    path = sys.argv[1] if len(sys.argv)>1 else str(HISTORICAL_CSV)
    from .data_loader import load_ohlcv  # type: ignore
    raw = load_ohlcv(path)
    gaps = detect_gaps(raw)
    print('Gap count:', len(gaps))
    if not gaps.empty:
        print(gaps.head())
    print('\nHourly summary:')
    print(summarize_hours(raw))
