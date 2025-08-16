from __future__ import annotations
import pandas as pd


def combine_signal_frames(signal_frames: dict[str, pd.DataFrame], signal_col: str = "signal") -> pd.DataFrame:
    """Combine multiple strategy signal DataFrames into a single frame of raw signals.

    Each input frame must be indexed by datetime and contain a binary/int signal column.
    Result columns are named <strategy>.
    """
    renamed = []
    for name, df in signal_frames.items():
        if signal_col not in df.columns:
            raise ValueError(f"Frame {name} missing column {signal_col}")
        renamed.append(df[[signal_col]].rename(columns={signal_col: name}))
    out = pd.concat(renamed, axis=1).sort_index()
    return out


def equal_weight_allocator(raw_signals: pd.DataFrame, max_gross_leverage: float = 1.0) -> pd.DataFrame:
    """Convert raw discrete signals (0/1 or -1/0/1) into portfolio weights equally distributed.

    For each timestamp, allocate equal weight to active (non-zero) signals while respecting max gross leverage.
    """
    df = raw_signals.copy()
    active = (df != 0).astype(int)
    counts = active.sum(axis=1).replace(0, pd.NA)
    weights = active.div(counts, axis=0).fillna(0)
    weights = weights * max_gross_leverage
    return weights
