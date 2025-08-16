from __future__ import annotations
import pandas as pd
from pathlib import Path
from .data_loader import load_ohlcv
from .config import HISTORICAL_CSV
from .features import build_feature_matrix

CACHE_DIR = Path('cache')
CACHE_DIR.mkdir(exist_ok=True)


def build_and_cache(csv_path: str | None = None, classification=True, cache_name='features.parquet') -> str:
    if csv_path is None:
        csv_path = str(HISTORICAL_CSV)
    feat = build_feature_matrix(load_ohlcv(csv_path), classification=classification)
    out_path = CACHE_DIR / cache_name
    feat.to_parquet(out_path, index=False)
    return str(out_path)


def load_cached(cache_name='features.parquet') -> pd.DataFrame:
    return pd.read_parquet(CACHE_DIR / cache_name)

if __name__ == '__main__':
    path = build_and_cache()
    print('Cached features at', path)
