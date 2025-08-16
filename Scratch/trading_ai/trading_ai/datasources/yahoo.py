from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional
import pandas as pd
import yfinance as yf


@dataclass
class YahooPriceProvider:
    symbol: str
    start: str
    end: str
    interval: str = "1d"
    cache_dir: Path = Path("data/cache")
    force_refresh: bool = False

    def fetch(self) -> pd.DataFrame:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file = self.cache_dir / f"{self.symbol}_{self.start}_{self.end}_{self.interval}.parquet"
        if cache_file.exists() and not self.force_refresh:
            return pd.read_parquet(cache_file)
        data = yf.download(self.symbol, start=self.start, end=self.end, interval=self.interval, auto_adjust=True, progress=False)
        data.index = data.index.tz_localize(None)
        # yfinance can sometimes return a column MultiIndex for multi-ticker; ensure flat columns
        if isinstance(data.columns, pd.MultiIndex):
            # select the level matching the symbol
            if self.symbol in data.columns.levels[1]:
                data = data.xs(self.symbol, axis=1, level=1)
            else:
                data.columns = ['_'.join([c for c in col if c]) for col in data.columns]
        # Drop duplicate columns if any (keep first)
        if data.columns.duplicated().any():
            data = data.loc[:, ~data.columns.duplicated()].copy()
        # Ensure standard column names
        rename_map = {c: c.capitalize() for c in data.columns}
        data = data.rename(columns=rename_map)
        # Some intervals may return lowercase already; enforce required columns existence
        required = {"Open", "High", "Low", "Close", "Volume"}
        missing = required - set(data.columns)
        if missing:
            raise ValueError(f"Missing expected columns from Yahoo data: {missing}")
        data.to_parquet(cache_file)
        return data
