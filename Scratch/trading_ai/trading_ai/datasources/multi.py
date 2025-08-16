from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List
import pandas as pd
import yfinance as yf

try:
    from binance.client import Client  # type: ignore
except Exception:  # pragma: no cover
    Client = None  # fallback if binance not installed


# ---------- Utility merging ----------

def merge_price_frames(frames: dict[str, pd.DataFrame], suffix_cols: bool = True) -> pd.DataFrame:
    """Merge multiple OHLCV frames on index with symbol suffixes for feature independence.

    Each frame must contain: Open High Low Close Volume
    """
    renamed = []
    for symbol, df in frames.items():
        base = df.copy()
        cols = {c: f"{c}_{symbol}" for c in ["Open", "High", "Low", "Close", "Volume"]} if suffix_cols else {}
        if cols:
            base = base.rename(columns=cols)
        renamed.append(base)
    out = pd.concat(renamed, axis=1).sort_index()
    out = out.loc[~out.index.duplicated()]
    return out


# ---------- Multi Yahoo Provider ----------

@dataclass
class MultiYahooPriceProvider:
    symbols: List[str]
    start: str
    end: str
    interval: str = "1d"
    cache_dir: Path = Path("data/cache")
    force_refresh: bool = False

    def fetch(self) -> dict[str, pd.DataFrame]:
        from .yahoo import YahooPriceProvider
        frames = {}
        for sym in self.symbols:
            frames[sym] = YahooPriceProvider(sym, self.start, self.end, self.interval, self.cache_dir, self.force_refresh).fetch()
        return frames


# ---------- CSV Loader ----------

@dataclass
class CSVPriceLoader:
    path: Path
    symbol: str
    parse_dates: bool = True
    date_col: str = "Date"

    def fetch(self) -> pd.DataFrame:
        df = pd.read_csv(self.path)
        if self.parse_dates and self.date_col in df.columns:
            df[self.date_col] = pd.to_datetime(df[self.date_col])
            df = df.set_index(self.date_col).sort_index()
        # Standardize column capitalization
        rename_map = {c: c.capitalize() for c in df.columns}
        df = df.rename(columns=rename_map)
        required = {"Open", "High", "Low", "Close", "Volume"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"CSV missing required columns: {missing}")
        return df


# ---------- Binance Provider (spot klines) ----------

@dataclass
class BinancePriceProvider:
    symbol: str  # e.g. 'BTCUSDT'
    interval: str = "1h"
    limit: int = 1000
    api_key: str | None = None
    api_secret: str | None = None

    def fetch(self) -> pd.DataFrame:
        if Client is None:
            raise ImportError("python-binance not installed. Install with 'pip install python-binance'.")
        client = Client(self.api_key, self.api_secret)
        klines = client.get_klines(symbol=self.symbol, interval=self.interval, limit=self.limit)
        cols = [
            "OpenTime","Open","High","Low","Close","Volume","CloseTime","QuoteAssetVolume","NumberOfTrades","TakerBuyBase","TakerBuyQuote","Ignore"
        ]
        df = pd.DataFrame(klines, columns=cols)
        df["OpenTime"] = pd.to_datetime(df["OpenTime"], unit="ms")
        df = df.set_index("OpenTime")
        for c in ["Open","High","Low","Close","Volume"]:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        df = df[["Open","High","Low","Close","Volume"]]
        return df
