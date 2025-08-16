from __future__ import annotations
import os
from pathlib import Path

# Central configuration for symbol / data paths.
# Change DEFAULT_SYMBOL (or set env SYMBOL) once and all modules adapt.

DEFAULT_SYMBOL: str = os.getenv("SYMBOL", "XAUUSD")  # e.g. XAUUSD, EURUSD
TIMEFRAME_MINUTES: str = os.getenv("TIMEFRAME_MINUTES", "5")  # '5' for 5‑minute bars
DATA_DIR = Path(os.getenv("DATA_DIR", "data"))

# Historical CSV naming convention: <SYMBOL><TIMEFRAME>.csv  (e.g. XAUUSD5.csv, EURUSD5.csv)
HISTORICAL_CSV = DATA_DIR / f"{DEFAULT_SYMBOL}{TIMEFRAME_MINUTES}.csv"

# Live bars CSV (optional; can be produced by external feed / EA)
LIVE_DIR = Path(os.getenv("LIVE_DIR", "live"))
LIVE_BARS_CSV = LIVE_DIR / os.getenv("LIVE_BARS_FILE", "latest_bars.csv")

# Model path (regression next return)
MODEL_DIR = Path(os.getenv("MODEL_DIR", "models"))
DEFAULT_MODEL_PATH = MODEL_DIR / os.getenv("MODEL_FILE", "rf_next_return.joblib")

__all__ = [
    "DEFAULT_SYMBOL",
    "TIMEFRAME_MINUTES",
    "DATA_DIR",
    "HISTORICAL_CSV",
    "LIVE_DIR",
    "LIVE_BARS_CSV",
    "MODEL_DIR",
    "DEFAULT_MODEL_PATH",
]
