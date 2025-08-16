from __future__ import annotations
import time
from pathlib import Path
import threading
import joblib
import pandas as pd
from fastapi import FastAPI
from .config import HISTORICAL_CSV, LIVE_BARS_CSV, DEFAULT_SYMBOL
from pydantic import BaseModel
from typing import Optional

from .features import build_feature_matrix, select_feature_columns
from .signals import apply_return_threshold, volatility_position_sizing
from .data_loader import load_ohlcv

MODEL_PATH = Path('models/rf_next_return.joblib')  # could be swapped to DEFAULT_MODEL_PATH if added
DATA_DROP = LIVE_BARS_CSV  # file an EA can overwrite with latest N bars
STATE_CACHE = Path('live/feature_cache.parquet')
LIVE_DIR = Path('live')
LIVE_DIR.mkdir(exist_ok=True)

app = FastAPI(title=f"{DEFAULT_SYMBOL} Live Inference Service")

class SignalRequest(BaseModel):
    threshold: float = 0.0002
    target_risk: float = 0.25
    recent_only: bool = True  # if true just use dropped file; else reload full dataset

class SignalResponse(BaseModel):
    pred_return: float
    direction: int
    size: float
    confidence: float
    timestamp: str

# Global loaded model & last feature df
MODEL = None
FEATURE_DF: Optional[pd.DataFrame] = None
FEATURE_COLS: list[str] = []
TARGET_COL = 'ret_1_future'


def load_model_once():
    global MODEL
    if MODEL is None:
        MODEL = joblib.load(MODEL_PATH)
    return MODEL


def load_latest_bars() -> pd.DataFrame:
    if DATA_DROP.exists():
        df = pd.read_csv(DATA_DROP)
        if 'timestamp' in df.columns:
            df['timestamp'] = pd.to_datetime(df['timestamp'])
        return df.sort_values('timestamp')
    # fallback to historical file
    return load_ohlcv(str(HISTORICAL_CSV))


def build_or_update_features(recent_df: pd.DataFrame) -> pd.DataFrame:
    # For simplicity recompute; could be optimized by incremental update
    feat = build_feature_matrix(recent_df, classification=True)
    return feat


def latest_signal(threshold: float, target_risk: float, recent_only: bool) -> SignalResponse:
    model = load_model_once()
    raw = load_latest_bars() if recent_only else load_ohlcv(str(HISTORICAL_CSV))
    feat = build_or_update_features(raw)
    feature_cols = [c for c in feat.columns if c not in {TARGET_COL,'timestamp'} and not c.startswith('future_ret_') and not c.startswith('label_up_')]
    latest = feat.iloc[-1]
    X = latest[feature_cols].to_frame().T
    pred = float(model.predict(X)[0])
    direction = 1 if pred > threshold else (-1 if pred < -threshold else 0)
    # Confidence: scaled absolute prediction vs rolling std of predictions proxy
    preds_tail = model.predict(feat[feature_cols].tail(200))
    pred_std = preds_tail.std() if preds_tail.std() > 1e-12 else 1e-12
    confidence = min(1.0, abs(pred)/ (pred_std*2))
    # Size using realized volatility if present
    if 'realized_vol_24' in feat.columns:
        vol = float(feat['realized_vol_24'].iloc[-1]) or 1e-6
    else:
        vol = float(feat['close'].pct_change().rolling(24).std().iloc[-1]) or 1e-6
    size = max(-1,min(1,(pred/vol)*target_risk))
    return SignalResponse(
        pred_return=pred,
        direction=direction,
        size=size,
        confidence=confidence,
        timestamp=str(latest['timestamp'])
    )

@app.post('/signal', response_model=SignalResponse)
def get_signal(req: SignalRequest):
    return latest_signal(req.threshold, req.target_risk, req.recent_only)

@app.get('/health')
def health():
    return {'status':'ok'}

if __name__ == '__main__':
    import uvicorn
    uvicorn.run(app, host='0.0.0.0', port=8000)
