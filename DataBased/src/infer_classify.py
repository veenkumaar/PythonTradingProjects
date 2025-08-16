from pathlib import Path
import joblib

from .data_loader import load_ohlcv
from .config import HISTORICAL_CSV
from .features import build_feature_matrix
from .data_quality import apply_basic_cleaning

MODEL_FILE = Path('models/rf_direction_h1.joblib')

def load_model_bundle():
    return joblib.load(MODEL_FILE)

def predict_direction(csv_path: str | None = None, drop_iliquid=False):
    if csv_path is None:
        csv_path = str(HISTORICAL_CSV)
    raw = load_ohlcv(csv_path)
    raw = apply_basic_cleaning(raw, drop_iliquid=drop_iliquid)
    feat = build_feature_matrix(raw, classification=True)
    bundle = load_model_bundle()
    model = bundle['model']
    feature_cols = bundle['features']
    latest = feat.iloc[-1]
    X = latest[feature_cols].to_frame().T
    prob_up = model.predict_proba(X)[:,1][0]
    direction = 'LONG' if prob_up > 0.5 else 'SHORT'
    print(f"Prob Up(next {bundle['target_horizon']} bar): {prob_up:.4f} -> {direction}")
    print('Threshold used:', bundle['threshold'])

if __name__ == '__main__':
    predict_direction()
