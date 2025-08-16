from pathlib import Path
import joblib

from .data_loader import load_ohlcv
from .config import HISTORICAL_CSV
from .features import build_feature_matrix

MODEL_FILE = Path('models/rf_next_return.joblib')


def load_model():
    return joblib.load(MODEL_FILE)


def predict_next_return(csv_path: str | None = None):
    if csv_path is None:
        csv_path = str(HISTORICAL_CSV)
    raw = load_ohlcv(csv_path)
    feat = build_feature_matrix(raw)
    latest = feat.iloc[-1]
    X = latest.drop(labels=['ret_1_future','timestamp']).to_frame().T
    model = load_model()
    pred = model.predict(X)[0]
    print(f'Predicted next 5m return: {pred:.6f} ({pred*100:.4f}%)')
    # naive directional signal
    direction = 'LONG' if pred > 0 else 'SHORT'
    print('Suggested direction:', direction)

if __name__ == '__main__':
    predict_next_return()
