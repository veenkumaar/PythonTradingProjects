from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error as mse_fn
from sklearn.ensemble import RandomForestRegressor
import joblib

from .data_loader import load_ohlcv
from .config import HISTORICAL_CSV
from .features import build_feature_matrix, select_feature_columns
from .logging_utils import append_csv, mlflow_log
from .data_quality import apply_basic_cleaning

MODEL_PATH = Path('models')
MODEL_PATH.mkdir(exist_ok=True)


def train(csv_path: str | None = None, drop_iliquid=False):
    if csv_path is None:
        csv_path = str(HISTORICAL_CSV)
    raw = load_ohlcv(csv_path)
    raw = apply_basic_cleaning(raw, drop_iliquid=drop_iliquid)
    feat = build_feature_matrix(raw, classification=True)
    target = feat['ret_1_future']
    feature_cols = select_feature_columns(feat, 'ret_1_future')
    X = feat[feature_cols]

    X_train, X_test, y_train, y_test = train_test_split(X, target, test_size=0.2, shuffle=False)

    model = RandomForestRegressor(n_estimators=300, max_depth=8, n_jobs=-1, random_state=42)
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    # Backward compatibility if sklearn version lacks 'squared' argument
    try:
        rmse = mse_fn(y_test, preds, squared=False)  # type: ignore[arg-type]
    except TypeError:
        rmse = (mse_fn(y_test, preds)) ** 0.5
    r2 = r2_score(y_test, preds)
    directional_acc = ((preds > 0) == (y_test > 0)).mean()
    print(f'RMSE: {rmse:.6f} R2: {r2:.4f} DirectionalAcc: {directional_acc:.4f}')
    model_path = MODEL_PATH / 'rf_next_return.joblib'
    joblib.dump(model, model_path)
    print('Model saved to', model_path)
    metrics = {
        'rmse': rmse,
        'r2': r2,
        'directional_acc': directional_acc,
        'n_samples': len(feat),
    }
    append_csv(metrics)
    mlflow_log('rf_regression', params={'n_estimators':300,'max_depth':8}, metrics=metrics, artifacts={'model': str(model_path)})

if __name__ == '__main__':
    train()
