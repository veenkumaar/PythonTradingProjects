from __future__ import annotations
import argparse
import time
from pathlib import Path
import sys
import joblib
import pandas as pd
from datetime import datetime

from .data_loader import load_ohlcv
from .config import HISTORICAL_CSV, LIVE_BARS_CSV, DEFAULT_MODEL_PATH, DEFAULT_SYMBOL
from .features import build_feature_matrix, select_feature_columns
from .data_quality import apply_basic_cleaning
from .signals import apply_return_threshold, volatility_position_sizing

DEFAULT_MODEL = DEFAULT_MODEL_PATH

def log(msg: str):
    print(f"[{datetime.utcnow().isoformat()}] {msg}")

def train_model(df: pd.DataFrame, model_path: Path, drop_iliquid: bool) -> object:
    from sklearn.model_selection import train_test_split
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.metrics import mean_squared_error
    raw = apply_basic_cleaning(df, drop_iliquid=drop_iliquid)
    feat = build_feature_matrix(raw, classification=True)
    target_col = 'ret_1_future'
    feature_cols = select_feature_columns(feat, target_col)
    X = feat[feature_cols]
    y = feat[target_col]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
    model = RandomForestRegressor(n_estimators=300, max_depth=8, n_jobs=-1, random_state=42)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    rmse = mean_squared_error(y_test, preds, squared=False) if hasattr(mean_squared_error,'__call__') else mean_squared_error(y_test, preds) ** 0.5
    log(f"Model trained. Samples={len(feat)} RMSE={rmse:.6f}")
    model_path.parent.mkdir(exist_ok=True, parents=True)
    joblib.dump({'model': model, 'features': feature_cols, 'target': target_col}, model_path)
    log(f"Saved model -> {model_path}")
    return {'model': model, 'features': feature_cols, 'target': target_col}

def load_model(model_path: Path):
    bundle = joblib.load(model_path)
    if isinstance(bundle, dict) and 'model' in bundle:
        return bundle
    return {'model': bundle, 'features': getattr(bundle, 'feature_names_in_', []), 'target': 'ret_1_future'}

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    return build_feature_matrix(df, classification=True)

def generate_signal(feat: pd.DataFrame, bundle: dict, threshold: float, target_risk: float):
    model = bundle['model']
    feature_cols = bundle['features']
    latest = feat.iloc[-1]
    X = latest[feature_cols].to_frame().T
    pred = float(model.predict(X)[0])
    direction = 1 if pred > threshold else (-1 if pred < -threshold else 0)
    tail_preds = model.predict(feat[feature_cols].tail(min(200, len(feat))))
    pred_std = tail_preds.std() if tail_preds.std() > 1e-12 else 1e-12
    confidence = min(1.0, abs(pred)/(2*pred_std))
    if 'realized_vol_24' in feat.columns:
        vol = float(feat['realized_vol_24'].iloc[-1]) or 1e-6
    else:
        vol = float(feat['close'].pct_change().rolling(24).std().iloc[-1]) or 1e-6
    size = max(-1,min(1,(pred/vol)*target_risk))
    signal_text = 'LONG' if direction == 1 else ('SHORT' if direction == -1 else 'FLAT')
    action = 'buy' if direction == 1 else ('sell' if direction == -1 else 'hold')
    return {
        'pred_return': pred,
        'direction': direction,
        'signal': signal_text,
        'action': action,
        'size': size,
        'confidence': confidence,
        'timestamp': str(latest['timestamp'])
    }

def main():
    parser = argparse.ArgumentParser(description=f'Continuous live prediction loop for {DEFAULT_SYMBOL} 5m model.')
    parser.add_argument('--historical', default=str(HISTORICAL_CSV), help='Historical CSV file path')
    parser.add_argument('--live', default=str(LIVE_BARS_CSV), help='Live updating CSV path (if present)')
    parser.add_argument('--model', default=str(DEFAULT_MODEL), help='Model file path')
    parser.add_argument('--interval', type=float, default=5.0, help='Loop sleep seconds')
    parser.add_argument('--threshold', type=float, default=0.0002, help='Return threshold for direction')
    parser.add_argument('--target-risk', type=float, default=0.25, help='Volatility scaled target risk factor')
    parser.add_argument('--retrain-on-new', action='store_true', help='Retrain model when new live rows detected')
    parser.add_argument('--drop-illiquid', action='store_true', help='Apply illiquid hour filtering during training')
    parser.add_argument('--max-loops', type=int, default=0, help='Limit number of loops (0 = infinite)')
    args = parser.parse_args()

    hist_path = Path(args.historical)
    if not hist_path.exists():
        log(f"Historical file not found: {hist_path}")
        sys.exit(1)

    try:
        base_df = load_ohlcv(hist_path)
    except Exception as e:
        log(f"Failed to load historical data: {e}")
        sys.exit(1)

    model_path = Path(args.model)
    if model_path.exists():
        log('Loading existing model...')
        bundle = load_model(model_path)
    else:
        log('No model found. Training initial model...')
        bundle = train_model(base_df, model_path, drop_iliquid=args.drop_illiquid)

    last_live_mtime = None
    live_path = Path(args.live)
    loop_count = 0
    log('Starting prediction loop. CTRL+C to stop.')
    try:
        while True:
            loop_count += 1
            if live_path.exists():
                mtime = live_path.stat().st_mtime
                if last_live_mtime is None or mtime > last_live_mtime:
                    try:
                        live_df = pd.read_csv(live_path)
                        if 'timestamp' in live_df.columns:
                            live_df['timestamp'] = pd.to_datetime(live_df['timestamp'])
                        new_rows = live_df[live_df['timestamp'] > base_df['timestamp'].max()]
                        if not new_rows.empty:
                            base_df = pd.concat([base_df, new_rows], ignore_index=True).sort_values('timestamp')
                            log(f"Appended {len(new_rows)} new live rows.")
                            if args.retrain_on_new:
                                log('Retraining model with new data...')
                                bundle = train_model(base_df, model_path, drop_iliquid=args.drop_illiquid)
                    except Exception as e:
                        log(f"Failed to process live file: {e}")
                    last_live_mtime = mtime

            feat = build_features(base_df)
            missing = [c for c in bundle['features'] if c not in feat.columns]
            if missing:
                log(f"Feature mismatch detected ({len(missing)} missing). Retraining.")
                bundle = train_model(base_df, model_path, drop_iliquid=args.drop_illiquid)
                feat = build_features(base_df)

            signal = generate_signal(feat, bundle, args.threshold, args.target_risk)
            log(f"Signal {signal['timestamp']} pred={signal['pred_return']:.6f} dir={signal['signal']} size={signal['size']:.3f} conf={signal['confidence']:.2f} action={signal['action']}")

            if args.max_loops and loop_count >= args.max_loops:
                log('Max loops reached; exiting.')
                break
            time.sleep(args.interval)
    except KeyboardInterrupt:
        log('Stopped by user.')

if __name__ == '__main__':
    main()
