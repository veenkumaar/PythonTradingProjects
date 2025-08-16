from __future__ import annotations
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

from .data_loader import load_ohlcv
from .config import HISTORICAL_CSV
from .features import build_feature_matrix
from .signals import apply_return_threshold, volatility_position_sizing


def load_regression_model(path: str | Path = 'models/rf_next_return.joblib'):
    return joblib.load(path)


def run_backtest_regression(csv_path: str | None = None, model_path='models/rf_next_return.joblib',
                            ret_threshold=0.0002, vol_window=24, target_risk=0.25):
    if csv_path is None:
        csv_path = str(HISTORICAL_CSV)
    raw = load_ohlcv(csv_path)
    feat = build_feature_matrix(raw, classification=True)
    model = load_regression_model(model_path)
    target_col = 'ret_1_future'
    # conservative feature column selection: drop any future / label / timestamp
    feature_cols = [c for c in feat.columns if c not in {target_col,'timestamp'} and not c.startswith('future_ret_') and not c.startswith('label_up_')]
    X = feat[feature_cols]
    preds = model.predict(X)
    future_ret = feat[target_col]
    series_pred = pd.Series(preds, index=feat.index)
    realized_vol = feat['realized_vol_24'] if 'realized_vol_24' in feat.columns else future_ret.rolling(vol_window).std()
    direction = apply_return_threshold(series_pred, ret_threshold)
    size = volatility_position_sizing(series_pred, realized_vol, target_risk=target_risk)
    strat_ret = (size.shift(1).fillna(0) * future_ret)
    cum_pnl = (1 + strat_ret).cumprod() - 1
    ann_factor = np.sqrt(252*24*12/(60/5))  # rough annualization for 5m bars
    summary = {
        'bars': int(len(strat_ret)),
        'mean_ret': float(strat_ret.mean()),
        'std_ret': float(strat_ret.std()),
        'sharpe': float((strat_ret.mean() / (strat_ret.std()+1e-12)) * ann_factor),
        'final_return': float(cum_pnl.iloc[-1])
    }
    print('Backtest summary:', summary)
    return {
        'summary': summary,
        'equity_curve': cum_pnl,
        'signals': pd.DataFrame({'pred': series_pred, 'size': size, 'direction': direction, 'future_ret': future_ret})
    }

if __name__ == '__main__':
    run_backtest_regression()
