from __future__ import annotations
import lightgbm as lgb
from pathlib import Path
import joblib
from sklearn.model_selection import train_test_split
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import roc_auc_score, accuracy_score, mean_squared_error

from .data_loader import load_ohlcv
from .config import HISTORICAL_CSV
from .features import build_feature_matrix, select_feature_columns
from .data_quality import apply_basic_cleaning
from .logging_utils import append_csv, mlflow_log

MODEL_PATH = Path('models')
MODEL_PATH.mkdir(exist_ok=True)


def train_lgbm_reg(csv_path: str | None = None, drop_iliquid=False):
    if csv_path is None:
        csv_path = str(HISTORICAL_CSV)
    raw = load_ohlcv(csv_path)
    raw = apply_basic_cleaning(raw, drop_iliquid=drop_iliquid)
    feat = build_feature_matrix(raw, classification=True)
    target_col = 'ret_1_future'
    feature_cols = select_feature_columns(feat, target_col)
    X = feat[feature_cols]
    y = feat[target_col]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, shuffle=False)
    dtrain = lgb.Dataset(X_train, label=y_train)
    dvalid = lgb.Dataset(X_test, label=y_test)

    params = {
        'objective': 'regression',
        'metric': 'rmse',
        'learning_rate': 0.05,
        'num_leaves': 64,
        'feature_fraction': 0.8,
        'bagging_fraction': 0.8,
        'bagging_freq': 5,
        'seed': 42,
        'verbose': -1
    }
    model = lgb.train(params, dtrain, valid_sets=[dvalid], num_boost_round=200, early_stopping_rounds=30, verbose_eval=False)
    preds = model.predict(X_test)
    rmse = mean_squared_error(y_test, preds) ** 0.5
    directional_acc = ((preds>0)==(y_test>0)).mean()
    print(f'LGBM Reg RMSE {rmse:.6f} DirectionalAcc {directional_acc:.4f}')
    out_path = MODEL_PATH / 'lgbm_reg.joblib'
    bundle = {'model': model, 'features': feature_cols, 'target': target_col, 'type': 'lgbm_reg'}
    joblib.dump(bundle, out_path)
    metrics = {'rmse':rmse,'directional_acc':directional_acc,'n_samples':len(feat)}
    append_csv(metrics)
    mlflow_log('lgbm_regression', params={'num_leaves':64,'lr':0.05}, metrics=metrics, artifacts={'model': str(out_path)})


def train_lgbm_classify(csv_path: str | None = None, drop_iliquid=False, horizon=1, threshold=0.0, calibrate: str | None = 'isotonic'):
    if csv_path is None:
        csv_path = str(HISTORICAL_CSV)
    raw = load_ohlcv(csv_path)
    raw = apply_basic_cleaning(raw, drop_iliquid=drop_iliquid)
    feat = build_feature_matrix(raw, classification=True)
    target_col = f'label_up_{horizon}'
    feature_cols = select_feature_columns(feat, target_col)
    X = feat[feature_cols]
    y = feat[target_col]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, shuffle=False, stratify=None)

    params = {
        'objective': 'binary',
        'metric': 'auc',
        'learning_rate': 0.05,
        'num_leaves': 64,
        'feature_fraction': 0.8,
        'bagging_fraction': 0.8,
        'bagging_freq': 5,
        'seed': 42,
        'verbose': -1
    }
    dtrain = lgb.Dataset(X_train, label=y_train)
    dvalid = lgb.Dataset(X_test, label=y_test)

    model = lgb.train(params, dtrain, valid_sets=[dvalid], num_boost_round=300, early_stopping_rounds=40, verbose_eval=False)
    # LightGBM outputs raw probs via sigmoid internally. We'll use predict for probabilities.
    prob_test = model.predict(X_test)
    auc = roc_auc_score(y_test, prob_test)
    preds = (prob_test > 0.5).astype(int)
    acc = accuracy_score(y_test, preds)
    print(f'LGBM Clf AUC {auc:.4f} Acc {acc:.4f}')

    calibrated = None
    if calibrate in ('isotonic','sigmoid'):
        base = lgb.LGBMClassifier()
        base._Booster = model  # type: ignore[attr-defined]
        base._le = None  # type: ignore
        calibrator = CalibratedClassifierCV(base, cv=3, method='isotonic' if calibrate=='isotonic' else 'sigmoid')
        calibrator.fit(X_train, y_train)
        calibrated = calibrator
        print('Applied probability calibration:', calibrate)
        calib_prob = calibrator.predict_proba(X_test)[:,1]
        calib_auc = roc_auc_score(y_test, calib_prob)
        print(f'Calibrated AUC {calib_auc:.4f}')

    bundle = {
        'model': model,
        'calibrator': calibrated,
        'features': feature_cols,
        'target': target_col,
        'threshold': threshold,
        'type': 'lgbm_clf'
    }
    out_path = MODEL_PATH / 'lgbm_clf.joblib'
    joblib.dump(bundle, out_path)
    metrics = {'auc':auc,'acc':acc,'n_samples':len(feat),'horizon':horizon}
    append_csv(metrics)
    mlflow_log('lgbm_classification', params={'num_leaves':64,'lr':0.05,'calibrate':calibrate}, metrics=metrics, artifacts={'model': str(out_path)})

if __name__ == '__main__':
    train_lgbm_reg()
    train_lgbm_classify()
