from __future__ import annotations
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score, mean_squared_error
from sklearn.base import clone
from typing import List, Dict


def walk_forward_timeseries(df: pd.DataFrame, feature_cols: List[str], target_col: str, model, 
                            n_splits: int = 5, min_train: int = 2000, test_size: int = 1000,
                            classification: bool = False) -> Dict:
    """Simple expanding window walk-forward evaluation.
    Returns dict with per-split metrics and predictions.
    """
    metrics = []
    preds_all = []
    n = len(df)
    start = min_train
    for split in range(n_splits):
        train_end = start + split * test_size
        test_end = train_end + test_size
        if test_end > n - 1:
            break
        train_idx = slice(0, train_end)
        test_idx = slice(train_end, test_end)
        X_train = df.iloc[train_idx][feature_cols]
        y_train = df.iloc[train_idx][target_col]
        X_test = df.iloc[test_idx][feature_cols]
        y_test = df.iloc[test_idx][target_col]
        m = clone(model)
        m.fit(X_train, y_train)
        if classification:
            prob = m.predict_proba(X_test)[:,1]
            pred_label = (prob > 0.5).astype(int)
            acc = accuracy_score(y_test, pred_label)
            try:
                auc = roc_auc_score(y_test, prob)
            except ValueError:
                auc = float('nan')
            metrics.append({'split': split, 'acc': acc, 'auc': auc})
            preds_all.append(pd.DataFrame({'prob': prob, 'true': y_test.values}, index=y_test.index))
        else:
            pred = m.predict(X_test)
            rmse = mean_squared_error(y_test, pred) ** 0.5
            metrics.append({'split': split, 'rmse': rmse})
            preds_all.append(pd.DataFrame({'pred': pred, 'true': y_test.values}, index=y_test.index))
    return {'metrics': metrics, 'preds': pd.concat(preds_all) if preds_all else pd.DataFrame()}


def purged_kfold_indices(df: pd.DataFrame, n_splits: int = 5, purge: int = 5, embargo: int = 0):
    """Generate purged K-fold indices to reduce leakage in overlapping labels.
    purge: number of samples to drop before and after each test segment from train.
    embargo: additional samples to skip after test segment.
    """
    n = len(df)
    fold_size = n // n_splits
    for k in range(n_splits):
        test_start = k * fold_size
        test_end = test_start + fold_size
        test_idx = range(test_start, min(test_end, n))
        train_mask = np.ones(n, dtype=bool)
        # purge before and after
        purge_start = max(0, test_start - purge)
        purge_end = min(n, test_end + purge + embargo)
        train_mask[purge_start:purge_end] = False
        train_idx = np.where(train_mask)[0]
        yield train_idx, test_idx
