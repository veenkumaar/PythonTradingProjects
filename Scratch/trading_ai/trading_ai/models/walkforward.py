from __future__ import annotations

from dataclasses import dataclass
import pandas as pd
import numpy as np
from typing import Iterator, List, Tuple
from sklearn.base import BaseEstimator
from sklearn.metrics import roc_auc_score
from sklearn.calibration import CalibratedClassifierCV


def walk_forward_splits(index: pd.Index, n_splits: int = 5, min_train: int = 100) -> Iterator[Tuple[pd.Index, pd.Index]]:
    """Generate expanding window walk-forward splits.
    Splits are time-ordered; test folds are contiguous.
    """
    n = len(index)
    fold_sizes = np.linspace(min_train, n - (n // (n_splits + 1)), n_splits, dtype=int)
    prev_end = 0
    for train_end in fold_sizes:
        test_start = train_end
        test_end = min(train_end + (n - train_end) // (n_splits), n)
        if test_end <= test_start:
            break
        train_idx = index[:train_end]
        test_idx = index[test_start:test_end]
        yield train_idx, test_idx
        prev_end = test_end


def calibrate_model(model: BaseEstimator, X_train, y_train, method: str = "isotonic") -> BaseEstimator:
    """Return calibrated model wrapper (in-place fit)."""
    calib = CalibratedClassifierCV(model, method=method, cv=3)
    calib.fit(X_train, y_train)
    return calib


def optimize_probability_threshold(y_true, y_prob, metric="f1") -> float:
    from sklearn.metrics import f1_score, precision_recall_curve
    if metric == "f1":
        thresholds = np.linspace(0.3, 0.7, 81)
        best_t, best_score = 0.5, -1
        for t in thresholds:
            preds = (y_prob >= t).astype(int)
            score = f1_score(y_true, preds)
            if score > best_score:
                best_score, best_t = score, t
        return float(best_t)
    elif metric == "youden":
        from sklearn.metrics import roc_curve
        fpr, tpr, thr = roc_curve(y_true, y_prob)
        j = tpr - fpr
        return float(thr[j.argmax()])
    else:
        raise ValueError("Unsupported metric")
