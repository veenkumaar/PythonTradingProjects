from pathlib import Path
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report
from sklearn.ensemble import RandomForestClassifier

from .data_loader import load_ohlcv
from .config import HISTORICAL_CSV
from .features import build_feature_matrix, select_feature_columns
from .logging_utils import append_csv, mlflow_log
from .data_quality import apply_basic_cleaning

MODEL_PATH = Path('models')
MODEL_PATH.mkdir(exist_ok=True)

TARGET_HORIZON = 1  # predict next bar direction
THRESHOLD = 0.0001  # minimal return to consider 'up' (0.01%)


def train_classification(csv_path: str | None = None, drop_iliquid=False):
    if csv_path is None:
        csv_path = str(HISTORICAL_CSV)
    raw = load_ohlcv(csv_path)
    raw = apply_basic_cleaning(raw, drop_iliquid=drop_iliquid)
    feat = build_feature_matrix(raw, classification=True)

    target_col = f'label_up_{TARGET_HORIZON}'
    feature_cols = select_feature_columns(feat, target_col)
    X = feat[feature_cols]
    y = feat[target_col]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, shuffle=False)

    model = RandomForestClassifier(n_estimators=400, max_depth=10, n_jobs=-1, class_weight='balanced_subsample', random_state=42)
    model.fit(X_train, y_train)

    prob_test = model.predict_proba(X_test)[:,1]
    preds = (prob_test > 0.5).astype(int)

    acc = accuracy_score(y_test, preds)
    try:
        auc = roc_auc_score(y_test, prob_test)
    except ValueError:
        auc = float('nan')

    print(f'Acc: {acc:.4f} AUC: {auc:.4f}')
    print(classification_report(y_test, preds, digits=3))

    bundle = {
        'model': model,
        'features': feature_cols,
        'target_horizon': TARGET_HORIZON,
        'threshold': THRESHOLD,
    }
    out_path = MODEL_PATH / 'rf_direction_h1.joblib'
    joblib.dump(bundle, out_path)
    print('Saved classification model to', out_path)
    metrics = {
        'acc': acc,
        'auc': auc,
        'n_samples': len(feat),
        'horizon': TARGET_HORIZON,
    }
    append_csv(metrics)
    mlflow_log('rf_classification', params={'n_estimators':400,'max_depth':10}, metrics=metrics, artifacts={'model': str(out_path)})

if __name__ == '__main__':
    train_classification()
