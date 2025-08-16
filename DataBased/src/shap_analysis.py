from __future__ import annotations
import joblib
import shap
import pandas as pd

from .data_loader import load_ohlcv
from .config import HISTORICAL_CSV
from .features import build_feature_matrix

MODEL_FILE = 'models/lgbm_clf.joblib'


def shap_summary(csv_path: str | None = None, max_rows=5000):
    if csv_path is None:
        csv_path = str(HISTORICAL_CSV)
    bundle = joblib.load(MODEL_FILE)
    model = bundle['model']
    feature_cols = bundle['features']
    raw = load_ohlcv(csv_path)
    feat = build_feature_matrix(raw, classification=True)
    X = feat[feature_cols]
    if len(X) > max_rows:
        X = X.tail(max_rows)
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)
    shap.summary_plot(shap_values, X, show=False)
    # Save to file
    import matplotlib.pyplot as plt
    plt.tight_layout()
    plt.savefig('models/shap_summary.png')
    print('Saved SHAP summary to models/shap_summary.png')

if __name__ == '__main__':
    shap_summary()
