import pandas as pd
from trading_ai.features import compute_technical_indicators
from trading_ai.models import BaselineClassifier, optimize_probability_threshold


def test_feature_engineering_and_threshold():
    # synthetic upward drift
    idx = pd.date_range('2023-01-01', periods=150, freq='D')
    base = 100 + (pd.Series(range(150))*0.1).values
    df = pd.DataFrame({
        'Close': base + 0.5,
        'Open': base,
        'High': base + 1,
        'Low': base - 1,
        'Volume': 1_000_000
    }, index=idx)
    feats = compute_technical_indicators(df)
    model = BaselineClassifier()
    report = model.train(feats, calibrate=False, optimize_threshold=True)
    assert 'threshold' in report
    assert 0.3 <= report['threshold'] <= 0.7
