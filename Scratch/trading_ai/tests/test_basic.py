from trading_ai.features import compute_technical_indicators
import pandas as pd


def test_indicators_basic():
    data = pd.DataFrame({
        'Close': [100 + i for i in range(60)],
        'High': [101 + i for i in range(60)],
        'Low': [99 + i for i in range(60)],
        'Open': [100 + i for i in range(60)],
        'Volume': [1_000_000 for _ in range(60)],
    })
    data.index = pd.date_range('2022-01-01', periods=60, freq='D')
    feats = compute_technical_indicators(data)
    assert not feats.empty
    assert 'rsi_14' in feats.columns
