import pandas as pd
from src.data_loader import load_ohlcv
from src.config import HISTORICAL_CSV
from src.features import build_feature_matrix, select_feature_columns


def test_feature_matrix_shapes():
    df = load_ohlcv(str(HISTORICAL_CSV))
    feat = build_feature_matrix(df, classification=True)
    assert 'ret_1_future' in feat.columns
    feature_cols = select_feature_columns(feat, 'ret_1_future')
    # ensure no future leakage columns
    assert all(not c.startswith('future_ret_') for c in feature_cols)
    assert all(c != 'timestamp' for c in feature_cols)


def test_no_nan_after_drop():
    df = load_ohlcv(str(HISTORICAL_CSV))
    feat = build_feature_matrix(df, classification=True)
    assert not feat.isna().any().any()
