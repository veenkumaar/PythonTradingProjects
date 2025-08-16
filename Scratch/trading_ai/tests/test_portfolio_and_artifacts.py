from trading_ai.portfolio import combine_signal_frames, equal_weight_allocator
from trading_ai.persistence import ArtifactStore
import pandas as pd
import tempfile


def test_portfolio_allocation_and_artifacts(tmp_path):
    idx = pd.date_range('2024-01-01', periods=5, freq='D')
    s1 = pd.DataFrame({'signal':[1,0,1,1,0]}, index=idx)
    s2 = pd.DataFrame({'signal':[0,1,1,0,1]}, index=idx)
    combined = combine_signal_frames({'strat1': s1, 'strat2': s2})
    weights = equal_weight_allocator(combined)
    assert abs(weights.sum(axis=1).replace(0,1).max()) <= 1.0

    store = ArtifactStore(root=tmp_path / 'arts')
    dummy_model = object()
    run_dir = store.save_model(dummy_model, {'a':1}, {'meta':'x'})
    assert run_dir.exists()
    runs = store.list_runs()
    assert not runs.empty
