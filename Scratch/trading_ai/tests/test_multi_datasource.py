import pandas as pd
from trading_ai.datasources import MultiYahooPriceProvider, merge_price_frames


def test_merge_price_frames_structure(monkeypatch):
    # Create fake frames to avoid network in test
    idx = pd.date_range('2023-01-01', periods=5, freq='D')
    frame_template = pd.DataFrame({
        'Open': [1,2,3,4,5],
        'High': [2,3,4,5,6],
        'Low': [0,1,2,3,4],
        'Close': [1.5,2.5,3.5,4.5,5.5],
        'Volume': [100,110,120,130,140]
    }, index=idx)

    def fake_fetch(self):
        return frame_template

    monkeypatch.setattr(MultiYahooPriceProvider, 'fetch', lambda self: {'AAA': fake_fetch(self), 'BBB': fake_fetch(self)})
    frames = MultiYahooPriceProvider(['AAA','BBB'],'2023-01-01','2023-01-06').fetch()
    merged = merge_price_frames(frames)
    assert 'Close_AAA' in merged.columns and 'Close_BBB' in merged.columns
    assert merged.shape[0] == 5
