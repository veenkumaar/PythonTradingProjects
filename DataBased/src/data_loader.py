import pandas as pd
from pathlib import Path
from .config import HISTORICAL_CSV

def load_ohlcv(csv_path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path, sep='\t', header=None, names=['timestamp','open','high','low','close','volume'])
    # parse timestamp
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df = df.sort_values('timestamp').reset_index(drop=True)
    return df

if __name__ == '__main__':
    import sys
    p = sys.argv[1] if len(sys.argv) > 1 else str(HISTORICAL_CSV)
    print(load_ohlcv(p).head())
