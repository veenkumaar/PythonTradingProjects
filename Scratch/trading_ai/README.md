# Trading AI Foundation

An extensible Python framework to research, prototype, and backtest algorithmic trading strategies. Start simple (baseline signals, ML classification) and grow toward advanced modeling (RL, multi-factor, portfolio optimization, execution) without rewriting core plumbing.

## Guiding Principles

- Modularity: independent layers (data -> features -> models -> signals -> backtest -> evaluation -> live)
- Reproducibility: deterministic pipelines, config-driven
- Extensibility: add new data sources, indicators, models via clear interfaces
- Safety: risk / position sizing abstractions, realistic cost modeling

## Package Layout

```
trading_ai/
  trading_ai/
    datasources/      # Raw market data ingestion
    features/         # Feature engineering & indicators
    models/           # ML models & wrappers
    backtest/         # Portfolio & execution simulation
    evaluation/       # Metrics & reports
    utils/            # Shared helpers (config, logging)
  scripts/            # Example runnable scripts
  data/               # Local cached data
```

## Quick Start

Install editable with dev extras:

```
pip install -e .[dev]
```

Fetch sample data, build features, train a baseline model, and run a backtest:

```
python scripts/run_pipeline.py --symbol AAPL --start 2022-01-01 --end 2024-01-01
```

### Multi-Symbol Example

```bash
python -c "from trading_ai.datasources import MultiYahooPriceProvider, merge_price_frames; frames=MultiYahooPriceProvider(['AAPL','MSFT'],'2023-01-01','2024-01-01').fetch(); merged=merge_price_frames(frames); print(merged.head())"
```

### Load From Local CSV

Expect columns: Date, Open, High, Low, Close, Volume (case-insensitive).

```python
from pathlib import Path
from trading_ai.datasources import CSVPriceLoader
df = CSVPriceLoader(Path('data/my_symbol.csv'), symbol='MYSYM').fetch()
```

### Crypto (Binance) Example

Install python-binance (already in dev extras):

```bash
pip install python-binance
```

Fetch spot klines:

```python
from trading_ai.datasources import BinancePriceProvider
btc = BinancePriceProvider('BTCUSDT', interval='1h', limit=500).fetch()
```

## Roadmap (Incremental Complexity)

1. Baseline: technical indicators + simple classifier (done)
2. Position sizing & risk metrics (basic in place)
3. Walk-forward / cross-validation
4. Feature stores & factor libraries
5. Portfolio optimization (mean-variance / risk parity)
6. Regime detection & meta-labeling
7. Reinforcement learning agents
8. Live trading adapters (paper then real broker APIs)

## Disclaimer

Educational framework. Not financial advice. Use at your own risk.
