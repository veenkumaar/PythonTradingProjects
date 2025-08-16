# XAUUSD 5‑Minute ML Trading Research Sandbox

This repository is a self‑contained sandbox for researching short‑term predictive signals on Gold (XAUUSD) 5‑minute OHLCV data.

Goal (Phase 1): Build feature set, train baseline models (regression + classification), evaluate, and backtest simple threshold / volatility‑scaled signals.

Future (Phase 2): Stream live data (MetaTrader) and deploy the inference + signal engine.

## 1. Repository Structure (High‑Level Map)

```
requirements.txt
src/
  data_loader.py
  data_quality.py
  features.py
  lightgbm_models.py
  shap_analysis.py
  signals.py
  cache.py
  logging_utils.py
  backtest.py
  validation.py
  train.py (regression next return)
  train_classify.py (direction classification)
  infer.py (regression inference)
  infer_classify.py (direction inference)
data/
  XAUUSD5.csv
models/
```

## 2. Quick Start

1. (Optional) Create & activate a virtual environment (recommended).
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Verify data file exists at `data/XAUUSD5.csv` (tab‑separated: timestamp, open, high, low, close, volume).
4. Train a regression model (predict next 5m percent return):

```bash
python -m src.train
```

5. Train a direction (classification) model:

```bash
python -m src.train_classify
```

6. Run inference (most recent bar):

```bash
python -m src.infer            # regression output
python -m src.infer_classify   # probability of up move
```

7. (Optional) Train LightGBM models:

```bash
python -m src.lightgbm_models
```

8. (Optional) Generate SHAP summary for LightGBM classifier:

```bash
python -m src.shap_analysis
```

9. Run a simple regression backtest:

```bash
python -m src.backtest
```

Artifacts:

- Models saved to `models/`.
- Metrics logged to `logs/training_metrics.csv` and MLflow runs to `logs/mlruns/`.

## 3. What Each Major Module Does

| Module                           | Purpose                                                           |
| -------------------------------- | ----------------------------------------------------------------- |
| `data_loader.py`                 | Load tab‑separated OHLCV file and parse timestamps.               |
| `data_quality.py`                | Gap detection, hourly summaries, illiquid hour filtering.         |
| `features.py`                    | All feature engineering + label creation.                         |
| `train.py`                       | RandomForest regression (next return).                            |
| `train_classify.py`              | RandomForest direction classifier.                                |
| `lightgbm_models.py`             | LightGBM reg + classifier + optional probability calibration.     |
| `infer.py` / `infer_classify.py` | One‑off latest bar inference.                                     |
| `signals.py`                     | Threshold + volatility‑scaled position sizing helpers.            |
| `backtest.py`                    | Simple regression strategy backtest (pnl & Sharpe approximation). |
| `validation.py`                  | Walk‑forward and purged K‑fold utilities.                         |
| `shap_analysis.py`               | SHAP feature importance plot for LightGBM classifier.             |
| `cache.py`                       | Parquet feature cache builder.                                    |
| `logging_utils.py`               | CSV + MLflow logging wrappers.                                    |
| `tests/`                         | Basic feature integrity tests.                                    |

## 4. Data Format

Expected `data/XAUUSD5.csv` rows (tab separated):

```
timestamp    open    high    low    close   volume
2024-03-19 19:55    ...
```

Timezone: assumed UTC (adjust if needed before feature generation).

## 5. Targets & Labels

- Regression target: `ret_1_future` = (close[t+1]/close[t] - 1)
- Future return horizons (1,3,6,12 bars) created only for label generation; excluded from model features to avoid leakage.
- Classification labels: `label_up_h` = 1 if `future_ret_h` > threshold (default 0.0 or small positive to filter noise).

## 6. Features (Selected Categories)

- Price dynamics: lagged returns, rolling means/std, Bollinger z‑score, EMA gaps.
- Volatility: ATR(14), realized volatility windows (6/12/24).
- Momentum/Oscillator: RSI(14), skew/kurtosis windows.
- Volume: raw volume, delta, relative volume ratios.
- Session context: London / New York flags + minutes since session open.
- Price position: normalized location within rolling min/max windows.

## 7. Logging & Experiment Tracking

CSV metrics: `logs/training_metrics.csv`
MLflow tracking URI: `file:logs/mlruns` (local filesystem)
Logged items: basic metrics (rmse, acc, auc, etc.), model artifact.

To view MLflow UI locally:

```bash
mlflow ui --backend-store-uri logs/mlruns
```

Then open: http://127.0.0.1:5000

## 8. Backtesting (Prototype)

`backtest.py` currently:

- Uses regression model predictions for next return.
- Applies absolute return threshold to decide direction (long / short / flat).
- Scales position size by predicted return / realized volatility \* target risk.
- Computes cumulative PnL (no costs, slippage, or spread). Treat results as exploratory only.

Extend ideas:

- Add transaction cost assumptions.
- Optimize threshold vs. Sharpe or expected value.
- Incorporate classification probability into expected value weighting.

## 9. Avoiding Data Leakage

- Feature selection excludes: `future_ret_*`, `label_up_*`, timestamp, and target column.
- Purged K‑fold (`validation.py`) helps when horizon overlap might leak info.

## 10. Typical Research Loop

1. Cache features (optional): `python -m src.cache`
2. Train baseline (RF or LightGBM).
3. Evaluate / log metrics (CSV & MLflow updated automatically).
4. Generate SHAP plot to inspect top features.
5. Adjust feature set / thresholds / model params.
6. Run backtest to see directional utility.
7. Iterate; introduce walk‑forward evaluation for robustness.

## 11. Troubleshooting

| Issue                              | Likely Cause                                   | Fix                                              |
| ---------------------------------- | ---------------------------------------------- | ------------------------------------------------ |
| All metrics ~random                | Features not predictive yet                    | Add domain features, filter sessions, tune model |
| Perfect (too good) accuracy        | Leakage (future\_\* columns accidentally used) | Ensure `select_feature_columns` is applied       |
| mlflow exception about metric type | Non‑numeric metric logged                      | Ensure metrics dict has only floats/ints         |
| SHAP very slow                     | Too many rows                                  | Reduce `max_rows` in `shap_summary`              |
| Backtest equity unrealistic        | No costs modeled                               | Add spread/slippage penalty                      |

## 12. Roadmap (Next Enhancements)

1. Threshold optimizer (grid search vs. Sharpe / PnL).
2. Walk‑forward automation script + report generation.
3. Cost & slippage modeling.
4. Probability calibration diagnostics (reliability curves / Brier score).
5. Feature pruning pipeline (auto‑drop low SHAP importance).
6. MetaTrader live bridge.

## 13. Glossary

- ATR: Average True Range (volatility proxy).
- Realized Vol: sqrt of summed squared returns over a window.
- Sharpe (approx here): mean(strategy_return)/std(strategy_return) annualized.
- Leakage: Using information in training that wouldn’t be known live.
- Threshold: Minimum absolute predicted return to open a position.

## 14. Disclaimer

This code is for research and educational purposes only. Past simulated results do not guarantee future performance. Always account for costs and risk management before considering live trading.

---

Happy experimenting! Feel free to open issues or extend modules for your own research.

## 15. (Preview) Live / MetaTrader Integration

Python service (`live_service.py`): FastAPI endpoint providing current signal.

Run service:

```bash
uvicorn src.live_service:app --host 0.0.0.0 --port 8000 --reload
```

Endpoint summary:

- POST /signal { "threshold":0.0002, "target_risk":0.25, "recent_only":true }
  -> { pred_return, direction, size, confidence, timestamp }
- GET /health -> { status: ok }

MetaTrader 5 EA (concept):

1. On every new 5m bar: collect last N bars (e.g., 500) into an in‑memory array.
2. Export to CSV overwriting `live/latest_bars.csv` (columns: timestamp,open,high,low,close,volume) OR perform HTTP POST to /signal.
3. If using file drop: Python service reads updated file and produces signal (direction & size) on next request.
4. EA ingests response; if direction changes or size materially updates, adjust/open/close position.

Safety / Resilience:

- Heartbeat: poll /health each minute; if fails > X times, flatten positions.
- Fallback: if no new bar detected for >15m, do not open new trades.
- Latency: feature rebuild + inference designed to be << 200ms for 5m frequency; optimize later by incremental feature update.
- Logging: extend `logging_utils.py` to append live latency + decision metadata.

Incremental Update Idea (future): maintain rolling feature state and only append last bar to avoid recomputing full matrix; persist tail window to `live/feature_cache.parquet`.

Note: The MetaTrader5 Python package may not install under your current Python build (as seen if installation fails). In that case, either:

1. Run Python 3.10/3.11 environment specifically for live bridge, or
2. Use EA file drop + FastAPI approach (no direct MT5 Python API needed).

## 16. Continuous Live Loop (`main.py` / `main_live.py`)

Two options for continuous, interval‑based signal generation:

1. Simple wrapper: `python main.py`
2. Direct module: `python -m src.main_live`

These commands will:

- Load historical file `data/XAUUSD5.csv`
- Train a model if `models/rf_next_return.joblib` is missing
- Watch (if present) `live/latest_bars.csv` for newly appended bars (must include columns: timestamp,open,high,low,close,volume)
- Rebuild features each loop and emit a signal with predicted next 5m return, direction, size, and confidence
- (Optional) Retrain automatically when new live data arrives if `--retrain-on-new` flag supplied

### Basic Usage

```bash
python main.py
```

### Common Flags

```bash
python main.py \
  --interval 5 \
  --threshold 0.0002 \
  --target-risk 0.25 \
  --retrain-on-new \
  --drop-illiquid
```

### All Arguments

| Flag               | Default                        | Description                                       |
| ------------------ | ------------------------------ | ------------------------------------------------- |
| `--historical`     | `data/XAUUSD5.csv`             | Path to base historical dataset                   |
| `--live`           | `live/latest_bars.csv`         | Live updating CSV path (optional)                 |
| `--model`          | `models/rf_next_return.joblib` | Saved model bundle path                           |
| `--interval`       | `5.0`                          | Sleep seconds between loops                       |
| `--threshold`      | `0.0002`                       | Absolute predicted return threshold for direction |
| `--target-risk`    | `0.25`                         | Scaling factor for position size                  |
| `--retrain-on-new` | off                            | Retrain model whenever new bars detected          |
| `--drop-illiquid`  | off                            | Filter illiquid hours during training             |
| `--max-loops`      | `0`                            | Limit loop iterations (0 = infinite)              |

Loop output example:

```
[2025-08-16T12:00:05Z] Signal 2025-08-16 11:55:00 pred=0.000184 dir=LONG size=0.231 conf=0.63 action=buy
```

Create the `live/latest_bars.csv` file from your data feed (e.g., an EA) and ensure each new completed 5‑minute bar replaces or appends the file with an updated modification time so the loop ingests it.

Tip: Use `--max-loops 100` for a bounded dry run.
