#!/usr/bin/env python
from __future__ import annotations
import argparse
from trading_ai.datasources import YahooPriceProvider
from trading_ai.features import compute_technical_indicators
from trading_ai.models import BaselineClassifier
from trading_ai.persistence import ArtifactStore
from trading_ai.utils import load_yaml_config
from pathlib import Path
from trading_ai.backtest import simple_backtest
from trading_ai.evaluation import performance_metrics
from trading_ai.utils import get_logger


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbol", default="AAPL")
    parser.add_argument("--start", default="2022-01-01")
    parser.add_argument("--end", default="2024-01-01")
    args = parser.parse_args()

    log = get_logger()
    log.info(f"Fetching data for {args.symbol}")
    data = YahooPriceProvider(args.symbol, args.start, args.end, force_refresh=True).fetch()

    log.info("Computing features")
    feat_df = compute_technical_indicators(data)

    log.info("Loading config & training baseline model")
    cfg_path = Path(__file__).resolve().parents[1] / "trading_ai" / "config.yaml"
    config = load_yaml_config(cfg_path)
    model = BaselineClassifier(random_state=config["model"]["random_state"])
    report = model.train(feat_df, calibrate=config["model"]["calibrate"], optimize_threshold=config["model"]["optimize_threshold"])
    log.info(f"Classification report (precision Up class): {report['1']['precision']:.3f}")
    if "feature_importance_model" in report:
        top = sorted(report["feature_importance_model"].items(), key=lambda x: x[1], reverse=True)[:5]
        log.info(f"Top model features: {top}")

    log.info("Generating signals & backtesting")
    signals = model.predict_signals(feat_df)
    bt = simple_backtest(feat_df, signals)
    metrics = performance_metrics(bt)
    log.info(f"Performance: {metrics}")

    print("Final Equity:", bt['cum_equity'].iloc[-1])

    # Persist artifacts
    store = ArtifactStore()
    feature_config = {"features": config.get("features", {})}
    meta = {"symbol": args.symbol, "start": args.start, "end": args.end, "metrics": metrics}
    run_dir = store.save_model(model.model, feature_config, meta)
    log.info(f"Saved artifacts to {run_dir}")


if __name__ == "__main__":
    main()
