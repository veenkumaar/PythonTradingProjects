from __future__ import annotations
import csv
from pathlib import Path
from datetime import datetime
from typing import Dict, Any
import mlflow

LOG_DIR = Path('logs')
LOG_DIR.mkdir(exist_ok=True)
CSV_FILE = LOG_DIR / 'training_metrics.csv'


def append_csv(metrics: Dict[str, Any]):
    write_header = not CSV_FILE.exists()
    with CSV_FILE.open('a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=sorted(metrics.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(metrics)


def mlflow_log(run_name: str, params: Dict[str, Any], metrics: Dict[str, Any], artifacts: Dict[str, str] | None = None, tags: Dict[str,str] | None = None):
    mlflow.set_tracking_uri('file:' + str((LOG_DIR / 'mlruns').resolve()))
    with mlflow.start_run(run_name=run_name):
        if tags:
            for k,v in tags.items():
                mlflow.set_tag(k,v)
            
        for k,v in params.items():
            mlflow.log_param(k,v)
        for k,v in metrics.items():
            if isinstance(v,(int,float)):
                mlflow.log_metric(k,float(v))
        if artifacts:
            for name, path in artifacts.items():
                p = Path(path)
                if p.is_file():
                    mlflow.log_artifact(str(p), artifact_path=name)
        mlflow.set_tag('timestamp', datetime.utcnow().isoformat())
