from __future__ import annotations
import hashlib
import json
import pickle
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict

import pandas as pd


def hash_feature_config(config: Dict[str, Any]) -> str:
    raw = json.dumps(config, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()[:12]


@dataclass
class ArtifactStore:
    root: Path = Path("artifacts")

    def __post_init__(self):
        self.root.mkdir(parents=True, exist_ok=True)

    def save_model(self, model, feature_config: Dict[str, Any], metadata: Dict[str, Any]) -> Path:
        feature_hash = hash_feature_config(feature_config)
        run_dir = self.root / feature_hash
        run_dir.mkdir(parents=True, exist_ok=True)
        # Save model
        with open(run_dir / "model.pkl", "wb") as f:
            pickle.dump(model, f)
        # Save metadata
        meta = {"feature_hash": feature_hash, **metadata, "feature_config": feature_config}
        with open(run_dir / "meta.json", "w") as f:
            json.dump(meta, f, indent=2, sort_keys=True)
        return run_dir

    def load_model(self, feature_hash: str):
        run_dir = self.root / feature_hash
        with open(run_dir / "model.pkl", "rb") as f:
            return pickle.load(f)

    def list_runs(self) -> pd.DataFrame:
        rows = []
        for d in self.root.glob("*"):
            if not d.is_dir():
                continue
            meta_file = d / "meta.json"
            if meta_file.exists():
                with open(meta_file) as f:
                    meta = json.load(f)
                rows.append(meta)
        return pd.DataFrame(rows)
