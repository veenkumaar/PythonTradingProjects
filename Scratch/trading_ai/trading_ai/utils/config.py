from __future__ import annotations
from pathlib import Path
import yaml
from typing import Any, Dict


def load_yaml_config(path: str | Path) -> Dict[str, Any]:
    p = Path(path)
    with open(p) as f:
        return yaml.safe_load(f)
