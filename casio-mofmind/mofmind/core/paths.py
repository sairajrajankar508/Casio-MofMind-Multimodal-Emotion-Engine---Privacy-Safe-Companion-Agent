"""Repository paths and YAML config loading."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(os.environ.get("MOFMIND_ROOT", Path(__file__).resolve().parents[2]))
CONFIGS = ROOT / "configs"
RAW = ROOT / "data" / "raw"
STORE = ROOT / "data" / "store"
MANUALS = ROOT / "data" / "manuals" / "moflin_care_manuals.json"
ARTIFACTS = ROOT / "artifacts"
MODELS = ARTIFACTS / "models" / "v1"
INDEX = ARTIFACTS / "index"
ENROLMENT = ARTIFACTS / "enrolment"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"


def load_config(name: str) -> dict[str, Any]:
    """Load ``configs/<name>.yaml``."""
    with (CONFIGS / f"{name}.yaml").open(encoding="utf-8") as fh:
        data: dict[str, Any] = yaml.safe_load(fh)
    return data
