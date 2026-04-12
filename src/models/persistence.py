from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import joblib


def save_artifact(model: Any, metadata: dict[str, Any], directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    model_path = directory / "model.joblib"
    meta_path = directory / "metadata.json"
    joblib.dump(model, model_path)
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    root = directory.parent
    shutil.copy2(model_path, root / "model.joblib")
    shutil.copy2(meta_path, root / "metadata.json")


def load_model(path: Path) -> Any:
    return joblib.load(path)
