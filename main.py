from __future__ import annotations

from src.paths import (
    DEFAULT_MODEL_FEATURES_CSV,
    DEFAULT_PREPROCESSED_CSV,
    DEFAULT_RAW_CSV,
)
from src.pipeline import run_pipeline


def main() -> int:
    run_pipeline(
        raw_path=DEFAULT_RAW_CSV,
        preprocessed_path=DEFAULT_PREPROCESSED_CSV,
        model_features_path=DEFAULT_MODEL_FEATURES_CSV,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
