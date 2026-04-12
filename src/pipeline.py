"""End-to-end training pipeline: preprocess, feature engineering, model training."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.feature_engineering import MODEL_FEATURE_COLUMNS, build_engineered_features
from src.models.training import run_training
from src.preprocessing import preprocess_dataframe


def run_pipeline(
    raw_path: Path,
    preprocessed_path: Path,
    model_features_path: Path,
    *,
    winsor_p_low: float = 0.01,
    winsor_p_high: float = 0.99,
    write_engineered: bool = False,
    artifacts_dir: Path = Path("artifacts"),
    reports_dir: Path = Path("reports"),
    test_size: float = 0.25,
    val_size: float = 0.15,
    random_state: int = 42,
    cv_folds: int = 5,
) -> dict[str, Any]:
    """
    Execute preprocessing, feature engineering, and training in order.
    Returns paths and the training result dict from ``run_training``.
    """
    if not raw_path.is_file():
        raise FileNotFoundError(f"Raw data file not found: {raw_path.resolve()}")

    df_raw = pd.read_csv(raw_path)
    preprocessed_df = preprocess_dataframe(
        df_raw,
        preprocessed_path,
        winsor_p_low=winsor_p_low,
        winsor_p_high=winsor_p_high,
    )

    X = preprocessed_df.drop(
        columns=[c for c in ("unique_applicant_id", "target") if c in preprocessed_df.columns]
    )
    X_eng = build_engineered_features(X)
    X_model = X_eng.loc[:, list(MODEL_FEATURE_COLUMNS)].copy()

    model_features_path.parent.mkdir(parents=True, exist_ok=True)
    X_model.to_csv(model_features_path, index=False)

    if write_engineered:
        eng_path = model_features_path.parent / "model_features_engineered.csv"
        X_eng.to_csv(eng_path, index=False)

    training = run_training(
        x_path=model_features_path,
        preprocessed_path=preprocessed_path,
        artifacts_dir=artifacts_dir,
        reports_dir=reports_dir,
        test_size=test_size,
        val_size=val_size,
        random_state=random_state,
        cv_folds=cv_folds,
    )

    return {
        "preprocessed": preprocessed_path,
        "model_features": model_features_path,
        "training": training,
    }
