from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.base import clone
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import TimeSeriesSplit, cross_val_score

from src.models.estimators import build_estimators
from src.models.evaluation_metrics import binary_classification_metrics
from src.models.persistence import save_artifact
from src.models.reporting import write_training_report
from src.models.train_test_val_split import (
    effective_time_series_cv_splits,
    sort_order_by_id,
    train_val_test_indices,
)


def positive_class_proba(estimator: Any, X: pd.DataFrame) -> NDArray[np.float64]:
    """Return predicted probability for class 1."""
    proba = estimator.predict_proba(X)
    classes = getattr(estimator, "classes_", None)

    if classes is None:
        return np.asarray(proba[:, 1], dtype=np.float64)

    class_index = int(np.where(np.asarray(classes) == 1)[0][0])
    return np.asarray(proba[:, class_index], dtype=np.float64)


def _load_training_data(
    x_path: Path,
    preprocessed_path: Path,
    applicant_id: str,
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Load features, target, and applicant IDs."""
    prep = pd.read_csv(preprocessed_path)
    X = pd.read_csv(x_path)

    if applicant_id not in prep.columns:
        raise ValueError(f"Missing `{applicant_id}` in {preprocessed_path}.")
    if "target" not in prep.columns:
        raise ValueError(f"Missing `target` in {preprocessed_path}.")
    if len(X) != len(prep):
        raise ValueError(f"X rows ({len(X)}) and preprocessed rows ({len(prep)}) must match.")

    return X, prep["target"].astype(int), prep[applicant_id]


def _evaluate_candidates(
    estimators: dict[str, Any],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    cv_folds: int,
) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, float]], int]:
    """Run train-only CV and validation evaluation for all candidate models."""
    ts_splits = effective_time_series_cv_splits(len(X_train), cv_folds)
    cv = TimeSeriesSplit(n_splits=ts_splits) if ts_splits >= 2 else None

    cv_summary: dict[str, dict[str, float]] = {}
    val_summary: dict[str, dict[str, float]] = {}

    for name, estimator in estimators.items():
        if cv is not None:
            scores = cross_val_score(
                clone(estimator),
                X_train,
                y_train,
                cv=cv,
                scoring="roc_auc",
                n_jobs=-1,
            )
            cv_summary[name] = {
                "cv_auc_roc_mean": float(np.mean(scores)),
                "cv_auc_roc_std": float(np.std(scores)),
            }
        else:
            cv_summary[name] = {
                "cv_auc_roc_mean": float("nan"),
                "cv_auc_roc_std": float("nan"),
            }

        fitted = clone(estimator)
        fitted.fit(X_train, y_train)
        val_scores = positive_class_proba(fitted, X_val)
        val_summary[name] = {
            "val_auc_roc": float(roc_auc_score(y_val.to_numpy(), val_scores)),
        }

    return cv_summary, val_summary, ts_splits


def run_training(
    x_path: Path,
    preprocessed_path: Path,
    artifacts_dir: Path,
    reports_dir: Path,
    test_size: float = 0.25,
    val_size: float = 0.15,
    random_state: int = 42,
    cv_folds: int = 5,
) -> dict[str, Any]:
    """Train candidate models, choose the best on validation ROC-AUC, refit, and save outputs."""
    if test_size <= 0 or val_size <= 0 or test_size + val_size >= 1:
        raise ValueError("Require test_size > 0, val_size > 0, and test_size + val_size < 1.")

    applicant_id = "unique_applicant_id"

    X, y, ids = _load_training_data(
        x_path=x_path,
        preprocessed_path=preprocessed_path,
        applicant_id=applicant_id,
    )

    order = sort_order_by_id(ids)
    X = X.iloc[order].reset_index(drop=True)
    y = y.iloc[order].reset_index(drop=True)

    train_idx, val_idx, test_idx = train_val_test_indices(len(X), test_size, val_size)

    X_train = X.iloc[train_idx].reset_index(drop=True)
    X_val = X.iloc[val_idx].reset_index(drop=True)
    X_test = X.iloc[test_idx].reset_index(drop=True)

    y_train = y.iloc[train_idx].reset_index(drop=True)
    y_val = y.iloc[val_idx].reset_index(drop=True)
    y_test = y.iloc[test_idx].reset_index(drop=True)

    y_train_np = y_train.to_numpy()
    n_pos = int((y_train_np == 1).sum())
    n_neg = int((y_train_np == 0).sum())
    scale_pos_weight = float(n_neg / n_pos) if n_pos > 0 else 1.0

    estimators = build_estimators(
        random_state=random_state,
        scale_pos_weight=scale_pos_weight,
    )

    cv_summary, val_summary, ts_splits = _evaluate_candidates(
        estimators=estimators,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        cv_folds=cv_folds,
    )

    best_name = max(val_summary, key=lambda name: val_summary[name]["val_auc_roc"])
    best_estimator = clone(estimators[best_name])

    X_fit = pd.concat([X_train, X_val], ignore_index=True)
    y_fit = pd.concat([y_train, y_val], ignore_index=True)
    best_estimator.fit(X_fit, y_fit)

    trainval_scores = positive_class_proba(best_estimator, X_fit)
    test_scores = positive_class_proba(best_estimator, X_test)

    trainval_metrics = binary_classification_metrics(y_fit.to_numpy(), trainval_scores)
    test_metrics = binary_classification_metrics(y_test.to_numpy(), test_scores)

    split_counts = {
        "train": int(len(X_train)),
        "validation": int(len(X_val)),
        "test": int(len(X_test)),
    }

    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_dir = artifacts_dir / f"run_{run_id}"

    metadata = {
        "run_id": run_id,
        "x_path": x_path.as_posix(),
        "preprocessed_path": preprocessed_path.as_posix(),
        "best_model": best_name,
        "split_policy": "numeric_id_ascending_blocks",
        "record_id_column": applicant_id,
        "test_size": test_size,
        "val_size": val_size,
        "random_state": random_state,
        "cv_folds": cv_folds,
        "time_series_cv_splits_effective": ts_splits,
        "split_counts": split_counts,
        "train_class_counts": {"negative": n_neg, "positive": n_pos},
        "scale_pos_weight_boosters": scale_pos_weight,
        "cv_summary": cv_summary,
        "val_summary": val_summary,
        "trainval_metrics": asdict(trainval_metrics),
        "test_metrics": asdict(test_metrics),
    }

    save_artifact(best_estimator, metadata, out_dir)

    total = split_counts["train"] + split_counts["validation"] + split_counts["test"]
    data_split_lines = [
        f"- **Data split (time order):** rows sorted by numeric `{applicant_id}` ascending; earliest → train, next → validation, latest → test.",
        f"- **Counts:** train **{split_counts['train']}** ({split_counts['train'] / total:.0%}), "
        f"validation **{split_counts['validation']}** ({split_counts['validation'] / total:.0%}), "
        f"test **{split_counts['test']}** ({split_counts['test'] / total:.0%}).",
    ]

    cv_title = (
        f"Cross-validation (TimeSeriesSplit, {ts_splits} forward-chaining folds on train)"
        if ts_splits >= 2
        else "Cross-validation (skipped — train too small for TimeSeriesSplit with ≥2 folds)"
    )

    report_path = write_training_report(
        reports_dir=reports_dir,
        run_id=run_id,
        best_model=best_name,
        split_counts=split_counts,
        cv_summary=cv_summary,
        val_summary=val_summary,
        test_metrics=test_metrics,
        artifact_dir=out_dir,
        data_split_lines=data_split_lines,
        cv_section_title=cv_title,
    )

    return {
        "run_id": run_id,
        "artifact_dir": out_dir,
        "report_path": report_path,
        "best_model": best_name,
        "metadata": metadata,
    }
