from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    recall_score,
    roc_auc_score,
)


@dataclass(frozen=True)
class BinaryMetrics:
    auc_roc: float
    pr_auc: float
    brier: float
    ks: float
    recall: float


def ks_statistic(
    y_true: NDArray[np.number[Any]], y_score: NDArray[np.number[Any]]
) -> float:
    """
    Kolmogorov–Smirnov statistic: maximum absolute gap between cumulative
    distributions of scores for positives (y=1) and negatives (y=0), after
    sorting by predicted score.
    """
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)

    order = np.argsort(y_score)
    y_true = y_true[order]

    pos = y_true == 1
    neg = y_true == 0

    cum_pos = np.cumsum(pos) / max(pos.sum(), 1)
    cum_neg = np.cumsum(neg) / max(neg.sum(), 1)

    return float(np.max(np.abs(cum_pos - cum_neg)))


def binary_classification_metrics(
    y_true: NDArray[np.number[Any]],
    y_score: NDArray[np.number[Any]],
    *,
    classification_threshold: float = 0.5,
) -> BinaryMetrics:

    """
    Binary classification metrics for probability predictions.

    - AUC / PR-AUC: ranking quality
    - Brier: calibration
    - KS: class separation
    - Recall: positives detected at threshold
    """

    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score).astype(float)
    y_pred = (y_score >= classification_threshold).astype(int)

    return BinaryMetrics(
        auc_roc=float(roc_auc_score(y_true, y_score)),
        pr_auc=float(average_precision_score(y_true, y_score)),
        brier=float(brier_score_loss(y_true, y_score)),
        ks=ks_statistic(y_true, y_score),
        recall=float(recall_score(y_true, y_pred, zero_division=0)),
    )
