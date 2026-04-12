from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import NDArray


def sort_order_by_id(ids: pd.Series) -> np.ndarray:
    return np.argsort(ids.to_numpy())


def train_val_test_sizes(
    n: int, test_size: float = 0.25, val_size: float = 0.15
) -> tuple[int, int, int]:

    n_test = int(n * test_size)
    n_val = int(n * val_size)
    n_train = n - n_test - n_val
    return n_train, n_val, n_test


def train_val_test_indices(
    n: int, test_size: float = 0.25, val_size: float = 0.15
) -> tuple[NDArray[np.int_], NDArray[np.int_], NDArray[np.int_]]:

    n_train, n_val, n_test = train_val_test_sizes(n, test_size, val_size)
    train_idx = np.arange(n_train, dtype=np.int64)
    val_idx = np.arange(n_train, n_train + n_val, dtype=np.int64)
    test_idx = np.arange(n_train + n_val, n, dtype=np.int64)
    assert len(test_idx) == n_test
    return train_idx, val_idx, test_idx


def effective_time_series_cv_splits(n_train: int, requested: int) -> int:

    if n_train < 3:
        return 0

    max_splits = n_train - 1
    splits = min(requested, max_splits)

    return splits if splits >= 2 else 0
