from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.preprocessing.constants import NUMERIC_COLUMNS
from src.preprocessing.utils import (
    convert_columns_to_numeric,
    map_columns,
    standardize_sign,
    winsorize,
)


def preprocess_dataframe(
    df_raw: pd.DataFrame,
    output_path: Path,
    *,
    winsor_p_low: float = 0.01,
    winsor_p_high: float = 0.99,
) -> pd.DataFrame:
    df = (
        map_columns(df_raw)
        .pipe(convert_columns_to_numeric, NUMERIC_COLUMNS)
        .pipe(standardize_sign)
        .pipe(
            winsorize,
            [c for c in NUMERIC_COLUMNS if c != "target"],
            winsor_p_low,
            winsor_p_high,
        )
    )

    df.to_csv(output_path, index=False)
    return df
