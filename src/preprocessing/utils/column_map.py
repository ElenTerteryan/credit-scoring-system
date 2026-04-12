from __future__ import annotations

import pandas as pd

from src.preprocessing.constants import RAW_COLUMN_MAP


def map_columns(df: pd.DataFrame) -> pd.DataFrame:
    return df.rename(columns=RAW_COLUMN_MAP)
