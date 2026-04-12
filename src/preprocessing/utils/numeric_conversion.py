from __future__ import annotations

import pandas as pd


def convert_columns_to_numeric(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    cols = [c for c in cols if c in df.columns]
    df[cols] = df[cols].apply(pd.to_numeric, errors="coerce")
    return df
