from __future__ import annotations

import pandas as pd


def standardize_sign(df: pd.DataFrame) -> pd.DataFrame:
    debt_cols = ["credit_card_debt", "automobile_debt", "other_debt"]
    cols = [c for c in debt_cols if c in df.columns]
    df[cols] = df[cols].abs()
    return df
