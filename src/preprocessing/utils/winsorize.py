from __future__ import annotations

import pandas as pd


def winsorize(df: pd.DataFrame, cols: list[str], p_low: float, p_high: float) -> pd.DataFrame:
    cols = [c for c in cols if c in df.columns]

    quantiles_low = df[cols].quantile(p_low)
    quantiles_high = df[cols].quantile(p_high)

    df[cols] = df[cols].clip(lower=quantiles_low, upper=quantiles_high, axis=1)
    return df
