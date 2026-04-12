from __future__ import annotations

import pandas as pd


def build_engineered_features(X: pd.DataFrame) -> pd.DataFrame:
    """Take the preprocessed feature matrix (positive debt amounts) and append derived columns.

    Computes and adds: debt_to_income; cc_debt_share, auto_debt_share, other_debt_share;
    address_to_employer_ratio; employer_tenure_to_age_ratio. Returns a copy of X with those
    columns included.
    """
    features = X.copy()

    income = features["income"]
    age = features["age"]
    y_emp = features["years_at_employer"]
    y_addr = features["years_at_address"]

    cc_amt = features["credit_card_debt"]
    auto_amt = features["automobile_debt"]
    other_amt = features["other_debt"]

    total = (cc_amt + auto_amt + other_amt).astype(float)

    features["debt_to_income"] = total / income

    features["cc_debt_share"] = cc_amt / total
    features["auto_debt_share"] = auto_amt / total
    features["other_debt_share"] = other_amt / total

    features["address_to_employer_ratio"] = y_addr / y_emp
    working_age = (age - 16).clip(lower=1.0)
    features["employer_tenure_to_age_ratio"] = y_emp / working_age

    return features
