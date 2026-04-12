from __future__ import annotations

# Column order for the model matrix (see service.build_engineered_features).
MODEL_FEATURE_COLUMNS: tuple[str, ...] = (
    "age",
    "years_at_employer",
    "years_at_address",
    "income",
    "credit_card_debt",
    "automobile_debt",
    "other_debt",
    "debt_to_income",
    "cc_debt_share",
    "auto_debt_share",
    "other_debt_share",
    "address_to_employer_ratio",
    "employer_tenure_to_age_ratio",
)
