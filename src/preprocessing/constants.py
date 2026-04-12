from __future__ import annotations

RAW_COLUMN_MAP: dict[str, str] = {
    "Unique Applicant ID ": "unique_applicant_id",
    " Age": "age",
    " Years at Employer": "years_at_employer",
    "Years at Address": "years_at_address",
    "Income": "income",
    "Credit Card Debt ": "credit_card_debt",
    "Automobile Debt": "automobile_debt",
    "Other Debt": "other_debt",
    "Outcomes: Default = 1": "target",
}

NUMERIC_COLUMNS: list[str] = [
    "age",
    "years_at_employer",
    "years_at_address",
    "income",
    "credit_card_debt",
    "automobile_debt",
    "other_debt",
    "target",
]
