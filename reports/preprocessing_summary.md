# Preprocessing Summary

This report describes the preprocessing applied to the raw dataset (`data/raw.csv`) before feature engineering and modeling.

*   **Implementation:** `src/preprocessing/service.py`
*   **Executed via:** `main.py`

## Objective
Prepare a clean dataset with:
*   Consistent column names.
*   Numeric feature types.
*   Debt values expressed as positive magnitudes.
*   Extreme values controlled via winsorization.

The output includes the identifier, features, and target (`target`).

## Input and Output
*   **Input:** `data/raw.csv`
*   **Output:** `data/preprocessed.csv`

**The output file contains:**
1.  `unique_applicant_id`
2.  Cleaned feature columns
3.  Target (0/1)

*Feature–label separation for modeling happens later using this file together with `model_features.csv`.*

## Processing Steps

### 1. Rename columns
Raw column names are mapped to consistent names using `RAW_COLUMN_MAP`.

### 2. Convert to numeric
All feature columns (and target) are coerced to numeric types.

### 3. Standardize debt values
Debt columns (`credit_card_debt`, `automobile_debt`, `other_debt`) are converted to absolute values so all balances represent magnitude.

### 4. Winsorize outliers
Numeric features (excluding ID and target) are capped at the **1st and 99th percentiles**.
> **Note:** This reduces the impact of extreme values while preserving overall distribution shape.

## Notes
*   The **ID column** is not modified (only carried through).
*   **No rows are dropped** during preprocessing.
*   **No imputation** is applied (missing or invalid values are not filled here).
