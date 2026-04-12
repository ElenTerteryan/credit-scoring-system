# Exploratory Analysis Summary Report

**Source:** `data/raw.csv`  
**Notebook:** `notebooks/01_eda.ipynb`

##  Abstract
This dataset contains 800 applicant records with a binary default outcome and 8 predictor variables covering demographics, income, and debt balances.

Each row represents a unique applicant, and there are no missing values. Debt variables in the raw data use mixed sign conventions; therefore, all analysis is performed using positive debt magnitudes to ensure consistent interpretation across statistics and visualizations.

Overall, univariate relationships between features and the target are weak. ROC-AUC values range from approximately 0.53 to 0.63, indicating limited predictive power at the single-feature level. This analysis is descriptive and does not imply causality.

##  Dataset Overview


| Metric | Value |
| :--- | :--- |
| **Rows** | 800 |
| **Features** | 8 predictors + ID + target |
| **Target** | Binary default (0/1) |
| **Event rate** | ~4.9% |
| **Missing values** | None |
| **Duplicate IDs** | None |

*Raw column names are standardized using `RAW_COLUMN_MAP` for consistency with the training pipeline.*

##  Feature Description
The dataset includes:

*   **Demographics:** age
*   **Financial status:** income
*   **Employment / stability:** years_at_employer, years_at_address
*   **Debt components:**
    *   credit_card_debt
    *   automobile_debt
    *   other_debt

Debt values are converted to absolute magnitudes before analysis to ensure that all summaries reflect exposure size rather than sign artifacts in the raw data.

##  Methods
The following exploratory techniques were applied:

1.  **Descriptive statistics** (mean, std, quantiles)
2.  **Missing value analysis**
3.  **Distribution analysis** (histograms and skewness)
4.  **Correlation analysis** (Pearson correlation with target)
5.  **Univariate ROC-AUC analysis**
    *   Reported as `max(AUC, 1 − AUC)` to capture signal strength regardless of direction.

*All computations are consistent with the preprocessing pipeline used in model training (`standardize_sign`, winsorization where applicable).*

##  Key Findings

###  Correlation with Target
Linear relationships are generally weak.


| Feature | Correlation (r) |
| :--- | :--- |
| age | -0.10 |
| credit_card_debt | -0.07 |
| years_at_employer | -0.05 |
| automobile_debt | -0.04 |
| income | -0.04 |
| other_debt | ~0.00 |

### Univariate Predictive Power (ROC-AUC)

| Feature | max(AUC, 1 − AUC) |
| :--- | :--- |
| age | 0.63 |
| credit_card_debt | 0.61 |
| years_at_employer | 0.59 |
| automobile_debt | 0.54 |
| other_debt | 0.54 |
| income | 0.53 |

*Some weak predictive signal exists, but performance is close to random for most variables.*

##  Interpretation
The dataset shows low-to-moderate univariate signal, which is typical in credit scoring problems where:
*   Predictive power is distributed across multiple variables.
*   Relationships are nonlinear.
*   Interactions between features are important.

As a result, single-variable analysis is insufficient for modeling. Tree-based models used in this project (**Random Forest, XGBoost, LightGBM**) are better suited to capture these effects, along with engineered features such as ratios and debt shares.

##  Feature Engineering Context
Engineered variables (defined in `src/feature_engineering/`) include:
*   Debt-to-income ratio
*   Debt shares
*   Tenure ratios

These features are designed to capture relative financial stress rather than raw values and are evaluated in multivariate models.

##  Limitations
*   Single snapshot dataset (no temporal dynamics).
*   No causal interpretation possible.
*   Univariate statistics do not reflect model importance.
*   Small dataset size (~800 samples).

##  Reproducibility
All results can be reproduced by:
1.  Running `notebooks/01_eda.ipynb`.
2.  Ensuring `data/raw.csv` is unchanged.
3.  Using the same preprocessing pipeline (`map_columns`, `standardize_sign`).
