# Feature Engineering Summary

This report describes the features used for modeling (`data/model_features.csv`) and the reason for including each of them.

## Model Features (13)

###  Applicant Profile and Capacity

| Feature | Why it is used |
| :--- | :--- |
| **age** | Captures life stage and associated risk patterns. |
| **years_at_employer** | Proxy for job stability and income continuity. |
| **years_at_address** | Proxy for residential stability. |
| **income** | Measures repayment capacity. |

###  Debt Balances by Type

| Feature | Why it is used |
| :--- | :--- |
| **credit_card_debt** | Represents revolving (card) exposure. |
| **automobile_debt** | Represents installment (auto) exposure. |
| **other_debt** | Captures remaining obligations. |

*These are kept separately so the model can learn differences in debt type, not just total debt.*

###  Affordability and Debt Composition

| Feature | Why it is used |
| :--- | :--- |
| **debt_to_income** | Key ratio measuring overall debt burden relative to income. |
| **cc_debt_share** | Shows how much of total debt comes from credit cards. |
| **auto_debt_share** | Shows share of auto debt. |
| **other_debt_share** | Shows share of other debt. |

*These features capture both how much debt exists and how it is distributed.*

###  Stability Ratios

| Feature | Why it is used |
| :--- | :--- |
| **address_to_employer_ratio** | Compares housing stability to job stability. |
| **employer_tenure_to_age_ratio** | Scales job tenure by age for better comparability. |

## Notes
*   **Total debt** is computed internally but not included as a feature, since it is redundant with the three debt components.
*   Features are designed to be **interpretable** and economically meaningful.
*   More complex relationships are learned by the model (e.g. tree-based methods), rather than added manually as interaction terms.
