# Credit Scoring System

End-to-end machine learning pipeline for predicting **credit default risk**.

The project takes raw applicant data, applies preprocessing and feature engineering,
trains multiple models using a **time-ordered split**, selects the best one, and
produces both **model artifacts** and a **training report**.  
A lightweight **FastAPI service** can be used to serve predictions over HTTP.
The entire pipeline and API are **Dockerized**, enabling easy setup and consistent execution across environments.

---

## Overview

The pipeline performs:

- Data cleaning and normalization (types, column mapping, outliers)
- Feature engineering (ratios, shares, stability indicators)
- Model training and comparison
- Time-based validation and final test evaluation
- Saving artifacts and generating a markdown report
- Optional prediction API (`POST /predict`)

---

## Project structure

| Path | Description |
|------|------------|
| `main.py` | Entry point — runs the full pipeline with default settings |
| `src/pipeline.py` | Orchestrates preprocessing → features → training |
| `src/preprocessing/` | Data cleaning, type conversion, winsorization |
| `src/feature_engineering/` | Engineered features and model input schema |
| `src/models/` | Training, evaluation, estimators, persistence, reporting |
| `api/` | FastAPI app and request/response schemas |
| `data/` | Input and generated datasets |
| `artifacts/` | Saved models and metadata |
| `reports/` | Training reports |
| `notebooks/` | Optional EDA |
| `Dockerfile`, `compose.yml` | Container setup |

---

## How to run

###  Setup environment

```bash
rye sync

### Run training
`python main.py`

**This will:**
*   Read `data/raw.csv`
*   **Write:**
    *   `data/preprocessed.csv`
    *   `data/model_features.csv`
*   **Train models**
*   **Save outputs:**
    *   `artifacts/run_<timestamp>/`
    *   `artifacts/model.joblib` (latest copy)
    *   `reports/training_report_<timestamp>.md`

### Run API
`uvicorn api.app:app --host 0.0.0.0 --port 8000`

**Then open:**
*   `http://localhost:8000` → health check
*   `POST /predict` → get default probabilities

###  Run with Docker
`docker compose up --build`

**To run training inside container:**
`docker compose run --rm app python main.py`

## Pipeline
1.  **Load data** (`data/raw.csv`)
2.  **Preprocess**
    *   rename columns
    *   convert to numeric
    *   standardize debt signs
    *   winsorize extreme values
3.  **Feature engineering**
    *   build ratios and shares
    *   select final model features
4.  **Training**
    *   sort by `unique_applicant_id` (proxy for time)
    *   split into train / validation / test (≈60% / 15% / 25%)
    *   run optional time-series CV on train
    *   select best model by validation ROC-AUC
    *   refit on train + validation
    *   evaluate on test
5.  **Save outputs**
    *   model + metadata
    *   markdown report

## Models
*   Logistic Regression (scaled, balanced)
*   Random Forest
*   XGBoost
*   LightGBM
*   Soft voting ensemble

*The best model is selected using validation ROC-AUC.*

## Metrics

| Metric | Description |
| :--- | :--- |
| **ROC-AUC** | Ranking performance |
| **PR-AUC** | Precision–recall (useful for imbalance) |
| **Brier score** | Probability calibration |
| **KS** | Separation between positive/negative score distributions |
| **Recall @ 0.5** | Fraction of defaults detected at threshold |

## Outputs

| Output | Path |
| :--- | :--- |
| Preprocessed data | `data/preprocessed.csv` |
| Model features | `data/model_features.csv` |
| Model artifacts | `artifacts/run_<id>/` |
| Latest model | `artifacts/model.joblib` |
| Report | `reports/training_report_<id>.md` |

## Notes
*   Data is split using **time order** (by applicant ID)
*   Debt values are converted to **positive magnitudes**
*   API loads model from `artifacts/model.joblib`
*   Defaults are defined in `main.py` and `src/pipeline.py`
*   Set `random_state` for **reproducibility**
