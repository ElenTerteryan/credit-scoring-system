# Credit Scoring System

End-to-end machine learning pipeline for predicting **credit default risk**.

The project takes raw applicant data, applies preprocessing and feature engineering,
trains multiple models using a **time-ordered split (by sorting on `unique_applicant_id`, assuming it reflects temporal order) **, selects the best one, and
produces both **model artifacts** and a **training report**.  
A lightweight **FastAPI service** is used to serve predictions over HTTP.  
The entire pipeline and API are **Dockerized**, enabling easy setup and consistent execution across environments.

---

## Overview

The pipeline performs:

- Data cleaning and normalization (types, column mapping, outliers)
- Feature engineering (ratios, shares, stability indicators)
- Model training and comparison
- Time-based validation and final test evaluation
- Saving artifacts and generating a markdown report
- Prediction API (`POST /predict`)

---

## Project structure

| Path | Description |
|------|------------|
| `main.py` | Entry point — runs the full pipeline |
| `src/pipeline.py` | Orchestrates preprocessing → features → training |
| `src/preprocessing/` | Data cleaning, type conversion, winsorization |
| `src/feature_engineering/` | Engineered features |
| `src/models/` | Training, evaluation, estimators, persistence |
| `api/` | FastAPI app |
| `data/` | Raw, preprocessed, and feature-engineered data |
| `artifacts/` | Saved models and metadata |
| `reports/` | Data analysis summaries and training reports |
| `docs/api/` | API usage examples and request/response screenshots |
| `notebooks/` | Exploratory data analysis (EDA) notebooks |
| `Dockerfile`, `compose.yml` | Containerized setup |

---

## How to run

### Setup environment

#### Using Rye 
```bash
rye sync
```
#### Using venv + pip

python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
---

### Run training

```bash
python main.py
```

**This will:**

- Read `data/raw.csv`
- Write:
  - `data/preprocessed.csv`
  - `data/model_features.csv`
- Train models
- Save:
  - `artifacts/run_<timestamp>/`
  - `artifacts/model.joblib`
  - `reports/training_report_<timestamp>.md`

---

### Run API

#### Local development

```bash
uvicorn api.app:app --reload
```

Then call:

- `POST /predict` → body `{"applicant": { ...fields }}` → `{"probability": ...}`  

---

### Run with Docker

```bash
docker compose up --build
```

Run training inside container:

```bash
docker compose run --rm app python main.py
```

---

## Pipeline

1. Load data (`data/raw.csv`)
2. Preprocess
   - rename columns
   - convert to numeric
   - standardize debt signs
   - winsorize outliers
3. Feature engineering
   - build ratios and shares
   - select model features
4. Training
   - sort by `unique_applicant_id` (time proxy)
   - split into train / validation / test (~60/15/25)
   - optional TimeSeriesSplit CV
   - select best model by validation ROC-AUC
   - refit on train + validation
   - evaluate on test
5. Save outputs
   - model + metadata
   - report

---

## Models

- Logistic Regression (scaled, balanced)
- Random Forest
- XGBoost
- LightGBM
- Soft voting ensemble

Best model is selected using **validation ROC-AUC**.

---

## Metrics

| Metric | Description |
|--------|------------|
| ROC-AUC | Ranking performance |
| PR-AUC | Precision–recall |
| Brier score | Calibration |
| KS | Separation between classes |
| Recall @ 0.5 | Defaults detected |

---

## Outputs

| Output | Path |
|--------|------|
| Preprocessed data | `data/preprocessed.csv` |
| Model features | `data/model_features.csv` |
| Model artifacts | `artifacts/run_<id>/` |
| Latest model | `artifacts/model.joblib` |
| Report | `reports/training_report_<id>.md` |

---

## Notes

- Data is split using **time order assuming id reflects temporal order**
- Debt values are converted to **positive magnitudes**
- API loads model from `artifacts/model.joblib`
- Defaults are defined in `main.py` and `src/pipeline.py`
- Set `random_state` for reproducibility
