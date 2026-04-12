# Credit scoring system — project report

##  Executive summary

This repository implements a **binary credit default-risk** scoring pipeline: raw applicant rows are cleaned and winsorized, **ratio- and share-based features** are engineered, and **several supervised classifiers** are compared under a **time-ordered evaluation protocol** (sort by numeric applicant ID, contiguous train / validation / test blocks). The model with the highest **validation ROC-AUC** is refit on train+validation and assessed on a held-out test set. Artifacts (`model.joblib`, `metadata.json`) and a per-run markdown training summary are written under `artifacts/` and `reports/`. A **FastAPI** application can serve **default probabilities** for JSON requests that match the training feature schema.

---

##  Objectives and scope

| Goal | How it is addressed |
|------|---------------------|
| Reproducible preprocessing | Column mapping, type coercion, debt sign handling, winsorization; outputs `data/preprocessed.csv`. |
| Transparent feature space | Fixed list `MODEL_FEATURE_COLUMNS` after `build_engineered_features`. |
| Fair comparison across algorithms | Shared split and metrics; candidates trained with comparable imbalance handling (`class_weight` / `scale_pos_weight`). |
| Operational use | Saved sklearn-compatible estimator; optional HTTP API with health and predict routes. |

**Out of scope** for this codebase: credit bureau integration, real-time feature stores, A/B testing infrastructure, and regulatory sign-off workflows. The stack is oriented toward **batch training** and **batch or request-time scoring** with the same feature definitions.

---

##  Architecture

###  Layout

| Component | Path | Responsibility |
|-----------|------|------------------|
| CLI entry | `main.py` | Invokes `run_pipeline` with defaults from `src/paths.py`. |
| Orchestration | `src/pipeline.py` | Load raw CSV → preprocess → engineer features → `run_training`. |
| Paths | `src/paths.py` | Default `data/*` and artifact directory constants. |
| Preprocessing | `src/preprocessing/` | `RAW_COLUMN_MAP`, `preprocess_dataframe`, winsorization. |
| Features | `src/feature_engineering/` | `build_engineered_features`, `MODEL_FEATURE_COLUMNS`. |
| Training | `src/models/training.py` | Load/align data, split, CV, selection, refit, metrics, `save_artifact`, report. |
| Split helpers | `src/models/train_test_val_split.py` | Sort order, contiguous indices, effective TimeSeries CV fold count. |
| Estimators | `src/models/estimators.py` | Logistic regression (pipeline + scaler), RF, XGBoost, LightGBM, soft voting ensemble. |
| Metrics | `src/models/evaluation_metrics.py` | ROC-AUC, PR-AUC, Brier, KS, recall @ 0.5. |
| Persistence | `src/models/persistence.py` | `joblib` + JSON metadata; copy to `artifacts/` root. |
| Training report | `src/models/reporting.py` | Markdown report per run. |
| API | `api/app.py`, `api/schemas.py` | Lifespan model load (`CREDIT_MODEL_PATH` optional), `GET /`, `POST /predict`. |

###  Data flow (high level)

```
data/raw.csv
    → preprocess_dataframe → data/preprocessed.csv
    → drop id/target → build_engineered_features → data/model_features.csv
    → run_training (aligned with preprocessed for target & IDs)
    → artifacts/run_<id>/ + artifacts/model.joblib + reports/training_report_<id>.md
```

Row counts between `model_features.csv` and `preprocessed.csv` must match; training sorts both by `unique_applicant_id` before splitting.

---

##  Pipeline stages

1. **Ingest** — `pandas.read_csv` on `data/raw.csv` (path configurable via `run_pipeline` / `main.py` defaults).

2. **Preprocessing** — Map raw headers via `RAW_COLUMN_MAP`, coerce numerics, apply **absolute value** on debt fields for modeling consistency, **winsorize** feature columns (default lower/upper quantiles 0.01 / 0.99). Persist `preprocessed.csv` including `unique_applicant_id` and `target`.

3. **Feature engineering** — Drop identifier and label from the preprocessed frame; compute engineered columns (ratios, shares, etc.); restrict to `MODEL_FEATURE_COLUMNS`; write `model_features.csv`.

4. **Training** — Sort by `unique_applicant_id` ascending. Build contiguous **train / validation / test** index ranges (default **~60% / 15% / 25%** of rows for `test_size=0.25`, `val_size=0.15`). Estimate `scale_pos_weight` for gradient boosting from training-class counts. For each named estimator: optional **TimeSeriesSplit** ROC-AUC on the train block (diagnostic); fit on train and score validation ROC-AUC. Select **best name** by max validation ROC-AUC. **Refit** that estimator on concatenated train+validation. Evaluate **train+val** and **test** using probability-based metrics.

5. **Artifacts** — Save `model.joblib` and `metadata.json` under `artifacts/run_<run_id>/` and mirror to `artifacts/model.joblib` and `artifacts/metadata.json` for the API default path.

---

## Modeling approach

###  Split policy

- **Policy name:** `numeric_id_ascending_blocks` (see metadata).
- **Interpretation:** Applicant ID is treated as a **proxy for time**; earlier IDs → train, middle → validation, latest → test. This is a deliberate choice for **leakage control** relative to random splits; it does not guarantee true calendar time unless IDs are strictly chronological in production.

###  Cross-validation

- **TimeSeriesSplit** on the **training** segment only, with an effective fold count capped by `effective_time_series_cv_splits` (at most `n_train - 1`, at least 2 folds when possible).
- CV scores are **diagnostic**; **model selection** uses **validation ROC-AUC** from a single fit on train.

###  Candidate models

| Key | Description |
|-----|-------------|
| `logistic_regression` | `StandardScaler` + `LogisticRegression`, `class_weight="balanced"`. |
| `random_forest` | `RandomForestClassifier`, `class_weight="balanced_subsample"`. |
| `xgboost` | `XGBClassifier` with `scale_pos_weight` from train counts. |
| `lightgbm` | `LGBMClassifier` with `scale_pos_weight`. |
| `soft_voting_ensemble` | Soft voting over probability outputs of the four base learners. |

**Selection rule:** `best_model` = argmax of `val_auc_roc` in `val_summary`.

---

##  Latest run metrics (run `20260412_172801`)

Values below are taken from `artifacts/metadata.json` after the pipeline execution used to produce this report.

###  Data and split

| Field | Value |
|-------|-------|
| Train / validation / test rows | 480 / 120 / 200 |
| Train negatives / positives | 454 / 26 |
| `scale_pos_weight_boosters` | ≈ 17.46 |
| Effective TimeSeries CV folds | 5 |

###  Selected model

**`best_model`:** `random_forest` (highest validation ROC-AUC among candidates).

###  Validation ROC-AUC (model comparison on validation split)

| Model | val_auc_roc |
|-------|-------------|
| random_forest | 0.450 |
| lightgbm | 0.442 |
| logistic_regression | 0.430 |
| soft_voting_ensemble | 0.396 |
| xgboost | 0.276 |

### 6.4 Final metrics (refitted model)

| Split | ROC-AUC | PR-AUC | Brier | KS | Recall @ 0.5 |
|-------|---------|--------|-------|-----|---------------|
| Train+validation | 0.988 | 0.748 | 0.018 | 0.972 | 1.000 |
| **Test** | **0.666** | **0.090** | **0.068** | **0.432** | **0.100** |

**Interpretation (brief):** Train+validation metrics are very strong; **test** metrics are more conservative (typical under distribution shift, small test positives, or strict time ordering). **PR-AUC** on test is low relative to ROC-AUC, which is common under **class imbalance** when focusing on ranking. Any production cutoff should be chosen using business cost, not the fixed 0.5 threshold used for reporting recall.

---

##  Evaluation metrics (definitions)

| Metric | Role |
|--------|------|
| **ROC-AUC** | Discrimination between default / non-default across score ranks. |
| **PR-AUC** | Emphasizes precision–recall tradeoff; informative when positives are rare. |
| **Brier score** | Mean squared error between predicted probability and binary outcome. |
| **KS** | Maximum separation between cumulative score distributions of positives vs negatives. |
| **Recall @ 0.5** | Fraction of positives predicted positive at 0.5 threshold (reporting default only). |

---

##  Outputs

| Artifact | Location |
|----------|----------|
| Preprocessed table | `data/preprocessed.csv` |
| Feature matrix for modeling | `data/model_features.csv` |
| Per-run bundle | `artifacts/run_<run_id>/model.joblib`, `metadata.json` |
| Latest symlink-style copy | `artifacts/model.joblib`, `artifacts/metadata.json` |
| Training narrative | `reports/training_report_<run_id>.md` |
| This document | `reports/PROJECT_REPORT.md` |

---

##  API 

- **Default model path:** `artifacts/model.joblib` (relative to process working directory), overridable with **`CREDIT_MODEL_PATH`**.
- **Startup:** Model is loaded in the FastAPI **lifespan**; if the file is missing, `GET /` still returns `{"status":"ok","model_loaded":false}` and `POST /predict` returns **503** until a model is available.
- **Request body:** JSON array of objects matching `api/schemas.Applicant` (age, tenure fields, income, debt fields). Unknown fields are rejected if schema uses `extra="forbid"`.

---

## Reproducibility and operations

- **Random seed:** `random_state=42` in `run_pipeline` / training (where library supports it).
- **Entry points:** `python main.py`; Docker: `docker compose run --rm app python main.py`; local train+API scripts: `runstr.sh`, `runstr.ps1` (see repository README).
- **Dependencies:** Declared in `pyproject.toml`; use `pip install -e .` or your environment manager (`rye sync` if using Rye).

---

##  Limitations and assumptions

1. **ID as time:** Splits assume ordering by `unique_applicant_id` is meaningful for generalization; validate on true application timestamps if available.
2. **Imbalance:** Strong class skew (e.g. ~26 positives in train in the latest run); consider stratified analysis, calibration, and cost-sensitive thresholds.
3. **Generalization:** Test performance is the primary honest gauge; train+val metrics can be optimistic after refitting.
4. **API:** Scoring assumes inputs are **pre-entity** in the same units as training; production systems must enforce schema and range checks.
5. **No automated data quality gates** in training beyond preprocessing exceptions; NaN/inf in ratios should be monitored in operational data.

---

