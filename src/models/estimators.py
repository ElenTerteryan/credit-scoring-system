from __future__ import annotations

from typing import Any

import lightgbm as lgb
import xgboost as xgb
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def _logistic_regression(random_state: int) -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    max_iter=2000,
                    class_weight="balanced",
                    solver="lbfgs",
                    random_state=random_state,
                ),
            ),
        ]
    )


def _random_forest(random_state: int) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=random_state,
        n_jobs=-1,
    )


def _xgboost_classifier(random_state: int, scale_pos_weight: float) -> xgb.XGBClassifier:
    return xgb.XGBClassifier(
        objective="binary:logistic",
        n_estimators=400,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=3,
        reg_lambda=1.0,
        scale_pos_weight=scale_pos_weight,
        random_state=random_state,
        n_jobs=-1,
        tree_method="hist",
        eval_metric="logloss",
    )


def _lightgbm_classifier(random_state: int, scale_pos_weight: float) -> lgb.LGBMClassifier:
    return lgb.LGBMClassifier(
        objective="binary",
        n_estimators=400,
        max_depth=-1,
        num_leaves=31,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        scale_pos_weight=scale_pos_weight,
        random_state=random_state,
        n_jobs=-1,
        verbosity=-1,
    )


def build_estimators(random_state: int = 42, scale_pos_weight: float = 1.0) -> dict[str, Any]:

    logreg = _logistic_regression(random_state)
    rf = _random_forest(random_state)
    xgb_clf = _xgboost_classifier(random_state, scale_pos_weight)
    lgb_clf = _lightgbm_classifier(random_state, scale_pos_weight)

    soft_ensemble = VotingClassifier(
        estimators=[
            ("logistic_regression", clone(logreg)),
            ("random_forest", clone(rf)),
            ("xgboost", clone(xgb_clf)),
            ("lightgbm", clone(lgb_clf)),
        ],
        voting="soft",
        n_jobs=1,
    )

    return {
        "logistic_regression": logreg,
        "random_forest": rf,
        "xgboost": xgb_clf,
        "lightgbm": lgb_clf,
        "soft_voting_ensemble": soft_ensemble,
    }
