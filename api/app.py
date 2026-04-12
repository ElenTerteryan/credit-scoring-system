from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException, Request

from api.schemas import Applicant, PredictResponse
from src.feature_engineering import MODEL_FEATURE_COLUMNS, build_engineered_features
from src.models.persistence import load_model
from src.models.training import positive_class_proba

_REPO_ROOT = Path(__file__).resolve().parent.parent


def _model_joblib_path() -> Path:
    raw = os.environ.get("CREDIT_MODEL_PATH")
    if raw:
        p = Path(raw)
        return p.resolve() if p.is_absolute() else (_REPO_ROOT / p).resolve()
    return (_REPO_ROOT / "artifacts" / "model.joblib").resolve()


@asynccontextmanager
async def lifespan(app: FastAPI):
    path = _model_joblib_path()
    app.state.model_path = path.as_posix()
    if path.is_file():
        app.state.model = load_model(path)
    else:
        app.state.model = None
    yield


app = FastAPI(title="Credit scoring", lifespan=lifespan)


@app.get("/")
def health(request: Request) -> dict[str, Any]:
    loaded = getattr(request.app.state, "model", None) is not None
    p = getattr(request.app.state, "model_path", None)
    return {
        "status": "ok",
        "model_loaded": loaded,
        "model_path": p,
        "model_file_exists": Path(p).is_file() if p else False,
    }


@app.post("/predict", response_model=PredictResponse)
def predict(request: Request, data: list[Applicant]) -> PredictResponse:
    model: Any = getattr(request.app.state, "model", None)
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="No model at artifacts/model.joblib — run `python main.py` first (or set CREDIT_MODEL_PATH).",
        )
    if not data:
        return PredictResponse(predictions=[])
    try:
        rows = [a.model_dump() for a in data]
        df = pd.DataFrame(rows)
        df = build_engineered_features(df)
        X = df[list(MODEL_FEATURE_COLUMNS)]
        scores = positive_class_proba(model, X)
        return PredictResponse(predictions=[float(x) for x in scores.tolist()])
    except KeyError as e:
        raise HTTPException(status_code=400, detail=f"Missing or invalid feature column: {e}") from e
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
