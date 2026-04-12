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


def _resolve_model_path() -> Path:
    raw = os.environ.get("CREDIT_MODEL_PATH", "artifacts/model.joblib")
    p = Path(raw)
    return p if p.is_absolute() else (Path.cwd() / p).resolve()


@asynccontextmanager
async def lifespan(app: FastAPI):
    path = _resolve_model_path()
    if path.is_file():
        app.state.model = load_model(path)
        app.state.model_path = path.as_posix()
    else:
        app.state.model = None
        app.state.model_path = None
    yield


app = FastAPI(
    title="Credit scoring",
    lifespan=lifespan,
)


@app.get("/")
def health(request: Request) -> dict[str, Any]:
    loaded = getattr(request.app.state, "model", None) is not None
    return {"status": "ok", "model_loaded": loaded}


@app.post("/predict", response_model=PredictResponse)
def predict(request: Request, data: list[Applicant]) -> PredictResponse:
    model: Any = getattr(request.app.state, "model", None)
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Train the pipeline first or set CREDIT_MODEL_PATH to a valid joblib file.",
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
