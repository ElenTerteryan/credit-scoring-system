from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

from fastapi import Body, FastAPI, HTTPException, Request

from api.dtos import Applicant, PredictResponse
from src.models.inference import default_probabilities
from src.models.persistence import load_model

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
    if not path.is_file():
        raise FileNotFoundError(
            f"Model file not found: {path}. Run `python main.py` first or set CREDIT_MODEL_PATH."
        )
    app.state.model = load_model(path)
    yield


app = FastAPI(title="Credit scoring", lifespan=lifespan)


@app.post("/predict", response_model=PredictResponse)
def predict(
    request: Request,
    applicant: Annotated[Applicant, Body(embed=True)],
) -> PredictResponse:
    model: Any = request.app.state.model
    try:
        p = default_probabilities(model, [applicant.model_dump()])[0]
        return PredictResponse(probability=p)
    except KeyError as e:
        raise HTTPException(status_code=400, detail=f"Missing or invalid feature column: {e}") from e
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
