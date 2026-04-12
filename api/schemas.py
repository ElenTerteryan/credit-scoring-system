from pydantic import BaseModel, ConfigDict, Field


class Applicant(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    age: float = Field(..., ge=0)
    years_at_employer: float = Field(..., ge=0)
    years_at_address: float = Field(..., ge=0)
    income: float
    credit_card_debt: float
    automobile_debt: float
    other_debt: float


class PredictResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    predictions: list[float]
