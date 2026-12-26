"""
FastAPI Application for Project Nova Credit Scoring API
=======================================================

Production-hardened REST API with:
- Lifespan-managed model loading
- Named, validated Pydantic input schema (excluding protected attributes)
- Optional X-API-Key authentication (via NOVA_API_KEY env var)
- Request ID & latency logging
- SHAP feature attributions for both LogisticRegression and RandomForest

Team: Professional Winners
Members: Aryan Singh, Arnavv Agnihotri
College: Birla Institute of Technology, Mesra
"""

from contextlib import asynccontextmanager
from enum import Enum
import logging
import os
import time
from typing import Dict, Literal, Optional
import uuid

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from pydantic import BaseModel, Field
import uvicorn

from .prediction_service import PredictionService

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("nova.api")


class ModelChoice(str, Enum):
    logistic = "logistic"
    randomforest = "randomforest"


class CreditScoringInput(BaseModel):
    """Validated Grab partner behavioral & operational features (protected attributes excluded)."""

    account_age_months: int = Field(..., ge=0, le=600, example=24)
    monthly_earnings: float = Field(..., ge=0.0, example=3200.0)
    trip_frequency: int = Field(..., ge=0, example=45)
    avg_rating: float = Field(..., ge=1.0, le=5.0, example=4.85)
    completion_rate: float = Field(..., ge=0.0, le=1.0, example=0.92)
    avg_trip_distance: float = Field(..., ge=0.0, example=7.5)
    peak_hours_ratio: float = Field(..., ge=0.0, le=1.0, example=0.45)
    weekly_active_days: int = Field(..., ge=0, le=7, example=6)
    customer_complaints: int = Field(..., ge=0, example=0)
    bonus_earnings_ratio: float = Field(..., ge=0.0, le=1.0, example=0.08)
    partner_type: Literal["driver", "delivery", "merchant"] = Field(..., example="driver")
    vehicle_type: Literal["car", "motorcycle", "bicycle", "none"] = Field(..., example="car")
    service_type: Literal["GrabCar", "GrabFood", "GrabExpress", "GrabMart"] = Field(..., example="GrabCar")
    earnings_stability_score: float = Field(..., ge=0.0, le=1.0, example=0.82)
    customer_satisfaction_index: float = Field(..., ge=0.0, le=1.0, example=0.90)
    platform_engagement_score: float = Field(..., ge=0.0, le=1.0, example=0.78)
    risk_behavior_score: float = Field(..., ge=0.0, le=1.0, example=0.12)
    model_name: ModelChoice = Field(
        ModelChoice.logistic,
        description="Model to use: 'logistic' (default) or 'randomforest'.",
    )


class PredictionResponse(BaseModel):
    prediction: int = Field(..., description="Predicted class (1 = default risk, 0 = low-risk)")
    probability: float = Field(..., description="Predicted default probability (0 to 1)")
    risk_level: Literal["low", "medium", "high"] = Field(..., description="Risk tier")
    model_used: str = Field(..., description="Model used for prediction")
    explanations: Optional[Dict[str, float]] = Field(
        None,
        description="Per-feature attributions when explain=true.",
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    logistic_path = os.getenv("NOVA_LOGISTIC_MODEL_PATH", "models/trained_models/LogisticRegression_model.pkl")
    rf_path = os.getenv("NOVA_RF_MODEL_PATH", "models/trained_models/RandomForest_model.pkl")
    processor_path = os.getenv("NOVA_PROCESSOR_PATH", "models/trained_models/data_processor.pkl")

    logger.info("Loading Project Nova models and processor...")
    app.state.prediction_service = PredictionService(
        logistic_model_path=logistic_path,
        rf_model_path=rf_path,
        processor_path=processor_path,
    )
    logger.info("Models loaded successfully.")
    yield


app = FastAPI(
    title="Project Nova Credit Scoring API",
    description=(
        "Fair, Explainable Credit Scoring API for Grab Partners. "
        "Protected attributes (gender, age_group, city, education_level, marital_status) "
        "are excluded from inference inputs."
    ),
    version="2.0.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    request_id = str(uuid.uuid4())[:8]
    start = time.perf_counter()
    response = await call_next(request)
    duration_ms = (time.perf_counter() - start) * 1000
    response.headers["X-Request-ID"] = request_id
    logger.info(f"req_id={request_id} method={request.method} path={request.url.path} status={response.status_code} duration_ms={duration_ms:.2f}")
    return response


def verify_api_key(x_api_key: Optional[str] = Header(default=None)):
    expected_key = os.getenv("NOVA_API_KEY")
    if expected_key and x_api_key != expected_key:
        raise HTTPException(status_code=401, detail="Invalid or missing API key.")


def get_service(request: Request) -> PredictionService:
    service = getattr(request.app.state, "prediction_service", None)
    if service is None:
        raise HTTPException(status_code=503, detail="Prediction service not initialized.")
    return service


@app.get("/", tags=["Utility"])
def root():
    return {"message": "Welcome to Project Nova Credit Scoring API. Use /docs to explore endpoints."}


@app.get("/health", tags=["Utility"])
def health_check(request: Request):
    ready = getattr(request.app.state, "prediction_service", None) is not None
    return {"status": "healthy" if ready else "starting", "models_loaded": ready}


@app.post(
    "/predict",
    summary="Credit Risk Prediction",
    tags=["Credit Scoring"],
    response_model=PredictionResponse,
    dependencies=[Depends(verify_api_key)],
)
def predict(
    input_data: CreditScoringInput,
    explain: bool = Query(False, description="Return per-feature SHAP attributions."),
    service: PredictionService = Depends(get_service),
):
    try:
        payload = input_data.model_dump()
        model_choice = payload.pop("model_name")
        model_name = model_choice.value if isinstance(model_choice, Enum) else str(model_choice)

        prob = float(service.predict_proba(payload, model_name)[0])
        pred = int(service.predict(payload, model_name)[0])

        if prob < 0.2:
            risk_level = "low"
        elif prob < 0.5:
            risk_level = "medium"
        else:
            risk_level = "high"

        result = {
            "prediction": pred,
            "probability": round(prob, 6),
            "risk_level": risk_level,
            "model_used": "RandomForest" if model_name == "randomforest" else "LogisticRegression",
        }

        if explain:
            result["explanations"] = service.explain(payload, model_name)

        return result
    except Exception as e:
        logger.exception(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail="Prediction failed.")


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
