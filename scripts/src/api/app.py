"""
FastAPI App for Project Nova
============================

Defines the FastAPI web application, endpoints for model prediction,
health checks, and input validation.

Team: Professional Winners
Members: Aryan Singh, Arnavv Agnihotri
College: Birla Institute of Technology, Mesra
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import List
import logging
import numpy as np
import uvicorn

from fastapi.responses import JSONResponse

from .prediction_service import PredictionService

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Project Nova Credit Scoring API",
    description="API for credit scoring predictions and model info",
    version="1.0.0"
)

# Initialize prediction service (load model etc.)
prediction_service = PredictionService(
    model_path="models/trained_models/LogisticRegression_model.pkl",
    processor_path="models/trained_models/data_processor.pkl"
)

class CreditScoringInput(BaseModel):
    """
    Input features for credit scoring prediction.
    Features (in order): 
    - age (years)
    - income_loan_amount (float)
    - credit_history_length (years)
    - num_credit_lines (int)
    """
    features: List[float] = Field(
        ...,
        example=[25, 40000, 12, 3],
        description="List of input features: [age, income_loan_amount, credit_history_length, num_credit_lines]"
    )

@app.get("/")
def root():
    return {"message": "Welcome to Project Nova Credit Scoring API"}

@app.get("/health")
def health_check():
    return {"status": "healthy"}

@app.post(
    "/predict",
    summary="Credit Risk Prediction",
    description="Submit feature values to calculate credit risk, probability of default, assessed risk level, and model used.",
    responses={
        200: {
            "description": "Successful prediction",
            "content": {
                "application/json": {
                    "example": {
                        "prediction": 1,
                        "probability": 0.72,
                        "risk_level": "high",
                        "model_used": "LogisticRegression"
                    }
                }
            }
        },
        500: {"description": "Prediction failed due to server error"}
    }
)
def predict(input_data: CreditScoringInput):
    """
    Predict credit risk score based on input features.
    """
    try:
        features = np.array(input_data.features).reshape(1, -1)
        prediction = prediction_service.predict(features)
        prediction_proba = prediction_service.predict_proba(features)

        prob = float(prediction_proba[0])
        pred = int(prediction[0])

        # Define risk level based on probability thresholds
        if prob < 0.2:
            risk_level = "low"
        elif prob < 0.5:
            risk_level = "medium"
        else:
            risk_level = "high"

        # Model name used (update if you want dynamic logic)
        model_used = "LogisticRegression"

        return {
            "prediction": pred,
            "probability": prob,
            "risk_level": risk_level,
            "model_used": model_used
        }
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail="Prediction failed.")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
