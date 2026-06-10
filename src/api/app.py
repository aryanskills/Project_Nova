from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field
from typing import List, Optional
import logging
import numpy as np
import uvicorn
from fastapi.responses import JSONResponse
from .prediction_service import PredictionService

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Project Nova Credit Scoring API",
    description="""
### API for Credit Scoring Predictions and Model Info

**Usage Guide:**  
- Use `/predict` to score credit risk for a Grab partner.
- Provide features as `[age, credit_history_length, num_credit_lines, gender]`.
- Optionally select the model and enable SHAP explanations via `explain=true`.
- SHAP explanations are returned as a list (one value per feature).

#### Team: Professional Winners  
- Aryan Singh, Arnavv Agnihotri (Birla Institute of Technology, Mesra)
""",
    version="1.0.0"
)

# Initialize prediction service
prediction_service = PredictionService(
    logistic_model_path="models/trained_models/LogisticRegression_model.pkl",
    rf_model_path="models/trained_models/RandomForest_model.pkl",
    processor_path="models/trained_models/data_processor.pkl"
)

class CreditScoringInput(BaseModel):
    """
    Features (order is critical):
      1. age (years) — int
      2. credit_history_length (years) — int
      3. num_credit_lines (count) — int
      4. gender (0 = male, 1 = female) — int
    """
    features: List[float] = Field(
        ...,
        example=[25, 12, 3, 1],
        description="Input features [age, credit_history_length, num_credit_lines, gender] (gender: 0=male, 1=female)."
    )
    model_name: Optional[str] = Field(
        "logistic",
        description="Which model to use: 'logistic' (default) or 'randomforest'",
        example="logistic"
    )

class PredictionResponse(BaseModel):
    prediction: int = Field(..., description="Predicted class (1 = risk, 0 = low-risk)")
    probability: float = Field(..., description="Predicted risk probability (0 to 1)")
    risk_level: str = Field(..., description="Risk level: low, medium, or high")
    model_used: str = Field(..., description="Model used for prediction")
    shap_values: Optional[List[List[float]]] = Field(
        None,
        description="SHAP feature attributions (only for LogisticRegression with explain=true)."
    )

@app.get("/", tags=["Utility"])
def root():
    return {"message": "Welcome to Project Nova Credit Scoring API. Use /docs to explore endpoints."}

@app.get("/health", tags=["Utility"])
def health_check():
    return {"status": "healthy"}

@app.post(
    "/predict",
    summary="Credit Risk Prediction",
    tags=["Credit Scoring"],
    response_model=PredictionResponse,
    description="""
Submit feature values to calculate credit risk, probability of default, risk level, model used, and (optionally) SHAP feature explanations.

**Example input:**
{
"features": ,
"model_name": "logistic"
}
Enable SHAP explanations (logistic model only) by setting `explain=true`.
""",
    responses={
        200: {
            "description": "Successful prediction",
            "content": {
                "application/json": {
                    "example": {
                        "prediction": 1,
                        "probability": 0.72,
                        "risk_level": "high",
                        "model_used": "LogisticRegression",
                        "shap_values": [[0.1, -0.05, 0.2, -0.1]]
                    }
                }
            }
        },
        500: {"description": "Prediction failed due to server error"}
    }
)
def predict(
    input_data: CreditScoringInput,
    explain: Optional[bool] = Query(
        False,
        description="Return SHAP feature attributions (only for LogisticRegression)."
    )
):
    """
    Predict credit risk score based on input features.
    """
    try:
        features = np.array(input_data.features).reshape(1, -1)
        model_name = input_data.model_name.lower() if input_data.model_name else "logistic"
        prediction = prediction_service.predict(features, model_name)
        prediction_proba = prediction_service.predict_proba(features, model_name)
        prob = float(prediction_proba[0])
        pred = int(prediction[0])

        # Risk level thresholds
        if prob < 0.2:
            risk_level = "low"
        elif prob < 0.5:
            risk_level = "medium"
        else:
            risk_level = "high"

        result = {
            "prediction": pred,
            "probability": prob,
            "risk_level": risk_level,
            "model_used": "RandomForest" if model_name == "randomforest" else "LogisticRegression"
        }
        if explain and model_name == "logistic":
            shap_vals = prediction_service.explain(features)
            result["shap_values"] = shap_vals

        return result
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail="Prediction failed.")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
