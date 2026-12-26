"""
Prediction Service Module for Project Nova
==========================================

Provides the logic for loading the trained credit scoring models,
preprocessing named partner features, predicting default risk, and
computing feature attributions (SHAP for both LogisticRegression and RandomForest).

Team: Professional Winners
Members: Aryan Singh, Arnavv Agnihotri
College: Birla Institute of Technology, Mesra
"""

import logging
import os
from typing import Any, Dict, List, Optional, Union

import joblib
import numpy as np
import pandas as pd

from src.utils.model_utils import ModelUtils

logger = logging.getLogger(__name__)

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    shap = None
    SHAP_AVAILABLE = False

FEATURE_NAMES: List[str] = [
    "account_age_months",
    "monthly_earnings",
    "trip_frequency",
    "avg_rating",
    "completion_rate",
    "avg_trip_distance",
    "peak_hours_ratio",
    "weekly_active_days",
    "customer_complaints",
    "bonus_earnings_ratio",
    "partner_type",
    "vehicle_type",
    "service_type",
    "earnings_stability_score",
    "customer_satisfaction_index",
    "platform_engagement_score",
    "risk_behavior_score",
]


class PredictionService:
    def __init__(
        self,
        logistic_model_path: str = "models/trained_models/LogisticRegression_model.pkl",
        rf_model_path: str = "models/trained_models/RandomForest_model.pkl",
        processor_path: str = "models/trained_models/data_processor.pkl",
    ):
        if not os.path.exists(logistic_model_path):
            raise FileNotFoundError(f"Logistic Regression model not found at: {logistic_model_path}")
        self.logistic_model = ModelUtils.load_model(logistic_model_path)

        if not os.path.exists(rf_model_path):
            raise FileNotFoundError(f"Random Forest model not found at: {rf_model_path}")
        self.rf_model = ModelUtils.load_model(rf_model_path)

        if not os.path.exists(processor_path):
            raise FileNotFoundError(f"Processor not found at: {processor_path}")
        self.processor = joblib.load(processor_path)

        self.feature_names = list(FEATURE_NAMES)
        self.linear_explainer = None
        self.tree_explainer = None

        if SHAP_AVAILABLE:
            try:
                background = np.zeros((1, len(self.feature_names)))
                self.linear_explainer = shap.LinearExplainer(
                    self.logistic_model, background, feature_perturbation="interventional"
                )
            except Exception as e:
                logger.warning(f"Could not initialize LinearExplainer: {e}")

            try:
                self.tree_explainer = shap.TreeExplainer(self.rf_model)
            except Exception as e:
                logger.warning(f"Could not initialize TreeExplainer: {e}")

    def preprocess(self, data: Union[Dict[str, Any], pd.DataFrame, np.ndarray]) -> pd.DataFrame:
        """Preprocess named partner features (or DataFrame/array) using the fitted processor."""
        if isinstance(data, dict):
            df = pd.DataFrame([data])
        elif isinstance(data, pd.DataFrame):
            df = data.copy()
        else:
            df = pd.DataFrame(data, columns=self.feature_names)

        processed_X, _, _ = self.processor.process_data_pipeline(df, fit=False)
        return processed_X

    def _get_model(self, model_name: str):
        return self.rf_model if model_name.lower() == "randomforest" else self.logistic_model

    def predict(self, data: Union[Dict[str, Any], pd.DataFrame, np.ndarray], model_name: str = "logistic") -> np.ndarray:
        X_proc = self.preprocess(data)
        return self._get_model(model_name).predict(X_proc)

    def predict_proba(self, data: Union[Dict[str, Any], pd.DataFrame, np.ndarray], model_name: str = "logistic") -> np.ndarray:
        X_proc = self.preprocess(data)
        model = self._get_model(model_name)
        if hasattr(model, "predict_proba"):
            return model.predict_proba(X_proc)[:, 1]
        return model.predict(X_proc).astype(float)

    def explain(
        self, data: Union[Dict[str, Any], pd.DataFrame, np.ndarray], model_name: str = "logistic"
    ) -> Optional[Dict[str, float]]:
        """Return per-feature attribution dict for the first row using SHAP (or linear/tree fallback)."""
        X_proc = self.preprocess(data)
        cols = X_proc.columns.tolist()
        is_rf = model_name.lower() == "randomforest"

        if is_rf and self.tree_explainer is not None:
            vals = self.tree_explainer.shap_values(X_proc)
            # TreeExplainer may return list [class0, class1] or 3D array (n, features, 2)
            if isinstance(vals, list):
                row_vals = np.asarray(vals[1])[0]
            elif np.asarray(vals).ndim == 3:
                row_vals = np.asarray(vals)[0, :, 1]
            else:
                row_vals = np.asarray(vals)[0]
            return {col: round(float(v), 6) for col, v in zip(cols, row_vals)}

        if not is_rf and self.linear_explainer is not None:
            vals = self.linear_explainer.shap_values(X_proc)
            row_vals = np.asarray(vals)[0]
            return {col: round(float(v), 6) for col, v in zip(cols, row_vals)}

        # Fallback if shap is not installed
        row = X_proc.iloc[0].to_numpy(dtype=float)
        if not is_rf and hasattr(self.logistic_model, "coef_"):
            contribs = self.logistic_model.coef_[0] * row
            return {col: round(float(v), 6) for col, v in zip(cols, contribs)}
        if is_rf and hasattr(self.rf_model, "feature_importances_"):
            return {col: round(float(v), 6) for col, v in zip(cols, self.rf_model.feature_importances_)}
        return None
