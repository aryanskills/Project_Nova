"""
Prediction Service Module for Project Nova
==========================================

Provides the logic for loading the trained credit scoring model and making predictions.

Team: Professional Winners
Members: Aryan Singh, Arnavv Agnihotri
College: Birla Institute of Technology, Mesra
"""

import os
import numpy as np
import joblib
import pandas as pd
from src.utils.model_utils import ModelUtils
import shap


class PredictionService:
    def __init__(self, 
                 logistic_model_path: str = "models/trained_models/LogisticRegression_model.pkl",
                 rf_model_path: str = "models/trained_models/RandomForest_model.pkl",
                 processor_path: str = "models/trained_models/data_processor.pkl"):
        """
        Initialize prediction service, load the models AND the processor.

        Args:
            logistic_model_path: Path to the saved Logistic Regression model file.
            rf_model_path: Path to the saved Random Forest model file.
            processor_path: Path to the saved processor file.
        """
        if not os.path.exists(logistic_model_path):
            raise FileNotFoundError(f"Logistic Regression model file not found at: {logistic_model_path}")
        self.logistic_model = ModelUtils.load_model(logistic_model_path)

        if not os.path.exists(rf_model_path):
            raise FileNotFoundError(f"Random Forest model file not found at: {rf_model_path}")
        self.rf_model = ModelUtils.load_model(rf_model_path)

        if not os.path.exists(processor_path):
            raise FileNotFoundError(f"Processor file not found at: {processor_path}")
        self.processor = joblib.load(processor_path)

        # Define the feature names expected by the processor
        self.feature_names = ['age', 'credit_history_length', 'num_credit_lines', 'gender']

        # Initialize SHAP explainer for logistic model using zero background
        background_data = np.zeros((1, len(self.feature_names)))
        self.shap_explainer = shap.LinearExplainer(self.logistic_model, background_data, feature_perturbation="interventional")

    def preprocess(self, X: np.ndarray) -> np.ndarray:
        """
        Preprocess input features using the saved processor.

        Args:
            X: Feature matrix (2D numpy array).

        Returns:
            Preprocessed feature matrix.
        """
        df = pd.DataFrame(X, columns=self.feature_names)
        processed_X, _, _ = self.processor.process_data_pipeline(df, fit=False)
        return processed_X

    def predict(self, X: np.ndarray, model_name: str = "logistic") -> np.ndarray:
        """
        Predict class labels for given features using specified model.

        Args:
            X: Feature matrix (2D numpy array).
            model_name: Which model to use: "logistic" or "randomforest".

        Returns:
            Predicted class labels array.
        """
        X_proc = self.preprocess(X)
        if model_name.lower() == "randomforest":
            return self.rf_model.predict(X_proc)
        else:
            return self.logistic_model.predict(X_proc)

    def predict_proba(self, X: np.ndarray, model_name: str = "logistic") -> np.ndarray:
        """
        Predict class probabilities for given features using specified model.

        Args:
            X: Feature matrix (2D numpy array).
            model_name: Which model to use: "logistic" or "randomforest".

        Returns:
            Probability of the positive class.
        """
        X_proc = self.preprocess(X)
        if model_name.lower() == "randomforest":
            if hasattr(self.rf_model, "predict_proba"):
                proba = self.rf_model.predict_proba(X_proc)
                return proba[:, 1]
            else:
                preds = self.rf_model.predict(X_proc)
                return np.array([float(p) for p in preds])
        else:
            if hasattr(self.logistic_model, "predict_proba"):
                proba = self.logistic_model.predict_proba(X_proc)
                return proba[:, 1]
            else:
                preds = self.logistic_model.predict(X_proc)
                return np.array([float(p) for p in preds])

    def explain(self, X: np.ndarray) -> list:
        """
        Return SHAP values for the input X (numpy array), for logistic model only.

        Args:
            X: Feature matrix (2D numpy array).

        Returns:
            List of SHAP values per feature.
        """
        X_proc = self.preprocess(X)
        shap_values = self.shap_explainer.shap_values(X_proc)
        return shap_values.tolist()
