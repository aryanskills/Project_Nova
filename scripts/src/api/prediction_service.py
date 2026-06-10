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
from src.utils.model_utils import ModelUtils

class PredictionService:
    def __init__(self, 
                 model_path: str = "models/trained_models/LogisticRegression_model.pkl",
                 processor_path: str = "models/trained_models/data_processor.pkl"):
        """
        Initialize prediction service, load the model AND the processor.

        Args:
            model_path: Path to the saved model file.
            processor_path: Path to the saved processor file.
        """
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found at: {model_path}")
        self.model = ModelUtils.load_model(model_path)

        if not os.path.exists(processor_path):
            raise FileNotFoundError(f"Processor file not found at: {processor_path}")
        self.processor = joblib.load(processor_path)

    def preprocess(self, X: np.ndarray) -> np.ndarray:
        """
        Preprocess input features using the saved processor.

        Args:
            X: Feature matrix (2D numpy array).

        Returns:
            Preprocessed feature matrix.
        """
        # If your processor expects a DataFrame, convert accordingly:
        # Otherwise, adjust to match your processor interface
        return self.processor.transform(X)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class labels for given features.

        Args:
            X: Feature matrix (2D numpy array).

        Returns:
            Predicted class labels array.
        """
        X_proc = self.preprocess(X)
        return self.model.predict(X_proc)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class probabilities for given features.

        Args:
            X: Feature matrix (2D numpy array).

        Returns:
            Probability of the positive class.
        """
        X_proc = self.preprocess(X)
        if hasattr(self.model, "predict_proba"):
            proba = self.model.predict_proba(X_proc)
            # Return probability of positive class (assumed binary classification)
            return proba[:, 1]
        else:
            # If model does not support predict_proba, fallback
            preds = self.model.predict(X_proc)
            return np.array([float(p) for p in preds])
