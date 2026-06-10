"""
Base Model Interface for Project Nova
=====================================

Defines the abstract base class for all credit scoring models.

Team: Professional Winners
Members: Aryan Singh, Arnavv Agnihotri
College: Birla Institute of Technology, Mesra
"""

from abc import ABC, abstractmethod
import numpy as np


class BaseModel(ABC):
    """
    Abstract base class representing a credit scoring model.
    """

    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray):
        """Train the model."""
        pass

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict credit scores or classes."""
        pass

    @abstractmethod
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict probabilities for classification models."""
        pass

    @abstractmethod
    def save(self, file_path: str):
        """Save the model to a file."""
        pass

    @abstractmethod
    def load(self, file_path: str):
        """Load the model from a file."""
        pass
