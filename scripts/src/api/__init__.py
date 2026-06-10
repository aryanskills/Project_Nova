"""
API Module for Project Nova
===========================

This package contains files to create and run the web API for credit scoring,
including app instantiation, utility functions, and prediction service.

Team: Professional Winners
Members: Aryan Singh, Arnavv Agnihotri
College: Birla Institute of Technology, Mesra
"""

from .app import app
from .api_utils import APIUtils
from .prediction_service import PredictionService

__all__ = [
    "app",
    "APIUtils",
    "PredictionService",
]
