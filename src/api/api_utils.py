"""
API Utils Module for Project Nova
=================================

Utility functions for request validation, response formatting,
and common API helpers.

Team: Professional Winners
Members: Aryan Singh, Arnavv Agnihotri
College: Birla Institute of Technology, Mesra
"""

from fastapi import HTTPException
from typing import Any

class APIUtils:
    @staticmethod
    def validate_features(features: Any, expected_length: int):
        """
        Validate input features.

        Args:
            features: Input features list or array.
            expected_length: Number of expected feature values.

        Raises:
            HTTPException if validation fails.
        """
        if not isinstance(features, (list, tuple)):
            raise HTTPException(status_code=400, detail="Features must be a list or tuple.")
        if len(features) != expected_length:
            raise HTTPException(status_code=400, detail=f"Expected {expected_length} features, got {len(features)}.")
        for val in features:
            if not isinstance(val, (int, float)):
                raise HTTPException(status_code=400, detail="All feature values must be numeric.")

    @staticmethod
    def format_response(data: Any) -> dict:
        """
        Format a standard API response.

        Args:
            data: Data to include in the response.

        Returns:
            Dictionary with standardized keys.
        """
        return {
            "status": "success",
            "data": data
        }
