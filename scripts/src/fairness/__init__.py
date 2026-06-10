"""
Fairness Module for Project Nova
===============================

This package contains modules for bias detection, fairness metric calculations,
bias mitigation techniques, and overall fairness evaluation.

Team: Professional Winners
Members: Aryan Singh, Arnavv Agnihotri
College: Birla Institute of Technology, Mesra
"""

from .bias_detector import BiasDetector
from .fairness_metrics import demographic_parity, equalized_odds, equalized_opportunity, calibration_difference
from .bias_mitigator import BiasMitigator
from .fairness_evaluator import FairnessEvaluator

__all__ = [
    "BiasDetector",
    "FairnessMetrics",
    "BiasMitigator",
    "FairnessEvaluator",
]
