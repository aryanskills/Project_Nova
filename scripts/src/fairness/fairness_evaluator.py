"""
Fairness Evaluator Module for Project Nova
==========================================

Orchestrates comprehensive fairness evaluation across multiple metrics
and protected attributes, and generates detailed reports.

Team: Professional Winners
Members: Aryan Singh, Arnavv Agnihotri
College: Birla Institute of Technology, Mesra
"""

from typing import List, Dict, Any
import pandas as pd
import numpy as np
from .bias_detector import BiasDetector
from .fairness_metrics import demographic_parity, equalized_odds, equalized_opportunity, calibration_difference

class FairnessEvaluator:
    def __init__(self, protected_attributes: List[str]):
        """
        Initialize FairnessEvaluator

        Args:
            protected_attributes: List of attribute names to consider for fairness.
        """
        self.protected_attributes = protected_attributes
        self.bias_detector = BiasDetector(protected_attributes)

    def evaluate_fairness(self, y_true: pd.Series, y_pred: pd.Series, y_prob: pd.Series, X_protected: pd.DataFrame) -> Dict[str, Any]:
        """
        Evaluate key fairness metrics for all protected attributes.

        Args:
            y_true: Ground truth labels.
            y_pred: Predicted class labels.
            y_prob: Predicted probabilities.
            X_protected: DataFrame containing protected attributes.

        Returns:
            Dictionary summarizing fairness metrics by attribute.
        """
        results = {}

        for attr in self.protected_attributes:
            group = X_protected[attr]
            results[attr] = {
                "demographic_parity": demographic_parity(y_true, y_pred, group),
                "equalized_odds": equalized_odds(y_true, y_pred, group),
                "equalized_opportunity": equalized_opportunity(y_true, y_pred, group),
                "calibration_difference": calibration_difference(y_true, y_prob, group)
            }

        return results
    
    def generate_fairness_report(self, fairness_results: Dict[str, Any]) -> str:
        """
        Generate a textual report summarizing fairness metrics.

        Args:
            fairness_results: Dictionary of fairness metrics by attribute.

        Returns:
            Formatted report string.
        """
        report_lines = ["Fairness Evaluation Report", "==========================="]

        for attr, metrics in fairness_results.items():
            report_lines.append(f"\nAttribute: {attr}")
            for metric, value in metrics.items():
                report_lines.append(f"  {metric}: {value:.4f}")

        return "\n".join(report_lines)
