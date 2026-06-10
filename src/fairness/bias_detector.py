"""
Bias Detector Module for Project Nova
=====================================

Detects potential bias and calculates fairness metrics in credit scoring models
and datasets.

Team: Professional Winners
Members: Aryan Singh, Arnavv Agnihotri
College: Birla Institute of Technology, Mesra
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Optional
from sklearn.metrics import confusion_matrix

class BiasDetector:
    def __init__(self, protected_attributes: List[str]):
        """
        Initialize BiasDetector with protected attributes.

        Args:
            protected_attributes: List of feature names representing protected groups.
        """
        self.protected_attributes = protected_attributes

    def demographic_parity_difference(self, y_true: pd.Series, y_pred: pd.Series, group: pd.Series) -> float:
        """
        Calculate demographic parity difference.

        Args:
            y_true: True target labels.
            y_pred: Predicted labels.
            group: Group membership attribute.

        Returns:
            Absolute difference in positive prediction rates between groups.
        """
        groups = group.unique()
        if len(groups) != 2:
            raise ValueError("Demographic parity requires exactly 2 groups.")

        rates = []
        for g in groups:
            idx = group == g
            positive_rate = y_pred[idx].mean()
            rates.append(positive_rate)
        return abs(rates[0] - rates[1])

    def equalized_odds_difference(self, y_true: pd.Series, y_pred: pd.Series, group: pd.Series) -> float:
        """
        Calculate equalized odds difference.

        Args:
            y_true: True target labels.
            y_pred: Predicted labels.
            group: Group membership attribute.

        Returns:
            Maximum absolute difference in true positive and false positive rates between groups.
        """
        groups = group.unique()
        if len(groups) != 2:
            raise ValueError("Equalized odds requires exactly 2 groups.")

        tpr = []
        fpr = []
        for g in groups:
            idx = group == g
            tn, fp, fn, tp = confusion_matrix(y_true[idx], y_pred[idx]).ravel()
            tpr.append(tp / (tp + fn) if (tp + fn) > 0 else 0)
            fpr.append(fp / (fp + tn) if (fp + tn) > 0 else 0)

        tpr_diff = abs(tpr[0] - tpr[1])
        fpr_diff = abs(fpr[0] - fpr[1])
        return max(tpr_diff, fpr_diff)

    def equalized_opportunity_difference(self, y_true: pd.Series, y_pred: pd.Series, group: pd.Series) -> float:
        """
        Calculate equalized opportunity difference.

        Args:
            y_true: True target labels.
            y_pred: Predicted labels.
            group: Group membership attribute.

        Returns:
            Absolute difference in true positive rates between groups.
        """
        groups = group.unique()
        if len(groups) != 2:
            raise ValueError("Equalized opportunity requires exactly 2 groups.")

        tpr = []
        for g in groups:
            idx = group == g
            tn, fp, fn, tp = confusion_matrix(y_true[idx], y_pred[idx]).ravel()
            tpr.append(tp / (tp + fn) if (tp + fn) > 0 else 0)

        return abs(tpr[0] - tpr[1])

    def calculate_statistics(self, y_true: pd.Series, y_pred: pd.Series, group: pd.Series) -> Dict[str, float]:
        """
        Calculate all major fairness statistics for a given protected group.

        Args:
            y_true: True target labels.
            y_pred: Predicted labels.
            group: Group membership attribute.

        Returns:
            Dictionary with demographic parity, equalized odds, and equalized opportunity differences.
        """
        dp_diff = self.demographic_parity_difference(y_true, y_pred, group)
        eo_diff = self.equalized_odds_difference(y_true, y_pred, group)
        eoportun_diff = self.equalized_opportunity_difference(y_true, y_pred, group)

        return {
            "demographic_parity_difference": dp_diff,
            "equalized_odds_difference": eo_diff,
            "equalized_opportunity_difference": eoportun_diff
        }
