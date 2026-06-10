"""
Fairness Metrics Module for Project Nova
========================================

Defines functions to calculate various fairness metrics for credit scoring models.

Team: Professional Winners
Members: Aryan Singh, Arnavv Agnihotri
College: Birla Institute of Technology, Mesra
"""

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

def demographic_parity(y_true: pd.Series, y_pred: np.ndarray, protected_group: pd.Series) -> float:
    """
    Calculate demographic parity difference.

    Args:
        y_true: True labels.
        y_pred: Predicted labels.
        protected_group: Binary group membership (0 or 1).

    Returns:
        Absolute difference in positive prediction rates between groups.
    """
    group0 = protected_group == 0
    group1 = protected_group == 1

    ppr0 = y_pred[group0].mean()
    ppr1 = y_pred[group1].mean()

    return abs(ppr0 - ppr1)

def equalized_odds(y_true: pd.Series, y_pred: np.ndarray, protected_group: pd.Series) -> float:
    """
    Calculate equalized odds difference.

    Args:
        y_true: True labels.
        y_pred: Predicted labels.
        protected_group: Binary group membership (0 or 1).

    Returns:
        Maximum absolute difference in TPR and FPR between groups.
    """
    group0 = protected_group == 0
    group1 = protected_group == 1

    tn0, fp0, fn0, tp0 = confusion_matrix(y_true[group0], y_pred[group0]).ravel()
    tn1, fp1, fn1, tp1 = confusion_matrix(y_true[group1], y_pred[group1]).ravel()

    tpr_diff = abs(tp0 / (tp0 + fn0) - tp1 / (tp1 + fn1))
    fpr_diff = abs(fp0 / (fp0 + tn0) - fp1 / (fp1 + tn1))

    return max(tpr_diff, fpr_diff)

def equalized_opportunity(y_true: pd.Series, y_pred: np.ndarray, protected_group: pd.Series) -> float:
    """
    Calculate equalized opportunity difference.

    Args:
        y_true: True labels.
        y_pred: Predicted labels.
        protected_group: Binary group membership (0 or 1).

    Returns:
        Absolute difference in true positive rates between groups.
    """
    group0 = protected_group == 0
    group1 = protected_group == 1

    tn0, fp0, fn0, tp0 = confusion_matrix(y_true[group0], y_pred[group0]).ravel()
    tn1, fp1, fn1, tp1 = confusion_matrix(y_true[group1], y_pred[group1]).ravel()

    tpr_diff = abs(tp0 / (tp0 + fn0) - tp1 / (tp1 + fn1))

    return tpr_diff

def calibration_difference(y_true: pd.Series, y_prob: np.ndarray, protected_group: pd.Series, bins: int = 10) -> float:
    """
    Calculate calibration difference across protected groups.

    Args:
        y_true: True labels.
        y_prob: Predicted probability scores.
        protected_group: Binary group membership (0 or 1).
        bins: Number of probability bins.

    Returns:
        Maximum absolute difference in average predicted probability and actual rate between groups.
    """
    group0 = protected_group == 0
    group1 = protected_group == 1

    def compute_calibration(y_t, y_p):
        bins_edges = np.linspace(0, 1, bins + 1)
        bin_ids = np.digitize(y_p, bins_edges) - 1
        bin_true = np.zeros(bins)
        bin_prob = np.zeros(bins)
        for i in range(bins):
            mask = bin_ids == i
            if np.sum(mask) > 0:
                bin_true[i] = np.mean(y_t[mask])
                bin_prob[i] = np.mean(y_p[mask])
        return bin_true, bin_prob

    true0, prob0 = compute_calibration(y_true[group0], y_prob[group0])
    true1, prob1 = compute_calibration(y_true[group1], y_prob[group1])

    # Calculate calibration error as max over bins of absolute difference between groups
    calib_errors = np.abs((prob0 - true0) - (prob1 - true1))
    max_calib_diff = np.nanmax(calib_errors)

    return max_calib_diff
