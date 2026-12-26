"""
Fairness Metrics Module for Project Nova
========================================

Defines functions to calculate fairness metrics across binary or multi-group
protected attributes for credit scoring models.

Team: Professional Winners
Members: Aryan Singh, Arnavv Agnihotri
College: Birla Institute of Technology, Mesra
"""

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix


def _group_masks(protected_group: pd.Series):
    groups = pd.Series(protected_group).dropna().unique()
    return [(g, (protected_group == g).to_numpy()) for g in groups if (protected_group == g).sum() > 0]


def demographic_parity(y_true: pd.Series, y_pred: np.ndarray, protected_group: pd.Series) -> float:
    """Maximum difference in positive prediction rates across protected groups."""
    y_pred_arr = np.asarray(y_pred)
    rates = [float(y_pred_arr[mask].mean()) for _, mask in _group_masks(protected_group)]
    if len(rates) < 2:
        return 0.0
    return float(max(rates) - min(rates))


def equalized_odds(y_true: pd.Series, y_pred: np.ndarray, protected_group: pd.Series) -> float:
    """Maximum difference in TPR and FPR across protected groups."""
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)
    tprs, fprs = [], []
    for _, mask in _group_masks(protected_group):
        tn, fp, fn, tp = confusion_matrix(y_true_arr[mask], y_pred_arr[mask], labels=[0, 1]).ravel()
        tprs.append(tp / (tp + fn) if (tp + fn) > 0 else 0.0)
        fprs.append(fp / (fp + tn) if (fp + tn) > 0 else 0.0)
    if len(tprs) < 2:
        return 0.0
    return float(max(max(tprs) - min(tprs), max(fprs) - min(fprs)))


def equalized_opportunity(y_true: pd.Series, y_pred: np.ndarray, protected_group: pd.Series) -> float:
    """Maximum difference in true positive rates across protected groups."""
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)
    tprs = []
    for _, mask in _group_masks(protected_group):
        tn, fp, fn, tp = confusion_matrix(y_true_arr[mask], y_pred_arr[mask], labels=[0, 1]).ravel()
        tprs.append(tp / (tp + fn) if (tp + fn) > 0 else 0.0)
    if len(tprs) < 2:
        return 0.0
    return float(max(tprs) - min(tprs))


def calibration_difference(y_true: pd.Series, y_prob: np.ndarray, protected_group: pd.Series, bins: int = 10) -> float:
    """Maximum difference in mean calibration gap across protected groups."""
    y_true_arr = np.asarray(y_true, dtype=float)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    gaps = []
    for _, mask in _group_masks(protected_group):
        gaps.append(abs(float(y_true_arr[mask].mean()) - float(y_prob_arr[mask].mean())))
    if len(gaps) < 2:
        return 0.0
    return float(max(gaps) - min(gaps))
