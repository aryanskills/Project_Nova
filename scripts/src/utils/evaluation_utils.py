"""
Evaluation Utils Module for Project Nova
=======================================

Utility functions to calculate model evaluation metrics such as
ROC AUC, accuracy, precision, recall, F1-score, and generate evaluation reports.

Team: Professional Winners
Members: Aryan Singh, Arnavv Agnihotri
College: Birla Institute of Technology, Mesra
"""

from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, f1_score

class EvaluationUtils:
    @staticmethod
    def calculate_metrics(y_true, y_pred, y_prob=None):
        """
        Calculate common classification metrics.

        Args:
            y_true: True labels.
            y_pred: Predicted class labels.
            y_prob: Predicted probabilities for positive class (optional).

        Returns:
            Dictionary of metric name to score.
        """
        metrics = dict()
        metrics['accuracy'] = accuracy_score(y_true, y_pred)
        metrics['precision'] = precision_score(y_true, y_pred, zero_division=0)
        metrics['recall'] = recall_score(y_true, y_pred, zero_division=0)
        metrics['f1_score'] = f1_score(y_true, y_pred, zero_division=0)

        if y_prob is not None:
            metrics['roc_auc'] = roc_auc_score(y_true, y_prob)
        else:
            metrics['roc_auc'] = None

        return metrics

    @staticmethod
    def print_metrics(metrics_dict):
        """
        Print evaluation metrics in a readable format.

        Args:
            metrics_dict: Dictionary of metric name to score.
        """
        print("Evaluation Metrics:")
        for k, v in metrics_dict.items():
            if v is not None:
                print(f"  {k}: {v:.4f}")
            else:
                print(f"  {k}: Not provided")
