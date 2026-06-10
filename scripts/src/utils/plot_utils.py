"""
Plot Utils Module for Project Nova
==================================

Common plotting functions for visualizing data, model metrics, and results.

Team: Professional Winners
Members: Aryan Singh, Arnavv Agnihotri
College: Birla Institute of Technology, Mesra
"""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

class PlotUtils:
    @staticmethod
    def plot_confusion_matrix(cm, labels=None, title='Confusion Matrix', cmap='Blues'):
        """
        Plot confusion matrix heatmap.

        Args:
            cm: Confusion matrix ndarray.
            labels: List of string labels for axes.
            title: Plot title.
            cmap: Matplotlib colormap.
        """
        plt.figure(figsize=(6,5))
        sns.heatmap(cm, annot=True, fmt='d', cmap=cmap, xticklabels=labels, yticklabels=labels)
        plt.ylabel('True label')
        plt.xlabel('Predicted label')
        plt.title(title)
        plt.show()

    @staticmethod
    def plot_roc_curve(fpr, tpr, auc_score, title='ROC Curve'):
        """
        Plot ROC curve given false positive rate and true positive rate.

        Args:
            fpr: False positive rates.
            tpr: True positive rates.
            auc_score: Area under the curve value.
            title: Plot title.
        """
        plt.figure(figsize=(6,5))
        plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {auc_score:.3f})')
        plt.plot([0,1], [0,1], color='navy', lw=2, linestyle='--')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(title)
        plt.legend(loc='lower right')
        plt.show()
