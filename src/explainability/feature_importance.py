"""
Feature Importance Module for Project Nova
==========================================

Provides methods to calculate global feature importance using permutation
importance and other techniques.

Team: Professional Winners
Members: Aryan Singh, Arnavv Agnihotri
College: Birla Institute of Technology, Mesra
"""

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
import matplotlib.pyplot as plt
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class FeatureImportance:
    def __init__(self, model, scoring='roc_auc', n_repeats=10, random_state=42):
        """
        Initialize FeatureImportance evaluator.

        Args:
            model: Trained model with predict method.
            scoring: Scoring metric to use ('roc_auc', 'accuracy', etc.).
            n_repeats: Number of repetitions for permutation.
            random_state: Random seed for reproducibility.
        """
        self.model = model
        self.scoring = scoring
        self.n_repeats = n_repeats
        self.random_state = random_state
        self.importances_ = None
        self.importance_means_ = None
        self.importance_std_ = None
        self.feature_names_ = None

    def compute_importance(self, X, y):
        """
        Compute permutation feature importance.

        Args:
            X: Feature matrix (numpy array or DataFrame).
            y: True target values.

        Returns:
            DataFrame of feature importance scores.
        """
        result = permutation_importance(
            self.model, X, y, scoring=self.scoring, n_repeats=self.n_repeats,
            random_state=self.random_state
        )
        self.importances_ = result.importances
        self.importance_means_ = result.importances_mean
        self.importance_std_ = result.importances_std
        self.feature_names_ = X.columns if hasattr(X, 'columns') else [f"Feature_{i}" for i in range(X.shape[1])]

        importance_df = pd.DataFrame({
            'feature': self.feature_names_,
            'importance_mean': self.importance_means_,
            'importance_std': self.importance_std_
        }).sort_values(by='importance_mean', ascending=False)

        logger.info("Computed permutation feature importance.")
        return importance_df

    def plot_importances(self, importance_df, max_features=20):
        """
        Plot feature importances with error bars.

        Args:
            importance_df: DataFrame from compute_importance method.
            max_features: Number of top features to plot.
        """
        top_features = importance_df.head(max_features)
        plt.figure(figsize=(10, 6))
        plt.barh(top_features['feature'][::-1], top_features['importance_mean'][::-1],
                 xerr=top_features['importance_std'][::-1], align='center', alpha=0.7)
        plt.xlabel('Mean Importance')
        plt.title('Top Feature Importances (Permutation)')
        plt.tight_layout()
        plt.show()
