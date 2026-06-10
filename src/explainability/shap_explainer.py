"""
SHAP Explainer Module for Project Nova
======================================

Provides SHAP-based interpretability for models to explain predictions
at global and local levels.

Team: Professional Winners
Members: Aryan Singh, Arnavv Agnihotri
College: Birla Institute of Technology, Mesra
"""

import shap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SHAPExplainer:
    def __init__(self, model, data_sample):
        """
        Initialize SHAP explainer.

        Args:
            model: Trained model compatible with SHAP.
            data_sample: Sample data (numpy array or pandas DataFrame) to build explainer.
        """
        self.model = model
        self.data_sample = data_sample

        # Initialize TreeExplainer if tree-based model, else KernelExplainer
        try:
            if hasattr(model, 'predict_proba'):
                self.explainer = shap.TreeExplainer(model)
            else:
                self.explainer = shap.KernelExplainer(model.predict_proba, data_sample)
            logger.info("Initialized SHAP explainer.")
        except Exception as e:
            logger.error(f"Error initializing SHAP explainer: {e}")
            raise

    def calculate_shap_values(self, X):
        """
        Calculate SHAP values for input data.

        Args:
            X: Input features (numpy array or DataFrame).

        Returns:
            SHAP values array
        """
        try:
            shap_values = self.explainer.shap_values(X)
            if isinstance(shap_values, list):
                shap_values = shap_values[1]  # For binary classification, take class 1
            return shap_values
        except Exception as e:
            logger.error(f"Error calculating SHAP values: {e}")
            raise

    def plot_summary(self, X, max_display=20):
        """
        Plot SHAP summary plot to visualize global feature importance.

        Args:
            X: Input features (numpy array or DataFrame).
            max_display: Maximum number of features to display.
        """
        shap_values = self.calculate_shap_values(X)
        shap.summary_plot(shap_values, X, max_display=max_display)

    def plot_dependence(self, X, feature):
        """
        Plot SHAP dependence plot for a specific feature.

        Args:
            X: Input features (numpy array or DataFrame).
            feature: Feature name or index to plot.
        """
        shap_values = self.calculate_shap_values(X)
        shap.dependence_plot(feature, shap_values, X)

    def explain_instance(self, X_instance):
        """
        Generate SHAP explanation values for a single instance.

        Args:
            X_instance: Single sample input, 1D array or DataFrame with one row.

        Returns:
            SHAP values for the instance.
        """
        shap_values = self.compute_shap_values_instance(X_instance)
        return shap_values

    def compute_shap_values_instance(self, X_instance):
        """
        Helper function to compute SHAP values for a single instance.

        Args:
            X_instance: Single sample input.

        Returns:
            SHAP values array.
        """
        try:
            shap_values = self.explainer.shap_values(X_instance)
            if isinstance(shap_values, list):
                shap_values = shap_values[1]  # binary classification
            return shap_values
        except Exception as e:
            logger.error(f"Error computing SHAP values for instance: {e}")
            raise
