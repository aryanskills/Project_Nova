"""
LIME Explainer Module for Project Nova
======================================

Provides LIME-based local interpretability for credit scoring model predictions.

Team: Professional Winners
Members: Aryan Singh, Arnavv Agnihotri
College: Birla Institute of Technology, Mesra
"""

import lime
from lime import lime_tabular
import numpy as np
import pandas as pd
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class LIMEExplainer:
    def __init__(self, training_data, feature_names=None, class_names=None, mode='classification'):
        """
        Initialize LIME explainer.

        Args:
            training_data: Training data used to initialize the explainer (numpy array or DataFrame).
            feature_names: List of feature names.
            class_names: List of class names.
            mode: 'classification' or 'regression'.
        """
        if isinstance(training_data, pd.DataFrame):
            training_data = training_data.values
        self.explainer = lime_tabular.LimeTabularExplainer(
            training_data,
            feature_names=feature_names,
            class_names=class_names,
            mode=mode
        )
        logger.info("Initialized LIME explainer.")

    def explain_instance(self, model_predict_fn, instance, num_features=10, top_labels=1):
        """
        Explain a single instance prediction.

        Args:
            model_predict_fn: Function that takes numpy array and returns prediction probabilities.
            instance: Single instance to explain (numpy array or 1D DataFrame).
            num_features: Number of features to include in explanation.
            top_labels: Number of top labels to explain.

        Returns:
            LIME explanation object.
        """
        if isinstance(instance, pd.DataFrame):
            instance = instance.values[0]
        explanation = self.explainer.explain_instance(
            instance,
            model_predict_fn,
            num_features=num_features,
            top_labels=top_labels
        )
        return explanation

    def show_in_notebook(self, explanation):
        """
        Display LIME explanation in Jupyter Notebook.

        Args:
            explanation: LIME explanation object.
        """
        try:
            from IPython.display import display
            display(explanation.as_list())
        except ImportError:
            logger.warning("IPython not installed; cannot display explanation in notebook.")

    def save_explanation_html(self, explanation, filepath):
        """
        Save the LIME explanation visualization to an HTML file.

        Args:
            explanation: LIME explanation object.
            filepath: Path to save the HTML file.
        """
        explanation.save_to_file(filepath)
        logger.info(f"LIME explanation saved to {filepath}")
