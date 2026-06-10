"""
Bias Mitigator Module for Project Nova
======================================

Implements debiasing algorithms and preprocessing, in-processing,
and post-processing bias mitigation techniques.

Team: Professional Winners
Members: Aryan Singh, Arnavv Agnihotri
College: Birla Institute of Technology, Mesra
"""

import numpy as np
import pandas as pd
from typing import Optional, Dict, Any, Tuple

class BiasMitigator:
    def __init__(self, strategy: str = "reweighting", protected_attributes: Optional[list] = None):
        """
        Initialize bias mitigator with specified strategy.

        Args:
            strategy: Bias mitigation strategy. Options include 'reweighting', 'disparate_impact_remover',
                      'adversarial_debiasing', 'fairness_constraints', 'calibrated_equalized_odds', 
                      'reject_option_classification'.
            protected_attributes: List of protected attribute names to consider.
        """
        self.strategy = strategy
        self.protected_attributes = protected_attributes or []
    
    def fit(self, X: pd.DataFrame, y: pd.Series, sensitive_attrs: pd.DataFrame) -> Dict[str, Any]:
        """
        Fit the bias mitigation model or preprocessing method.

        Args:
            X: Feature DataFrame.
            y: Target series.
            sensitive_attrs: DataFrame with protected attributes.

        Returns:
            Fitted parameters or objects depending on strategy.
        """
        if self.strategy == "reweighting":
            return self._fit_reweighting(y, sensitive_attrs)
        # Placeholder for other strategies
        # elif self.strategy == "disparate_impact_remover":
        #     ...
        else:
            raise NotImplementedError(f"Strategy '{self.strategy}' not implemented.")
    
    def transform(self, X: pd.DataFrame, y: pd.Series, sensitive_attrs: pd.DataFrame, fit_params: Optional[Dict[str,Any]] = None) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Apply bias mitigation transformation to data.

        Args:
            X: Feature DataFrame.
            y: Target series.
            sensitive_attrs: DataFrame with protected attributes.
            fit_params: Parameters returned by fit() if applicable.

        Returns:
            Transformed features and target.
        """
        if self.strategy == "reweighting":
            return self._transform_reweighting(X, y, sensitive_attrs, fit_params)
        # Placeholder for other strategies
        else:
            raise NotImplementedError(f"Strategy '{self.strategy}' not implemented.")
    
    def _fit_reweighting(self, y: pd.Series, sensitive_attrs: pd.DataFrame) -> Dict[str, Any]:
        """
        Fit reweighting bias mitigator to compute sample weights for fairness.

        Args:
            y: Target series.
            sensitive_attrs: DataFrame with protected attributes.

        Returns:
            Dictionary with sample weights keyed by index.
        """
        df = sensitive_attrs.copy()
        df['target'] = y.values
        
        # Calculate probabilities P(A) and P(Y)
        p_a = df.groupby(list(self.protected_attributes)).size() / len(df)
        p_y = df['target'].value_counts() / len(df)
        
        # Calculate joint probability P(A,Y)
        p_ay = df.groupby(list(self.protected_attributes) + ['target']).size() / len(df)
        
        # Calculate weights: w = P(A)*P(Y) / P(A,Y)
        weights = {}
        for idx, row in df.iterrows():
            a_vals = tuple(row[attr] for attr in self.protected_attributes)
            y_val = row['target']
            p_a_val = p_a.loc[a_vals] if a_vals in p_a.index else 1e-6
            p_y_val = p_y.loc[y_val] if y_val in p_y.index else 1e-6
            p_ay_val = p_ay.loc[a_vals + (y_val,)] if (a_vals + (y_val,)) in p_ay.index else 1e-6
            weights[idx] = (p_a_val * p_y_val) / p_ay_val
        
        return {"sample_weights": pd.Series(weights)}
    
    def _transform_reweighting(self, X: pd.DataFrame, y: pd.Series, sensitive_attrs: pd.DataFrame, fit_params: Optional[Dict[str,Any]]) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Apply sample weights to address bias via reweighting.

        Args:
            X: Features
            y: Target
            sensitive_attrs: Protected attribute values
            fit_params: Dict with 'sample_weights' series

        Returns:
            X, y, and sample weights as a tuple (weights to be used during training)
        """
        sample_weights = fit_params.get("sample_weights") if fit_params else None
        
        if sample_weights is None:
            raise ValueError("Sample weights not provided for reweighting transform.")

        # Return weights for use in fit() of ML models
        return X, y, sample_weights
