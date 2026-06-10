"""
Ensemble Models for Project Nova
===============================

Voting and stacking ensemble methods to combine base credit scoring models.

Team: Professional Winners
Members: Aryan Singh, Arnavv Agnihotri
College: Birla Institute of Technology, Mesra
"""

from sklearn.ensemble import VotingClassifier
import joblib


class EnsembleModel:
    def __init__(self, estimators, voting='soft', weights=None):
        """
        Create ensemble model.

        Args:
            estimators (list): List of ('name', model) tuples
            voting (str): 'soft' or 'hard' voting
            weights (list or None): Weights for soft voting
        """
        self.model = VotingClassifier(estimators=estimators, voting=voting, weights=weights)

    def fit(self, X, y):
        self.model.fit(X, y)

    def predict(self, X):
        return self.model.predict(X)

    def predict_proba(self, X):
        if hasattr(self.model, "predict_proba"):
            return self.model.predict_proba(X)[:, 1]
        else:
            raise NotImplementedError("Base estimators do not support predict_proba.")

    def save(self, file_path):
        joblib.dump(self.model, file_path)

    def load(self, file_path):
        self.model = joblib.load(file_path)
