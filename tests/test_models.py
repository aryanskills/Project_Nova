"""
Unit tests for models in Project Nova
=====================================

Tests for:
- credit_scoring_models.py
- ensemble_model.py
- graph_neural_network.py
- model_trainer.py

Team: Professional Winners
Members: Aryan Singh, Arnavv Agnihotri
College: Birla Institute of Technology, Mesra
"""

import unittest
import numpy as np
import pandas as pd
from src.models import credit_scoring_models, ensemble_model, graph_neural_network, model_trainer

class TestModels(unittest.TestCase):

    def setUp(self):
        # Create sample feature matrix and labels
        self.X = pd.DataFrame({
            'feature1': [0.1, 0.4, 0.35, 0.8],
            'feature2': [1, 0, 1, 0]
        })
        self.y = pd.Series([0, 1, 0, 1])

    def test_logistic_regression_model(self):
        model = credit_scoring_models.LogisticRegressionModel()
        model.fit(self.X, self.y)
        preds = model.predict(self.X)
        self.assertEqual(len(preds), len(self.y))

    def test_random_forest_model(self):
        model = credit_scoring_models.RandomForestModel()
        model.fit(self.X, self.y)
        preds = model.predict(self.X)
        self.assertEqual(len(preds), len(self.y))

    def test_ensemble_model_predict(self):
        base_models = [
            credit_scoring_models.LogisticRegressionModel(),
            credit_scoring_models.RandomForestModel()
        ]
        ensemble = ensemble_model.EnsembleModel(base_models)
        ensemble.fit(self.X, self.y)
        preds = ensemble.predict(self.X)
        self.assertEqual(len(preds), len(self.y))

    def test_gnn_forward_pass(self):
        gnn = graph_neural_network.GraphNeuralNetwork()
        # Prepare dummy input tensor depending on your GNN implementation
        # Example placeholder:
        dummy_input = None
        try:
            output = gnn(dummy_input)
            self.assertIsNotNone(output)
        except Exception as e:
            self.fail(f"GNN forward pass failed: {e}")

if __name__ == "__main__":
    unittest.main()
