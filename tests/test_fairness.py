"""
Unit tests for fairness modules in Project Nova
================================================

Tests for:
- bias_detector.py
- fairness_metrics.py (using functions, not classes)
- bias_mitigator.py
- fairness_evaluator.py

Team: Professional Winners
Members: Aryan Singh, Arnavv Agnihotri
College: Birla Institute of Technology, Mesra
"""

import unittest
import pandas as pd
import numpy as np
from src.fairness import bias_detector, bias_mitigator, fairness_evaluator
from src.fairness.fairness_metrics import demographic_parity, equalized_odds, equalized_opportunity, calibration_difference

class TestFairness(unittest.TestCase):
    def setUp(self):
        # Prepare synthetic data
        self.y_true = pd.Series([0, 1, 0, 1, 1, 0])
        self.y_pred = np.array([0, 1, 0, 0, 1, 1])
        self.y_prob = np.array([0.2, 0.8, 0.3, 0.4, 0.7, 0.6])
        self.protected_group = pd.Series([0, 0, 1, 1, 0, 1])

    def test_bias_detector_detect_bias(self):
        detector = bias_detector.BiasDetector(protected_attributes=['gender'])
        result = detector.detect_bias(self.y_true, self.y_pred, protected_data=pd.DataFrame({
            'gender': self.protected_group
        }))
        self.assertIsInstance(result, dict)

    def test_demographic_parity(self):
        dp = demographic_parity(self.y_true, self.y_pred, self.protected_group)
        self.assertIsInstance(dp, float)

    def test_equalized_odds(self):
        eo = equalized_odds(self.y_true, self.y_pred, self.protected_group)
        self.assertIsInstance(eo, float)

    def test_equalized_opportunity(self):
        eo_opp = equalized_opportunity(self.y_true, self.y_pred, self.protected_group)
        self.assertIsInstance(eo_opp, float)

    def test_calibration_difference(self):
        cal_diff = calibration_difference(self.y_true, self.y_prob, self.protected_group)
        self.assertIsInstance(cal_diff, float)

    def test_bias_mitigator_reweighting(self):
        mitigator = bias_mitigator.BiasMitigator(strategy='reweighting', protected_attributes=['gender'])
        fit_params = mitigator.fit(self.y_true, pd.DataFrame({'gender': self.protected_group}))
        self.assertIn('sample_weights', fit_params)

    def test_fairness_evaluator(self):
        evaluator = fairness_evaluator.FairnessEvaluator(protected_attributes=['gender'])
        results = evaluator.evaluate_fairness(self.y_true, self.y_pred, self.y_prob, pd.DataFrame({'gender': self.protected_group}))
        self.assertIsInstance(results, dict)

if __name__ == "__main__":
    unittest.main()
