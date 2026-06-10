"""
Unit tests for data processing modules in Project Nova
=======================================================

Tests for:
- data_generator.py
- data_processor.py
- feature_engineer.py

Team: Professional Winners
Members: Aryan Singh, Arnavv Agnihotri
College: Birla Institute of Technology, Mesra
"""

import unittest
import pandas as pd
import numpy as np
from src.data import data_generator, data_processor, feature_engineer

class TestDataProcessing(unittest.TestCase):

    def setUp(self):
        # Setup minimal sample data for testing
        self.sample_data = pd.DataFrame({
            "age": [25, 30, 22],
            "income": [50000, 60000, 45000],
            "loan_amount": [10000, 12000, 9000],
            "defaulted": [0, 1, 0]
        })

    def test_data_generator_sample(self):
        df = data_generator.generate_sample_data(num_samples=5)
        self.assertIsInstance(df, pd.DataFrame)
        self.assertEqual(len(df), 5)
        self.assertIn('age', df.columns)

    def test_data_processor_clean_data(self):
        processed_df = data_processor.clean_data(self.sample_data)
        self.assertIsInstance(processed_df, pd.DataFrame)
        self.assertNotIn('unwanted_column', processed_df.columns)  # adjust based on actual cleaning

    def test_feature_engineer_create_features(self):
        features_df = feature_engineer.create_features(self.sample_data)
        self.assertIsInstance(features_df, pd.DataFrame)
        self.assertIn('income_to_loan_ratio', features_df.columns)  # example engineered feature

if __name__ == "__main__":
    unittest.main()
