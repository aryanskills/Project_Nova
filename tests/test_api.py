"""
Integration tests for API module in Project Nova
================================================

Tests API endpoints and prediction service functionality.

Team: Professional Winners
Members: Aryan Singh, Arnavv Agnihotri
College: Birla Institute of Technology, Mesra
"""

import unittest
from fastapi.testclient import TestClient
from src.api.app import app

class TestAPI(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_root_endpoint(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn("Welcome", response.json().get("message", ""))

    def test_health_check(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json().get("status"), "healthy")

    def test_predict_endpoint(self):
        # Example input matching your model input features
        test_input = {
            "features": [5000.0, 25, 4.5, 0.9, 12]
        }
        response = self.client.post("/predict", json=test_input)
        self.assertEqual(response.status_code, 200)
        self.assertIn("prediction", response.json())
        self.assertIn("probability", response.json())

if __name__ == "__main__":
    unittest.main()
