"""
Integration tests for API module in Project Nova
================================================

Tests API endpoints, validation, authentication, and prediction service.

Team: Professional Winners
Members: Aryan Singh, Arnavv Agnihotri
College: Birla Institute of Technology, Mesra
"""

import os
import unittest
from fastapi.testclient import TestClient
from src.api.app import app

SAMPLE_PAYLOAD = {
    "account_age_months": 24,
    "monthly_earnings": 3200.0,
    "trip_frequency": 45,
    "avg_rating": 4.85,
    "completion_rate": 0.92,
    "avg_trip_distance": 7.5,
    "peak_hours_ratio": 0.45,
    "weekly_active_days": 6,
    "customer_complaints": 0,
    "bonus_earnings_ratio": 0.08,
    "partner_type": "driver",
    "vehicle_type": "car",
    "service_type": "GrabCar",
    "earnings_stability_score": 0.82,
    "customer_satisfaction_index": 0.90,
    "platform_engagement_score": 0.78,
    "risk_behavior_score": 0.12,
    "model_name": "logistic",
}


class TestAPI(unittest.TestCase):
    def test_root_endpoint(self):
        with TestClient(app) as client:
            response = client.get("/")
            self.assertEqual(response.status_code, 200)
            self.assertIn("Welcome", response.json().get("message", ""))

    def test_health_check(self):
        with TestClient(app) as client:
            response = client.get("/health")
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json().get("status"), "healthy")
            self.assertTrue(response.json().get("models_loaded"))

    def test_predict_logistic_with_explain(self):
        with TestClient(app) as client:
            response = client.post("/predict?explain=true", json=SAMPLE_PAYLOAD)
            self.assertEqual(response.status_code, 200)
            data = response.json()
            self.assertIn(data["prediction"], (0, 1))
            self.assertGreaterEqual(data["probability"], 0.0)
            self.assertLessEqual(data["probability"], 1.0)
            self.assertIn(data["risk_level"], ("low", "medium", "high"))
            self.assertEqual(data["model_used"], "LogisticRegression")
            self.assertIsInstance(data.get("explanations"), dict)

    def test_predict_randomforest_with_explain(self):
        payload = dict(SAMPLE_PAYLOAD, model_name="randomforest")
        with TestClient(app) as client:
            response = client.post("/predict?explain=true", json=payload)
            self.assertEqual(response.status_code, 200)
            data = response.json()
            self.assertEqual(data["model_used"], "RandomForest")
            self.assertIsInstance(data.get("explanations"), dict)

    def test_predict_validation_error(self):
        bad_payload = dict(SAMPLE_PAYLOAD, avg_rating=9.9)
        with TestClient(app) as client:
            response = client.post("/predict", json=bad_payload)
            self.assertEqual(response.status_code, 422)

    def test_api_key_enforcement(self):
        os.environ["NOVA_API_KEY"] = "test-secret"
        try:
            with TestClient(app) as client:
                unauth = client.post("/predict", json=SAMPLE_PAYLOAD)
                self.assertEqual(unauth.status_code, 401)
                auth = client.post(
                    "/predict",
                    json=SAMPLE_PAYLOAD,
                    headers={"X-API-Key": "test-secret"},
                )
                self.assertEqual(auth.status_code, 200)
        finally:
            os.environ.pop("NOVA_API_KEY", None)


if __name__ == "__main__":
    unittest.main()
