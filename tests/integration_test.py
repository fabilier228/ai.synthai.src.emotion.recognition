import importlib
import sys
import types
import unittest

from fastapi.testclient import TestClient


def _mock_classify_text(texts, return_probs=False, threshold=None):
    if isinstance(texts, list):
        if return_probs:
            return [{"label": "positive", "probs": [0.1, 0.9]} for _ in texts]
        return ["positive" for _ in texts]

    if return_probs:
        return {"label": "positive", "probs": [0.1, 0.9]}
    return "positive"


class EmotionApiIntegrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fake_classifier_module = types.ModuleType("emotion_classifier")
        fake_classifier_module.classify_text = _mock_classify_text
        sys.modules["emotion_classifier"] = fake_classifier_module

        main_module = importlib.import_module("main")
        cls.client = TestClient(main_module.app)

    def test_health_endpoint_should_return_ok(self):
        response = self.client.get("/health")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "ok")

    def test_root_endpoint_should_return_service_metadata(self):
        response = self.client.get("/")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["service"], "Emotion Recognition API")
        self.assertEqual(response.json()["status"], "healthy")

    def test_detect_emotion_should_return_label(self):
        response = self.client.post(
            "/detect_emotion",
            json={"text": "I feel great today", "return_probs": True},
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["label"], "positive")
        self.assertIn("probs", response.json())

    def test_detect_emotion_without_probs_should_return_label_only(self):
        response = self.client.post(
            "/detect_emotion",
            json={"text": "Simple text", "return_probs": False},
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["label"], "positive")
        self.assertIsNone(response.json()["probs"])

    def test_detect_emotion_with_empty_text_should_return_error(self):
        response = self.client.post(
            "/detect_emotion",
            json={"text": "   ", "return_probs": False},
        )

        self.assertEqual(response.status_code, 500)
        self.assertIn("Text cannot be empty", response.json()["detail"])

    def test_detect_emotion_batch_should_return_results(self):
        response = self.client.post(
            "/detect_emotion_batch",
            json={"texts": ["Hello", "Bye"], "return_probs": False},
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["results"], ["positive", "positive"])

    def test_detect_emotion_batch_with_probs_should_return_probability_payload(self):
        response = self.client.post(
            "/detect_emotion_batch",
            json={"texts": ["Hello", "Bye"], "return_probs": True},
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(response.json()["results"]), 2)
        self.assertEqual(response.json()["results"][0]["label"], "positive")
        self.assertIn("probs", response.json()["results"][0])

    def test_detect_emotion_batch_with_empty_list_should_return_error(self):
        response = self.client.post(
            "/detect_emotion_batch",
            json={"texts": [], "return_probs": False},
        )

        self.assertEqual(response.status_code, 500)
        self.assertIn("Texts list cannot be empty", response.json()["detail"])


if __name__ == "__main__":
    unittest.main()
