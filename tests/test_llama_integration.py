import os
import unittest

from inference_engine import get_engine
from services import rephrase
from models import RephraseRequest


class TestLlamaIntegration(unittest.TestCase):
    def test_llama_generate_or_skip(self):
        # Try to use llama engine. Skip if model missing or package not installed.
        try:
            engine = get_engine("llama")
            text = engine.generate("Prueba corta", max_tokens=16)
        except Exception as e:
            self.skipTest(f"Skipping llama integration: {e}")
            return
        self.assertIsInstance(text, str)
        # End-to-end rephrase with llama backend
        req = RephraseRequest(sentence="El teléfono está en la mesa", n_alternatives=2)
        resp = rephrase(req, engine)
        self.assertGreaterEqual(len(resp.alternatives), 1)


if __name__ == "__main__":
    unittest.main()
