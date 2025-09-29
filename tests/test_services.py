import unittest

from inference_engine import get_engine
from services import rephrase, evaluate, generate_hint
from models import (
    RephraseRequest, EvaluationRequest, HintRequest,
    ErrorType, HintLevel
)


class TestServices(unittest.TestCase):
    def setUp(self):
        self.engine = get_engine("mock")

    def test_rephrase_basic(self):
        req = RephraseRequest(sentence="El teléfono está en la mesa", n_alternatives=3)
        resp = rephrase(req, self.engine)
        self.assertGreaterEqual(len(resp.alternatives), 1)
        self.assertLessEqual(len(resp.alternatives), 3)
        # Ensure banned filtering
        req2 = RephraseRequest(sentence="El teléfono está en la mesa", banned=[resp.alternatives[0].text], n_alternatives=3)
        resp2 = rephrase(req2, self.engine)
        self.assertNotIn(req2.banned[0], [a.text for a in resp2.alternatives])

    def test_evaluate_correct(self):
        req = EvaluationRequest(question="¿Dónde está el teléfono?", answer="En la mesa", expected="Está en la mesa")
        resp = evaluate(req)
        self.assertTrue(resp.is_correct)
        self.assertEqual(resp.errors, [])
        self.assertIn("Bien", resp.markdown_feedback)

    def test_evaluate_incorrect(self):
        req = EvaluationRequest(question="¿Dónde está el teléfono?", answer="En la sala", expected="Está en la mesa")
        resp = evaluate(req)
        self.assertFalse(resp.is_correct)
        self.assertGreaterEqual(len(resp.errors), 1)

    def test_hint_levels(self):
        base = dict(question="Q", answer="A", expected="Está en la mesa")
        # Level 1 should use italics
        h1 = generate_hint(HintRequest(**base, error_type=ErrorType.NOT_SPECIFIC, level=HintLevel.LEVEL1))
        self.assertIn("__", h1.hint)
        # Level 3 should start bold first token and not contain italics by default
        h3 = generate_hint(HintRequest(**base, error_type=ErrorType.NOT_SPECIFIC, level=HintLevel.LEVEL3))
        self.assertTrue(h3.hint.startswith("**"))


if __name__ == "__main__":
    unittest.main()
