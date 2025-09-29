import unittest
from services import evaluate, generate_hint
from models import EvaluationRequest, HintRequest, ErrorType, HintLevel


class TestFormattingAndEdges(unittest.TestCase):
    def test_feedback_contains_markdown(self):
        req = EvaluationRequest(question="Q", answer="malo", expected="bueno correcto")
        resp = evaluate(req)
        # Should contain bold tags for types
        if resp.errors:
            self.assertIn("**", resp.markdown_feedback)

    def test_hint_level_1_uses_italics(self):
        req = HintRequest(question="Q", answer="A", expected="B C", error_type=ErrorType.GRAMMATICAL, level=HintLevel.LEVEL1)
        resp = generate_hint(req)
        self.assertIn("__", resp.hint)

    def test_hint_level_5_almost_full(self):
        req = HintRequest(question="Q", answer="A", expected="Está en la mesa", error_type=ErrorType.NOT_SPECIFIC, level=HintLevel.LEVEL5)
        resp = generate_hint(req)
        self.assertTrue(resp.hint.startswith("**"))
        self.assertTrue(resp.hint.endswith("..."))


if __name__ == '__main__':
    unittest.main()
