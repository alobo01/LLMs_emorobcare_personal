import unittest
from prompt import render_prompt

class TestPrompts(unittest.TestCase):
    def test_rephrase_prompt_renders(self):
        out = render_prompt("rephrase_prompt", {"sentence": "Hola", "banned_joined": "(ninguna)", "max_alternatives": 3})
        self.assertIn("Tarea:", out)
        self.assertIn("Hola", out)

    def test_evaluation_prompt_renders(self):
        out = render_prompt("evaluation_prompt", {"question":"Q","answer":"A","expected":"E"})
        self.assertIn("JSON", out)

    def test_hint_prompt_renders(self):
        out = render_prompt("hint_prompt", {"question":"Q","answer":"A","expected":"E","level":3,"error_type":"not_specific"})
        self.assertIn("Nivel", out) or self.assertIn("nivel", out)

if __name__ == '__main__':
    unittest.main()
