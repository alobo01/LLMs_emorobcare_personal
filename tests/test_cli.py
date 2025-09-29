import json
import os
import subprocess
import sys
import unittest

class TestCLI(unittest.TestCase):
    def run_cli(self, args):
        cmd = [sys.executable, "main.py"] + args
        env = dict(**os.environ)
        env["PYTHONIOENCODING"] = "utf-8"
        out = subprocess.check_output(cmd, env=env)
        return json.loads(out.decode("utf-8"))

    def test_cli_rephrase(self):
        data = self.run_cli(["rephrase", "--sentence", "El teléfono está en la mesa", "-n", "2"])
        self.assertIn("alternatives", data)

    def test_cli_evaluate(self):
        data = self.run_cli(["evaluate", "--question", "¿Dónde está el teléfono?", "--answer", "En la mesa", "--expected", "Está en la mesa"])
        self.assertIn("is_correct", data)

    def test_inference_rephrase(self):
        data = self.run_cli(["--engine", "mock", "rephrase", "--sentence", "Quiero agua.", "--avoid", "Dame agua", "--n_options", "3"])
        self.assertIn("alternatives", data)
        self.assertEqual(len(data["alternatives"]), 3)

    def test_inference_evaluate(self):
        data = self.run_cli(["--engine", "mock", "evaluate", "--question", "¿Dónde está el libro?", "--student_answer", "En la mesa.", "--expected_answer", "El libro está en la mesa."])
        self.assertIn("is_correct", data)
        self.assertIn("errors", data)

if __name__ == "__main__":
    unittest.main()
