# inference_engine.py
# Implements a thin interface to TRT-LLM (placeholder here).
# All code and comments in English.

from typing import Any, Dict
import json

class InferenceEngine:
    def __init__(self):
        # Initialize TRT-LLM engine/session here.
        pass

    def generate(self, prompt: str) -> str:
        """
        Sends the prompt to the underlying LLM and returns raw text.
        NOTE: Replace this placeholder with actual TRT-LLM inference calls.
        """
        # Placeholder: in real code, call TensorRT-LLM bindings.
        return "{}"

    def generate_json(self, prompt: str) -> Dict[str, Any]:
        """
        Calls `generate` and attempts to parse JSON. If parsing fails,
        returns an empty structure with an error note.
        """
        raw = self.generate(prompt)
        try:
            return json.loads(raw)
        except Exception:
            return {"error": "Model did not return valid JSON", "raw": raw}
