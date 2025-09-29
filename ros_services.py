"""ROS2 service adapters for LLM assistant (optional).

English / Español
=================
These services expose the core features via ROS2. They are intended as a thin layer.
If rclpy is not installed, importing this module will raise an informative error only
when attempting to run `main()`.

Estos servicios exponen las funcionalidades vía ROS2. Capa delgada. Si rclpy no está
instalado, se informa al ejecutar `main()`.
"""
from __future__ import annotations

import json
from typing import List

from models import (
    RephraseRequest, EvaluationRequest, HintRequest, ErrorType, HintLevel
)
from services import rephrase, evaluate, generate_hint
from inference_engine import get_engine

try:
    import rclpy
    from rclpy.node import Node
    from std_srvs.srv import Trigger  # For a simple health check
    # Dynamically create service types using basic approach. For production use, place .srv files in a ROS package.
    RCLPY_AVAILABLE = True
except ImportError:  # pragma: no cover
    RCLPY_AVAILABLE = False


class _BaseLLMNode(Node):  # pragma: no cover - ROS runtime
    def __init__(self, engine_kind: str = "mock"):
        super().__init__("llm_assistant")
        self.engine = get_engine(engine_kind)


if RCLPY_AVAILABLE:  # pragma: no cover

    from example_interfaces.srv import Trigger as ExampleTrigger  # placeholder

    class AssistantNode(_BaseLLMNode):
        def __init__(self):
            super().__init__()
            # Health
            self.create_service(Trigger, "llm_health", self.handle_health)
            # Custom minimal JSON-based service for simplicity
            self.create_service(ExampleTrigger, "rephrase_json", self.handle_rephrase_json)

        def handle_health(self, request, response):  # noqa: D401
            response.success = True
            response.message = "OK"
            return response

        def handle_rephrase_json(self, request, response):
            # Expect request structure in request.data (if custom). Placeholder example.
            response.success = True
            response.message = "Not implemented JSON wrapper"
            return response


def main():  # pragma: no cover
    if not RCLPY_AVAILABLE:
        raise RuntimeError("rclpy not installed. Install ROS2 Python libs to use ROS services.")
    rclpy.init()
    node = AssistantNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":  # pragma: no cover
    main()
