"""CLI & (optional) ROS interface entry point.

English / Español
=================
Provides a command line interface for rephrasing, evaluation and hint generation.
ROS2 service stubs are included (if rclpy is installed) but remain optional.

Provee una interfaz de línea de comandos para reformulación, evaluación y pistas.
Incluye stubs de servicios ROS2 (si rclpy está instalado) pero son opcionales.
"""
from __future__ import annotations

import argparse
import json
from typing import Any, Dict

from models import (
	RephraseRequest, EvaluationRequest, HintRequest,
	ErrorType, HintLevel, to_serializable,
	RephrasingEvaluationRequest, HintsEvaluationRequest,
)
from inference_engine import get_engine
from config_loader import get_default_engine, get_default_eval_engine
from services import rephrase, evaluate, generate_hint, evaluate_rephrasing_output, evaluate_hint_output, set_reasoning_mode
from logging_utils import setup_logging
import logging


def _safe_get_engine(kind: str) -> Any:
	try:
		return get_engine(kind)
	except Exception as e:
		logging.getLogger("cli").warning("Engine '%s' failed to init (%s); falling back to 'mock'", kind, e)
		return get_engine("mock")


def _engine_from_args(args) -> Any:
	kind = args.engine or get_default_engine() or "mock"
	return _safe_get_engine(kind)

def _eval_engine_from_args(args) -> Any:
	kind = getattr(args, "eval_engine", None) or get_default_eval_engine() or args.engine or get_default_engine() or "mock"
	return _safe_get_engine(kind)


def cmd_rephrase(args) -> Dict[str, Any]:
	engine = _engine_from_args(args)
	req = RephraseRequest(sentence=args.sentence, banned=args.banned or [], n_alternatives=args.n)
	try:
		resp = rephrase(req, engine, debug=DEBUG_MODE)
	except Exception as e:
		# Fallback to mock if llama backend not available at runtime
		eng_name = (args.engine or get_default_engine() or "").lower()
		logging.getLogger("cli").warning("Rephrase failed with engine '%s' (%s); retrying with 'mock'", eng_name or "default", e)
		fallback = _safe_get_engine("mock")
		resp = rephrase(req, fallback, debug=DEBUG_MODE)
	return to_serializable(resp)


def cmd_evaluate(args) -> Dict[str, Any]:
	req = EvaluationRequest(question=args.question, answer=args.answer, expected=args.expected)
	resp = evaluate(req, debug=DEBUG_MODE)
	return to_serializable(resp)


def cmd_hint(args) -> Dict[str, Any]:
	req = HintRequest(
		question=args.question,
		answer=args.answer,
		expected=args.expected,
		error_type=ErrorType(args.error_type),
		level=HintLevel(int(args.level)),
	)
	resp = generate_hint(req, debug=DEBUG_MODE)
	return to_serializable(resp)


def cmd_evaluate_rephrasing(args) -> Dict[str, Any]:
	engine = _eval_engine_from_args(args)
	req = RephrasingEvaluationRequest(
		original_sentence=args.original,
		banned=args.banned or [],
		alternatives=args.alternatives,
	)
	resp = evaluate_rephrasing_output(req, engine)
	return to_serializable(resp)


def cmd_evaluate_hint(args) -> Dict[str, Any]:
	engine = _eval_engine_from_args(args)
	req = HintsEvaluationRequest(
		question=args.question,
		expected_answer=args.expected,
		error_type=ErrorType(args.error_type),
		hint_level=HintLevel(int(args.level)),
		generated_hint=args.hint,
	)
	resp = evaluate_hint_output(req, engine)
	return to_serializable(resp)


def build_parser() -> argparse.ArgumentParser:
	p = argparse.ArgumentParser(description="LLM Assistant CLI / CLI Asistente LLM")
	p.add_argument("--engine", default=None, help="Engine kind: mock|tensorrt|llama|llamaconda|ollama (default from config)")
	p.add_argument("--eval-engine", dest="eval_engine", help="Evaluator engine (defaults to --engine)")
	p.add_argument("--debug", action="store_true", help="Enable debug mode: print prompts and raw outputs")
	p.add_argument("--reasoning", action="store_true", help="Enable reasoning: inject /think directive into system prompt")
	sub = p.add_subparsers(dest="command", required=True)

	sp = sub.add_parser("rephrase", help="Generate rephrased alternatives")
	sp.add_argument("-s", "--sentence", required=True, help="Sentence to rephrase")
	sp.add_argument("-b", "--banned", "--avoid", nargs="*", help="Banned alternatives")
	sp.add_argument("-n", "--n", "--n_options", type=int, default=5, help="Number of alternatives")
	sp.set_defaults(func=cmd_rephrase)

	se = sub.add_parser("evaluate", help="Evaluate an answer")
	se.add_argument("-q", "--question", required=True)
	se.add_argument("-a", "--answer", "--student_answer", required=True)
	se.add_argument("-e", "--expected", "--expected_answer", required=True)
	se.set_defaults(func=cmd_evaluate)

	sh = sub.add_parser("hint", help="Generate hint")
	sh.add_argument("question")
	sh.add_argument("answer")
	sh.add_argument("expected")
	sh.add_argument("error_type", choices=[e.value for e in ErrorType])
	sh.add_argument("level", type=int, choices=[1,2,3,4,5])
	sh.set_defaults(func=cmd_hint)

	sevalr = sub.add_parser("evaluate_rephrasing", help="Evaluate rephrasing output")
	sevalr.add_argument("--original", required=True, help="Original sentence")
	sevalr.add_argument("--banned", nargs="*", help="Banned words")
	sevalr.add_argument("--alternatives", nargs="*", required=True, help="Generated alternatives")
	sevalr.set_defaults(func=cmd_evaluate_rephrasing)

	sevalh = sub.add_parser("evaluate_hint", help="Evaluate hint output")
	sevalh.add_argument("--question", required=True)
	sevalh.add_argument("--expected", required=True)
	sevalh.add_argument("--error_type", required=True, choices=[e.value for e in ErrorType])
	sevalh.add_argument("--level", type=int, required=True, choices=[1,2,3,4,5])
	sevalh.add_argument("--hint", required=True, help="Generated hint")
	sevalh.set_defaults(func=cmd_evaluate_hint)

	return p


# Global debug flag set by CLI
DEBUG_MODE = False
REASONING_MODE = False


def main(argv: list[str] | None = None) -> int:
	# Parse first to respect --debug for logging level override
	parser = build_parser()
	args = parser.parse_args(argv)
	setup_logging("debug" if getattr(args, "debug", False) else None)
	# Set global debug
	global DEBUG_MODE
	DEBUG_MODE = bool(getattr(args, "debug", False))
	global REASONING_MODE
	REASONING_MODE = bool(getattr(args, "reasoning", False))
	# propagate into services layer
	set_reasoning_mode(REASONING_MODE)
	logging.getLogger("cli").info("engine=%s eval_engine=%s debug=%s reasoning=%s", args.engine or get_default_engine() or "mock", args.eval_engine or get_default_eval_engine() or args.engine or get_default_engine() or "mock", DEBUG_MODE, REASONING_MODE)
	data = args.func(args)
	print(json.dumps(data, ensure_ascii=False, indent=2))
	return 0


if __name__ == "__main__":  # pragma: no cover
	raise SystemExit(main())

