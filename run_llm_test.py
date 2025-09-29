"""Run an end-to-end test using the llama engine (or mock fallback) and save markdown results.

Usage:
  python run_llm_test.py
"""
from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path

from inference_engine import get_engine
from services import rephrase, evaluate, generate_hint
from models import RephraseRequest, EvaluationRequest, HintRequest, ErrorType, HintLevel

RESULT_FILE = Path("LLM_TEST_RESULT.md")

def main():
    engine_kind = "llama"
    try:
        engine = get_engine(engine_kind)
        # Probe llama engine by attempting a tiny generation (will raise if model missing)
        probe = engine.generate("Prueba corta")
        engine_used = engine_kind
    except Exception as e:  # fallback to mock
        engine_used = f"mock (fallback due to: {e.__class__.__name__}: {e})"
        engine = get_engine("mock")

    re_req = RephraseRequest(sentence="El teléfono está en la mesa", n_alternatives=3)
    re_resp = rephrase(re_req, engine)

    ev_req = EvaluationRequest(question="¿Dónde está el teléfono?", answer="En la mesa", expected="Está en la mesa")
    ev_resp = evaluate(ev_req)

    hi_req = HintRequest(question="¿Dónde está el teléfono?", answer="En la sala", expected="Está en la mesa", error_type=ErrorType.NOT_SPECIFIC, level=HintLevel.LEVEL4)
    hi_resp = generate_hint(hi_req)

    ts = datetime.utcnow().isoformat() + "Z"

    md = [
        f"# LLM Test Result",
        "",
        f"Timestamp (UTC): {ts}",
        f"Engine used: {engine_used}",
        "",
        "## Rephrasing",
        f"Input: {re_req.sentence}",
        "Alternatives:",
    ]
    for a in re_resp.alternatives:
        md.append(f"- {a.text}")

    md += [
        "",
        "## Evaluation",
        f"Question: {ev_req.question}",
        f"Answer: {ev_req.answer}",
        f"Expected: {ev_req.expected}",
        f"Correct: {'✅' if ev_resp.is_correct else '❌'}",
        "Errors:" if ev_resp.errors else "No errors",
    ]
    for e in ev_resp.errors:
        md.append(f"- **{e.type.value}**: {e.description}")

    md += [
        "",
        "### Feedback Markdown",
        "```markdown",
        ev_resp.markdown_feedback,
        "```",
        "",
        "## Hint",
        f"Level: {hi_req.level.value}",
        f"Hint: {hi_resp.hint}",
        (f"Rationale: {hi_resp.rationale}" if hi_resp.rationale else "")
    ]

    RESULT_FILE.write_text("\n".join(md), encoding="utf-8")
    print(f"Saved markdown results to {RESULT_FILE}")


if __name__ == "__main__":
    main()
