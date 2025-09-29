"""Quick smoke tests for the LLM assistant services.
Run: python test_run.py
"""
from inference_engine import get_engine
from services import rephrase, evaluate, generate_hint
from models import RephraseRequest, EvaluationRequest, HintRequest, ErrorType, HintLevel


def test_rephrase():
    engine = get_engine("mock")
    req = RephraseRequest(sentence="El teléfono está en la mesa", n_alternatives=3)
    resp = rephrase(req, engine)
    assert len(resp.alternatives) > 0
    print("Rephrase OK", [a.text for a in resp.alternatives])


def test_evaluate():
    req = EvaluationRequest(question="¿Dónde está el teléfono?", answer="En la mesa", expected="Está en la mesa")
    resp = evaluate(req)
    print("Evaluation errors:", [e.type.value for e in resp.errors])


def test_hint():
    req = HintRequest(question="¿Dónde está el teléfono?", answer="En la sala", expected="Está en la mesa", error_type=ErrorType.NOT_SPECIFIC, level=HintLevel.LEVEL3)
    resp = generate_hint(req)
    print("Hint:", resp.hint)


if __name__ == "__main__":
    test_rephrase()
    test_evaluate()
    test_hint()
    print("Smoke tests completed.")
