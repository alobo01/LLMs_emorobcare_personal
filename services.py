"""Core service layer implementing business logic for rephrasing, evaluation, and hints.

English / Español
=================
This module orchestrates prompts, inference engine, and rule-based logic. It is pure
Python, easily testable, and decoupled from CLI/ROS concerns.

Este módulo coordina prompts, motor de inferencia y lógica basada en reglas. Es
Python puro, fácil de probar y desacoplado de CLI/ROS.
"""
from __future__ import annotations

from typing import List, Dict, Any, Optional
import re

from models import (
    RephraseRequest, RephraseResponse, RephraseAlternative,
    EvaluationRequest, EvaluationResponse, DetectedError, ErrorType,
    HintRequest, HintResponse, HintLevel,
    EvaluationScore, RephrasingEvaluationRequest, HintsEvaluationRequest,
)
from inference_engine import LLMEngine
from prompt import render_prompt
from config_loader import get_prompt_name
from config_loader import get_generation_defaults, get_app_settings
import logging

# Global reasoning toggle; set from CLI in main
REASONING_MODE: bool = False

def set_reasoning_mode(enabled: bool) -> None:
    global REASONING_MODE
    REASONING_MODE = bool(enabled)

def _reasoning_prefix() -> str:
    """Nemotron Nano reasoning preamble when enabled.

    When REASONING_MODE is True, prepend special tokens that activate thinking.
    Otherwise return empty string.
    """
    # No-op: we inject reasoning via the system guidelines header to avoid duplication
    return ""

def _reasoning_header() -> str:
    if not REASONING_MODE:
        return ""
    # Plain header inserted at top of system guidelines prompt (no braces)
    return "<SPECIAL_11>Assistant\n<think>\n/think\n"

# Simple syllable heuristic for Spanish (very rough)
_VOWELS = "aeiouáéíóúü".lower()

def _first_syllable(word: str) -> str:
    word = word.lower()
    for i, ch in enumerate(word):
        if ch in _VOWELS and i + 1 < len(word):
            # include consonant after vowel if any until next vowel
            j = i + 1
            while j < len(word) and word[j] not in _VOWELS:
                j += 1
            return word[:j]
    return word[:2]

# ------------------ Rephrasing ------------------

def rephrase(req: RephraseRequest, engine: LLMEngine, *, debug: bool = False) -> RephraseResponse:
    """Generate alternative phrasings using guidelines prompt + engine.

    Español: Generar alternativas usando directrices + motor.
    """
    import string
    logger = logging.getLogger("services.rephrase")
    app_cfg = get_app_settings()
    is_debug = debug or app_cfg.get("verbosity", "info").lower() == "debug"
    
    if is_debug:
        logger.debug("Rephrasing request: sentence=%s banned=%s n_alternatives=%d", 
                    req.sentence, req.banned, req.n_alternatives)
    
    def normalize(s):
        return ''.join(ch for ch in s if ch not in string.punctuation).strip().lower()

    banned_norm = set(normalize(b) for b in req.banned)
    banned_joined = ", ".join(req.banned) if req.banned else "(ninguna)"
    ctx = {
        "sentence": req.sentence,
        "banned_joined": banned_joined,
        "max_alternatives": req.n_alternatives,
        # optional; current prompts don't require this key
        "reasoning_directive": "/think" if REASONING_MODE else "",
        "reasoning_header": _reasoning_header(),
    }
    rephrase_prompt_name = get_prompt_name("rephrase", "rephrase_prompt")
    combined = render_prompt(rephrase_prompt_name, ctx)
    prefix = _reasoning_prefix()
    
    if is_debug:
        logger.debug("Using prompt: %s", rephrase_prompt_name)
        logger.debug("Rendered prompt length: %d chars", len(combined))
    
    seen = set()
    alts: List[RephraseAlternative] = []
    attempts = 0
    raw_outputs: List[str] = []
    gen_defaults = get_generation_defaults()
    
    while len(alts) < req.n_alternatives and attempts < req.n_alternatives * 4:
        gen = engine.generate(
            prefix + combined + f" [variant {attempts}]",
            max_tokens=gen_defaults.get("max_tokens", 128),
            temperature=gen_defaults.get("temperature", 0.7),
        )
        raw_outputs.append(gen)
        variant = " ".join(gen.split()[:8])
        norm = normalize(variant)
        if norm and norm not in seen and norm not in banned_norm:
            seen.add(norm)
            alts.append(RephraseAlternative(text=variant))
            if is_debug:
                logger.debug("Accepted alternative %d: %s", len(alts), variant)
        elif is_debug:
            logger.debug("Rejected alternative (attempt %d): %s (norm=%s)", attempts, variant, norm)
        attempts += 1
    
    meta = {"attempts": attempts}
    if debug:
        meta.update({
            "prompt": combined,
            "raw_outputs": raw_outputs,
        })
    
    if is_debug:
        logger.debug("Generated %d alternatives in %d attempts", len(alts), attempts)
    
    return RephraseResponse(input=req, alternatives=alts, engine_metadata=meta)

# ------------------ Evaluation ------------------

def evaluate(req: EvaluationRequest, *, debug: bool = False) -> EvaluationResponse:
    """Rule-based evaluation according to defined error classes.

    Español: Evaluación basada en reglas según las clases de error definidas.
    """
    logger = logging.getLogger("services.evaluate")
    app_cfg = get_app_settings()
    is_debug = debug or app_cfg.get("verbosity", "info").lower() == "debug"
    
    if is_debug:
        logger.debug("Evaluating: question=%s answer=%s expected=%s", 
                    req.question, req.answer, req.expected)
    
    errors: List[DetectedError] = []
    answer = req.answer.strip()
    expected = req.expected.strip()

    # Helper: tokenization
    answer_tokens = answer.split()
    expected_tokens = expected.split()

    if is_debug:
        logger.debug("Tokens - answer: %s, expected: %s", answer_tokens, expected_tokens)

    # 1. Incomplete: very short or missing subject verb pattern
    if len(answer_tokens) < max(2, len(expected_tokens) // 3):
        errors.append(DetectedError(type=ErrorType.INCOMPLETE, description="Respuesta demasiado corta / Incomplete answer"))

    # 2. Word order: naive check if bigrams differ strongly
    bigrams_ans = {" ".join(pair) for pair in zip(answer_tokens, answer_tokens[1:])}
    bigrams_exp = {" ".join(pair) for pair in zip(expected_tokens, expected_tokens[1:])}
    if bigrams_exp and len(bigrams_ans.intersection(bigrams_exp)) == 0:
        errors.append(DetectedError(type=ErrorType.WORD_ORDER, description="Orden de palabras posiblemente incorrecto"))

    # 3. Concordance: crude gender/number markers (el/la/los/las) mismatch
    def gender_markers(tokens: List[str]) -> List[str]:
        return [t.lower() for t in tokens if t.lower() in {"el","la","los","las"}]
    if gender_markers(answer_tokens) != gender_markers(expected_tokens):
        errors.append(DetectedError(type=ErrorType.CONCORDANCE, description="Posible discordancia género/número"))

    # 4. Grammatical: presence of repeated punctuation or malformed start
    if re.search(r",,|\.\.|;;", answer) or answer[:1].islower():
        errors.append(DetectedError(type=ErrorType.GRAMMATICAL, description="Signos o capitalización irregular"))

    # 5. Not specific: answer shorter than expected and missing location prepositions
    if len(answer_tokens) <= len(expected_tokens) - 2 and any(p in expected_tokens for p in ["en","sobre","dentro"]):
        if not any(p in answer_tokens for p in ["en","sobre","dentro"]):
            errors.append(DetectedError(type=ErrorType.NOT_SPECIFIC, description="Falta detalle de localización"))

    # 6. Factual: naive mismatch if share nothing
    overlap = set(a.lower() for a in answer_tokens).intersection(set(e.lower() for e in expected_tokens))
    if not overlap:
        errors.append(DetectedError(type=ErrorType.FACTUAL, description="No coincide con respuesta esperada"))

    is_correct = len(errors) == 0

    # Build markdown feedback
    if is_correct:
        feedback = "**Bien hecho**. Respuesta correcta."
    else:
        lines = ["Errores detectados:"]
        for e in errors:
            lines.append(f"- **{e.type.value}**: {e.description}")
        feedback = "\n".join(lines)

    resp = EvaluationResponse(input=req, errors=errors, is_correct=is_correct, markdown_feedback=feedback)
    if debug:
        # Add transient debugging info as attributes in response via engine_metadata-like pattern
        # Since EvaluationResponse has fixed fields, include a minimal hint in markdown
        resp.markdown_feedback += "\n\n[debug] tokens_ans=" + str(answer_tokens) + ", tokens_exp=" + str(expected_tokens)
    
    if is_debug:
        logger.debug("Evaluation result: is_correct=%s errors=%d", is_correct, len(errors))
    
    return resp

# ------------------ LLM-based Evaluation (optional) ------------------

def evaluate_with_llm(req: EvaluationRequest, engine: LLMEngine, *, debug: bool = False) -> EvaluationResponse:
    """Evaluate a student's answer using an LLM prompt (instead of rule-based).

    Returns the same EvaluationResponse shape. When debug=True, embeds a
    "[debug] prompt=<<<...>>> raw=<<<...>>>" trailer in markdown_feedback
    so callers can capture the exact prompt and raw model output.
    """
    logger = logging.getLogger("services.evaluate_with_llm")
    app_cfg = get_app_settings()
    is_debug = debug or app_cfg.get("verbosity", "info").lower() == "debug"

    # Prepare prompt
    ctx = {
        "question": req.question,
        "answer": req.answer,
        "expected": req.expected,
        # optional reasoning toggles
        "reasoning_directive": "/think" if REASONING_MODE else "",
        "reasoning_header": _reasoning_header(),
    }
    eval_prompt_name = get_prompt_name("evaluation", "evaluation_prompt")
    prompt = render_prompt(eval_prompt_name, ctx)
    full_prompt = _reasoning_prefix() + prompt

    if is_debug:
        logger.debug("Using evaluation prompt template: %s (len=%d)", eval_prompt_name, len(full_prompt))

    # Execute engine
    raw = engine.generate(full_prompt)

    if is_debug:
        logger.debug("Raw LLM evaluation response: %s", raw)

    # Parse expected JSON shape from evaluation_prompt.txt
    # {
    #   "errors": [{"type":"grammatical|...","description":"..."}],
    #   "is_correct": true|false,
    #   "feedback_markdown": "..."
    # }
    errors: list[DetectedError] = []
    is_correct = False
    feedback = ""
    try:
        import json
        data = json.loads(raw)
        type_map = {
            "grammatical": ErrorType.GRAMMATICAL,
            "concordance": ErrorType.CONCORDANCE,
            "word_order": ErrorType.WORD_ORDER,
            "incomplete": ErrorType.INCOMPLETE,
            "other": ErrorType.OTHER,
            "factual": ErrorType.FACTUAL,
            "not_specific": ErrorType.NOT_SPECIFIC,
        }
        for e in data.get("errors", []) or []:
            t = type_map.get(str(e.get("type", "")).strip(), ErrorType.OTHER)
            d = str(e.get("description", "")).strip() or ""
            errors.append(DetectedError(type=t, description=d))
        is_correct = bool(data.get("is_correct", False))
        feedback = str(data.get("feedback_markdown", "")).strip()
    except Exception as e:
        if is_debug:
            logger.debug("Failed to parse LLM eval JSON: %s", e)
        # Fallback basic feedback
        feedback = "Error interpretando salida del LLM"
        is_correct = False

    resp = EvaluationResponse(input=req, errors=errors, is_correct=is_correct, markdown_feedback=feedback)
    if debug:
        resp.markdown_feedback += f"\n\n[debug] prompt=<<<{prompt}>>> raw=<<<{raw}>>>"
    return resp

# ------------------ LLM generation helpers ------------------

def generate_hint_with_llm(req: HintRequest, engine: LLMEngine, *, debug: bool = False) -> HintResponse:
    """Generate a hint using the LLM and the hint prompt template.

    When debug=True, appends a "[debug] prompt=<<<...>>> raw=<<<...>>>" trailer to the
    rationale field so callers (web UI) can capture the exact prompt and raw output.
    """
    logger = logging.getLogger("services.generate_hint_with_llm")
    app_cfg = get_app_settings()
    is_debug = debug or app_cfg.get("verbosity", "info").lower() == "debug"

    ctx = {
        "question": req.question,
        "answer": req.answer,
        "expected": req.expected,
        "error_type": req.error_type.value,
        "level": req.level.value,
        # optional toggles
        "reasoning_directive": "/think" if REASONING_MODE else "",
        "reasoning_header": _reasoning_header(),
    }
    hint_prompt_name = get_prompt_name("hints", "hint_prompt")
    prompt = render_prompt(hint_prompt_name, ctx)
    full_prompt = _reasoning_prefix() + prompt

    if is_debug:
        logger.debug("Using hint prompt template: %s (len=%d)", hint_prompt_name, len(full_prompt))

    raw = engine.generate(
        full_prompt,
        max_tokens=get_generation_defaults().get("max_tokens", 128),
        temperature=get_generation_defaults().get("temperature", 0.7),
    )

    if is_debug:
        logger.debug("Raw LLM hint response: %s", raw)

    # Parse according to prompt contract: first line is the hint; optional second line starts with "RAZON: "
    hint_text = ""
    rationale = None
    try:
        lines = [l.strip() for l in str(raw).splitlines() if l is not None]
        hint_text = (lines[0] if lines else "").strip().strip('"')
        if len(lines) > 1 and lines[1].upper().startswith("RAZON:"):
            rationale = lines[1]
    except Exception:
        hint_text = str(raw).strip()

    # Append debug trailer
    if debug:
        trailer = f"\n[debug] prompt=<<<{prompt}>>> raw=<<<{raw}>>>"
        rationale = (rationale or "") + trailer

    return HintResponse(input=req, hint=hint_text, rationale=rationale)


def generate_answer_for_evaluation(question: str, engine: LLMEngine, *, debug: bool = False) -> Dict[str, str]:
    """Generate a student-style answer for a question using the LLM.

    Returns a dict with keys: answer, prompt, raw. The answer is a clean single-line string.
    """
    logger = logging.getLogger("services.generate_answer_for_evaluation")
    app_cfg = get_app_settings()
    is_debug = debug or app_cfg.get("verbosity", "info").lower() == "debug"

    ctx = {
        "question": question,
        # optional toggles
        "reasoning_directive": "/think" if REASONING_MODE else "",
        "reasoning_header": _reasoning_header(),
    }
    # Use a dedicated answer generation prompt
    prompt_name = get_prompt_name("evaluation", "answer_generation_prompt")
    prompt = render_prompt(prompt_name, ctx)
    full_prompt = _reasoning_prefix() + prompt

    if is_debug:
        logger.debug("Using answer generation prompt: %s (len=%d)", prompt_name, len(full_prompt))

    raw = engine.generate(
        full_prompt,
        max_tokens=get_generation_defaults().get("max_tokens", 128),
        temperature=get_generation_defaults().get("temperature", 0.7),
    )

    if is_debug:
        logger.debug("Raw LLM generated answer: %s", raw)

    # Keep only the first non-empty line as the answer
    ans = ""
    try:
        for line in str(raw).splitlines():
            line = line.strip().strip('"')
            if line:
                ans = line
                break
    except Exception:
        ans = str(raw).strip()

    return {"answer": ans, "prompt": prompt, "raw": raw}
# ------------------ Hints ------------------

def generate_hint(req: HintRequest, *, debug: bool = False) -> HintResponse:
    """Generate hint text according to level specification.

    Español: Generar pista según el nivel especificado.
    """
    expected = req.expected.strip()
    tokens = expected.split()
    if not tokens:
        return HintResponse(input=req, hint="(sin datos)")

    if req.level == HintLevel.LEVEL1:
        # Whisper category
        category_map = {
            ErrorType.GRAMMATICAL: "__Verbo o forma__",
            ErrorType.CONCORDANCE: "__Género o número__",
            ErrorType.WORD_ORDER: "__Orden__",
            ErrorType.INCOMPLETE: "__Frase incompleta__",
            ErrorType.OTHER: "__Revisa la idea__",
            ErrorType.FACTUAL: "__Dato correcto__",
            ErrorType.NOT_SPECIFIC: "__Más detalle__",
        }
        hint = category_map.get(req.error_type, "__Revisa__")
        return HintResponse(input=req, hint=hint, rationale="Category whisper")

    start = tokens[0]
    if req.level == HintLevel.LEVEL2:
        hint = f"{start} ..."
    elif req.level == HintLevel.LEVEL3:
        second = tokens[1] if len(tokens) > 1 else ""
        initial = second[:1]
        hint = f"{start} {second[:1]}..." if second else f"{start} ..."
    elif req.level == HintLevel.LEVEL4:
        second = tokens[1] if len(tokens) > 1 else ""
        syll = _first_syllable(second) if second else ""
        hint = f"{start} {syll}..." if syll else f"{start} ..."
    else:  # LEVEL5
        # Provide all but final syllable of last token
        last = tokens[-1]
        last_syll = _first_syllable(last)
        partial_last = last_syll if len(last_syll) < len(last) else last[:-1]
        body = " ".join(tokens[:-1] + [partial_last + "..."])
        hint = body

    # Emphasis rule: bold first content word
    hint_tokens = hint.split()
    if hint_tokens:
        hint_tokens[0] = f"**{hint_tokens[0]}**"
        hint = " ".join(hint_tokens)

    return HintResponse(input=req, hint=hint)

# ------------------ Evaluation of Outputs ------------------

def evaluate_rephrasing_output(req: RephrasingEvaluationRequest, engine: LLMEngine, *, debug: bool = False) -> EvaluationScore:
    """Evaluate the quality of rephrased alternatives using LLM.

    Español: Evaluar la calidad de las alternativas reescritas usando LLM.
    """
    logger = logging.getLogger("services.evaluate_rephrasing_output")
    app_cfg = get_app_settings()
    is_debug = debug or app_cfg.get("verbosity", "info").lower() == "debug"
    
    if is_debug:
        logger.debug("Evaluating rephrasing output: original='%s' alternatives=%d banned=%s", 
                    req.original_sentence, len(req.alternatives), req.banned)
    
    alternatives_text = "\n".join([f"{i}. {alt}" for i, alt in enumerate(req.alternatives)])
    ctx = {
        "oracion_original": req.original_sentence,
        "prohibidas": ", ".join(req.banned),
        "alternativas": alternatives_text,
        # optional; current prompts don't require this key
        "reasoning_directive": "/think" if REASONING_MODE else "",
        "reasoning_header": _reasoning_header(),
    }
    rephr_eval_name = get_prompt_name("rephrasing_evaluation", "rephrasing_evaluation_prompt")
    prompt = render_prompt(rephr_eval_name, ctx)
    prefix = _reasoning_prefix()
    full_prompt = prefix + prompt
    
    if is_debug:
        logger.debug("Using prompt template: %s (length: %d)", rephr_eval_name, len(full_prompt))
    
    response = engine.generate(full_prompt)
    
    if is_debug:
        logger.debug("Raw LLM response: %s", response)
    
    # Parse JSON response
    try:
        import json
        data = json.loads(response)
        score = EvaluationScore(
            observations=data.get("observaciones", ""),
            global_score=data.get("puntuacion_global", 0),
            violations=data.get("violaciones_prohibidas", []),
        )
        if debug:
            score.observations += f"\n[debug] prompt=<<<{prompt}>>> raw=<<<{response}>>>"
        
        if is_debug:
            logger.debug("Parsed evaluation: score=%d violations=%s", 
                        score.global_score, score.violations)
        
        return score
    except Exception as e:
        if is_debug:
            logger.debug("Error parsing JSON response: %s", str(e))
        return EvaluationScore(observations=f"Error parsing response: {str(e)}", global_score=0)


def evaluate_hint_output(req: HintsEvaluationRequest, engine: LLMEngine, *, debug: bool = False) -> EvaluationScore:
    """Evaluate the quality of generated hint using LLM.

    Español: Evaluar la calidad de la pista generada usando LLM.
    """
    logger = logging.getLogger("services.evaluate_hint_output")
    app_cfg = get_app_settings()
    is_debug = debug or app_cfg.get("verbosity", "info").lower() == "debug"
    
    if is_debug:
        logger.debug("Evaluating hint output: question=%s hint=%s level=%s error_type=%s", 
                    req.question, req.generated_hint, req.hint_level, req.error_type)
    
    ctx = {
        "pregunta": req.question,
        "respuesta_esperada": req.expected_answer,
        "tipo_error": req.error_type.value,
        "nivel_pista": req.hint_level.value,
        "pista_generada": req.generated_hint,
        # optional; current prompts don't require this key
        "reasoning_directive": "/think" if REASONING_MODE else "",
        "reasoning_header": _reasoning_header(),
    }
    hints_eval_name = get_prompt_name("hints_evaluation", "hints_evaluation_prompt")
    prompt = render_prompt(hints_eval_name, ctx)
    prefix = _reasoning_prefix()
    full_prompt = prefix + prompt
    
    if is_debug:
        logger.debug("Using prompt template: %s (length: %d)", hints_eval_name, len(full_prompt))
    
    response = engine.generate(full_prompt)
    
    if is_debug:
        logger.debug("Raw LLM response: %s", response)
    
    try:
        import json
        data = json.loads(response)
        score = EvaluationScore(
            observations=data.get("observaciones", ""),
            global_score=data.get("puntuacion_global", 0),
            format_compliance=data.get("cumple_formato", False),
        )
        if debug:
            score.observations += f"\n[debug] prompt=<<<{prompt}>>> raw=<<<{response}>>>"
        
        if is_debug:
            logger.debug("Parsed evaluation: score=%d format_compliance=%s", 
                        score.global_score, score.format_compliance)
        
        return score
    except Exception as e:
        if is_debug:
            logger.debug("Error parsing JSON response: %s", str(e))
        return EvaluationScore(observations=f"Error parsing response: {str(e)}", global_score=0)


__all__ = [
    "rephrase",
    "evaluate",
    "evaluate_with_llm",
    "generate_hint_with_llm",
    "generate_answer_for_evaluation",
    "generate_hint",
    "evaluate_rephrasing_output",
    "evaluate_hint_output",
]
