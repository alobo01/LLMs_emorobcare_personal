"""Models and schemas for the LLM assistant.

English / Español
=================
This module defines the structured input/output data exchanged by the application.
Every public dataclass is documented in both languages to facilitate understanding.

Este módulo define las estructuras (dataclasses) de entrada y salida usadas por la aplicación.
Cada dataclass pública está documentada en ambos idiomas para facilitar su comprensión.
"""
from __future__ import annotations

from enum import Enum
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field


class ErrorType(str, Enum):
    """Enumeration of possible answer errors.

    English: Categories detected during evaluation.
    Español: Categorías detectadas durante la evaluación.
    """
    GRAMMATICAL = "grammatical"
    CONCORDANCE = "concordance"  # Gender/number agreement / Concordancia género/número
    WORD_ORDER = "word_order"     # Orden de palabras
    INCOMPLETE = "incomplete"     # Frase incompleta
    OTHER = "other"               # Otra (especificar)
    FACTUAL = "factual"           # Incorrecto factual
    NOT_SPECIFIC = "not_specific" # No suficientemente específico


class HintLevel(int, Enum):
    """Granularity of hints (1 subtle -> 5 almost complete).

    1: Very subtle / Muy sutil
    2: Sentence beginning / Inicio de la frase
    3: Beginning + first letter / Inicio + primera letra
    4: Beginning + first syllable / Inicio + primera sílaba
    5: Nearly full answer / Casi respuesta completa
    """
    LEVEL1 = 1
    LEVEL2 = 2
    LEVEL3 = 3
    LEVEL4 = 4
    LEVEL5 = 5


class RephraseRequest(BaseModel):
    """Input for rephrasing operation.

    English: Provide a sentence and optional banned alternatives to avoid repetition.
    Español: Proporciona una frase y alternativas prohibidas para evitar repetición.
    """
    sentence: str
    banned: List[str] = Field(default_factory=list)
    n_alternatives: int = Field(default=5, ge=1)  # Using Field constraint instead of validator
    language: str = "es"  # For future multilingual extension / futura extensión multilingüe


class RephraseAlternative(BaseModel):
    """Single rephrased alternative.

    English: Holds the alternative string and optional score.
    Español: Contiene la alternativa y un puntaje opcional.
    """
    text: str
    score: Optional[float] = None


class RephraseResponse(BaseModel):
    """Output of a rephrasing operation.

    English: Contains a list of unique alternatives.
    Español: Contiene una lista de alternativas únicas.
    """
    input: RephraseRequest
    alternatives: List[RephraseAlternative]
    engine_metadata: Dict[str, Any] = Field(default_factory=dict)


class EvaluationRequest(BaseModel):
    """Input for evaluation.

    English: Provide question, user answer, expected answer.
    Español: Proporcionar pregunta, respuesta del usuario y respuesta esperada.
    """
    question: str
    answer: str
    expected: str
    language: str = "es"


class DetectedError(BaseModel):
    """Detected error record.

    English: (type, description).
    Español: (tipo, descripción).
    """
    type: ErrorType
    description: str


class EvaluationResponse(BaseModel):
    """Result of evaluation.

    English: Contains list of detected errors (possibly empty) and correctness flags.
    Español: Contiene lista de errores detectados (posiblemente vacía) y banderas de corrección.
    """
    input: EvaluationRequest
    errors: List[DetectedError]
    is_correct: bool
    markdown_feedback: str


class HintRequest(BaseModel):
    """Input for hint generation.

    English: Provide context plus selected error and level.
    Español: Proporcionar contexto más error seleccionado y nivel.
    """
    question: str
    answer: str
    expected: str
    error_type: ErrorType
    level: HintLevel
    language: str = "es"


class HintResponse(BaseModel):
    """Output of hint generation.

    English: A hint string formatted with emphasis rules.
    Español: Cadena de pista con formato de énfasis.
    """
    input: HintRequest
    hint: str
    rationale: Optional[str] = None


class EvaluationScore(BaseModel):
    """Score for evaluating generated outputs using LLM.

    Español: Puntuación para evaluar salidas generadas usando LLM.
    """
    observations: str
    global_score: int
    violations: Optional[List[int]] = None  # For rephrasing
    format_compliance: Optional[bool] = None  # For hints


class RephrasingEvaluationRequest(BaseModel):
    """Input for evaluating rephrasing output."""
    original_sentence: str
    banned: List[str]
    alternatives: List[str]


class HintsEvaluationRequest(BaseModel):
    """Input for evaluating hint output."""
    question: str
    expected_answer: str
    error_type: ErrorType
    hint_level: HintLevel
    generated_hint: str


def to_serializable(obj: Any) -> Any:
    """Serialize Pydantic models, enums, lists, and dicts recursively."""
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, BaseModel):
        return obj.model_dump()
    if isinstance(obj, list):
        return [to_serializable(i) for i in obj]
    if isinstance(obj, dict):
        return {k: to_serializable(v) for k, v in obj.items()}
    return obj
