# LLM Therapy Assistant / Asistente Terapéutico LLM

English / Español
=================
This project provides a modular engine to support therapeutic language interactions for autistic level 2 children (frases cortas, lenguaje literal). It implements three capabilities: rephrasing, evaluation, and hints. Prompts are authored in Spanish while code and comments remain in English. Output formatting rules:
- **bold** → Therapist emphasis / énfasis del terapeuta
- __italic__ → Whispered hint / pista susurrada

Este proyecto provee un motor modular que soporta interacciones lingüísticas terapéuticas para niños con autismo nivel 2. Implementa tres capacidades: reformulación, evaluación y pistas. Las plantillas (prompts) están en español mientras el código y comentarios en inglés.

## Features / Características
- Rephrasing (Reformulación) de una frase evitando alternativas prohibidas.
- Evaluation (Evaluación) de respuesta con clasificación de errores: grammatical, concordance, word order, incomplete, other, factual, not specific.
- Hints (Pistas) con cinco niveles de apoyo progresivo.
- Prompt system with recursive includes & context placeholders.
- Mock deterministic engine (plug TensorRT-LLM later).

## Project Structure / Estructura
```
models.py           # Data models / Modelos de datos
services.py         # Core logic / Lógica principal
prompt.py           # Prompt loading & rendering
inference_engine.py # Engine abstractions
main.py             # CLI entry / Entrada CLI
prompts/guidelines.txt  # Comunicación nivel 2 TEA
config/*.yaml       # Configuración
```

## Data Schemas / Esquemas de Datos

### RephraseRequest / RephraseResponse
```json
{
  "sentence": "string",
  "banned": ["string"],
  "n_alternatives": 5,
  "language": "es"
}
```
Response:
```json
{
  "input": { ... RephraseRequest ... },
  "alternatives": [ {"text": "string", "score": null} ],
  "engine_metadata": {"attempts": 7}
}
```

### EvaluationRequest / EvaluationResponse
```json
{
  "question": "¿Dónde está el teléfono?",
  "answer": "En la mesa",
  "expected": "Está en la mesa",
  "language": "es"
}
```
Response:
```json
{
  "input": { ... EvaluationRequest ... },
  "errors": [ {"type": "incomplete", "description": "Respuesta demasiado corta"} ],
  "is_correct": false,
  "markdown_feedback": "Errores detectados:\n- **incomplete**: Respuesta demasiado corta"
}
```

### HintRequest / HintResponse
```json
{
  "question": "¿Dónde está el teléfono?",
  "answer": "En la sala",
  "expected": "Está en la mesa",
  "error_type": "not_specific",
  "level": 3,
  "language": "es"
}
```
Response:
```json
{
  "input": { ... HintRequest ... },
  "hint": "**Está** m...",
  "rationale": null
}
```

## Prompt System / Sistema de Prompts
Place prompt files in `prompts/`. Supported placeholders inside files:
- (prompt:other.txt) include another prompt file.
- (value:5) literal injection.
- (context:key) key from runtime context.
After preprocessing the text is formatted with Python `str.format` using the same context.

## CLI Usage / Uso CLI
PowerShell examples:
```powershell
python main.py rephrase "El teléfono está en la mesa" -n 3
python main.py evaluate "¿Dónde está el teléfono?" "En la mesa" "Está en la mesa"
python main.py hint "¿Dónde está el teléfono?" "En la sala" "Está en la mesa" not_specific 3
```

Reasoning mode (Nemotron Nano /think preamble):
```powershell
python main.py --engine llama --reasoning rephrase --sentence "Vamos a jugar a un juego" --n 3
```

Separate evaluator LLM:
```powershell
# Use llama for generation and mock for evaluator
python main.py --engine llama --eval-engine mock evaluate_rephrasing --original "Hola" --alternatives A1 A2 A3

# Benchmarks with separate evaluator
python benchmark.py --engine llama --eval-engine llama
```

## Engines / Motores
- mock (default) deterministic pseudo generation.
- tensorrt (future) integrate real TensorRT-LLM backend.
- llama (llama.cpp local GGUF). Set env var `LLAMA_MODEL` or place file at `models/llama/model.gguf`.

Engine environment variables / Variables de entorno:
```
LLAMA_MODEL=path/to/model.gguf
TRTLLM_ENGINE=path/to/engine.plan
```
See `models/README_MODELS.md` for details.

## ROS2 Services (Optional) / Servicios ROS2 (Opcional)
Swagger-like documentation in `ROS_API.md`. `.srv` reference files in `ros_srv/`.
To integrate: move the `.srv` to a ROS2 package `srv/` directory and build.
Node stub: see `ros_services.py` (requires `rclpy`).

## Installation / Instalación
```powershell
python -m venv .venv; .venv\\Scripts\\Activate.ps1
pip install -r requirements.txt  # (create as needed)
```
Currently no external dependencies required.

## Extension Points / Puntos de Extensión
- Replace `MockDeterministicEngine` with an actual model.
- Improve rule heuristics with NLP libs (spaCy) if allowed.
- Add semantic similarity filtering for rephrasing.

## License / Licencia
Internal use. Add license information here.

## Disclaimer / Aviso
This is not medical advice; support tool only. No es consejo médico; solo herramienta de apoyo.
