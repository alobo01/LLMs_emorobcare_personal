# ROS2 Service API (Swagger-like Documentation)

English / Español
=================
This document describes the ROS2 services that expose the LLM assistant features.
The .srv definitions are provided for reference under `ros_srv/`. To integrate
into a real ROS2 package, move them into a proper `srv/` directory inside a ROS2
package and update `CMakeLists.txt` / `package.xml` accordingly.

Este documento describe los servicios ROS2 que exponen las funciones del asistente LLM.
Los archivos `.srv` están en `ros_srv/` para referencia. Para integrarlos en un
paquete ROS2 real, muévelos a `srv/` dentro del paquete y actualiza `CMakeLists.txt`
y `package.xml`.

---
## Conventions / Convenciones
- Encoding: UTF-8
- Language field omitted; Spanish context assumed (adapt as needed).
- Error types enumeration: `grammatical`, `concordance`, `word_order`, `incomplete`, `other`, `factual`, `not_specific`.
- Hint levels: integers 1..5.

---
## Service: Rephrase (`Rephrase.srv`)

Purpose: Generate alternative phrasings of a sentence.
Propósito: Generar alternativas de reformulación.

Request Fields:
- `string sentence` – Input sentence / Frase original.
- `string[] banned` – List of banned alternatives / Lista de alternativas prohibidas.
- `uint8 n_alternatives` – Desired number of alternatives / Número deseado.

Response Fields:
- `string[] alternatives` – Generated alternatives.

Example Request YAML:
```yaml
sentence: "El teléfono está en la mesa"
banned: ["El móvil está en la mesa"]
n_alternatives: 3
```
Example Response YAML:
```yaml
alternatives:
  - "Teléfono en la mesa (var1)"
  - "Se encuentra en la mesa (var2)"
  - "Está sobre la mesa (var3)"
```

---
## Service: Evaluate (`Evaluate.srv`)

Purpose: Evaluate a user's answer against the expected answer and detect error categories.
Propósito: Evaluar la respuesta del usuario frente a la esperada y detectar errores.

Request Fields:
- `string question` – Original question / Pregunta original.
- `string answer` – User answer / Respuesta del usuario.
- `string expected` – Expected answer / Respuesta esperada.

Response Fields:
- `string[] error_types` – Detected error codes / Códigos de error detectados.
- `string[] error_descriptions` – Human-readable descriptions / Descripciones.
- `bool is_correct` – True if no errors / Verdadero si no hay errores.
- `string markdown_feedback` – Markdown summary (may contain **bold** etc.).

Example Request YAML:
```yaml
question: "¿Dónde está el teléfono?"
answer: "En la mesa"
expected: "Está en la mesa"
```
Example Response YAML:
```yaml
error_types: ["incomplete"]
error_descriptions: ["Respuesta demasiado corta / Incomplete answer"]
is_correct: false
markdown_feedback: |-
  Errores detectados:
  - **incomplete**: Respuesta demasiado corta / Incomplete answer
```

---
## Service: Hint (`Hint.srv`)

Purpose: Provide a pedagogical hint for correcting an answer based on a chosen error type and hint level.
Propósito: Proporcionar una pista pedagógica para corregir la respuesta.

Request Fields:
- `string question`
- `string answer`
- `string expected`
- `string error_type` – One of enumeration / Uno de la enumeración.
- `uint8 level` – 1..5 (1 subtle whisper, 5 almost full answer).

Response Fields:
- `string hint` – Hint text (may contain **bold** and __italic__).
- `string rationale` – Optional explanation / Explicación opcional.

Example Request YAML:
```yaml
question: "¿Dónde está el teléfono?"
answer: "En la sala"
expected: "Está en la mesa"
error_type: "not_specific"
level: 3
```
Example Response YAML:
```yaml
hint: "**Está** e..."
rationale: "Category whisper"  # may be null
```

---
## Error Handling / Manejo de Errores
- Transport-level errors: ROS2 service call failures (timeouts, unavailability).
- Validation: If `n_alternatives` == 0 or level outside 1..5 return an appropriate error (implement in server side).
- Unknown `error_type` should produce an error or fallback to generic hint.

---
## Mapping to Internal Python Models
| ROS Field | Python Model Field |
|-----------|--------------------|
| sentence | RephraseRequest.sentence |
| banned | RephraseRequest.banned |
| n_alternatives | RephraseRequest.n_alternatives |
| question | (EvaluationRequest|HintRequest).question |
| answer | (EvaluationRequest|HintRequest).answer |
| expected | (EvaluationRequest|HintRequest).expected |
| error_types[i] | DetectedError.type.value |
| error_descriptions[i] | DetectedError.description |
| level | HintRequest.level |

---
## Launch Recommendations / Recomendaciones
Deploy as a dedicated node (e.g., `llm_assistant_node`). Provide QoS reliability for education scenarios (default QoS often sufficient). Log generation latency metrics if using a real engine.

---
## Versioning / Versionado
Add a `std_srvs/Trigger` health endpoint returning build/version metadata. Consider semantic versioning aligned with internal model schema changes.

---
## Future Extensions / Futuras Extensiones
- Add streaming hints (feedback after each token) via topic.
- Add batch evaluation service.
- Add language field in requests.
