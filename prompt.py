"""Prompt template system.

English / Español
=================
This module loads prompt templates stored as UTF-8 text files under the `prompts` directory.
Templates are standard Python f-strings but support three custom placeholder syntaxes:

	(prompt:filename.txt)  -> Includes another prompt file recursively (without extra newline).
	(value:literal)        -> Injects the literal value (string as-is).
	(context:key)          -> Fetches key from provided context dict at render time.

Additional rules:
 - Files are cached in memory to avoid repeated disk I/O.
 - Infinite recursion is prevented (max_depth safeguard).
 - Spanish content is encouraged inside the prompt files; code & comments remain English.

Este módulo carga plantillas (prompts) en la carpeta `prompts`.
Las plantillas son f-strings de Python con tres sintaxis personalizadas explicadas arriba.

Formatting markers for downstream output:
  **bold** -> The therapist should emphasize these words.
  __italic__ -> Should be whispered.

Marcadores de formato:
  **negrita** -> Palabras enfatizadas.
  __cursiva__ -> Susurrado.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Any, Optional
import re

PROMPTS_DIR = Path(__file__).parent / "prompts"

_INCLUDE_PROMPT_RE = re.compile(r"\(prompt:([^\)]+)\)")
_VALUE_RE = re.compile(r"\(value:([^\)]+)\)")
_CONTEXT_RE = re.compile(r"\(context:([^\)]+)\)")


class PromptError(Exception):
	"""Base exception for prompt related issues / Excepción base de prompts."""


@dataclass
class PromptTemplate:
	name: str
	raw_text: str

	def render(self, context: Dict[str, Any]) -> str:
		"""Render template resolving custom placeholders.

		English: Performs three replacement passes and then evaluates as f-string.
		Español: Realiza tres pasadas de reemplazo y luego evalúa como f-string.
		"""
		text = _resolve_includes(self.raw_text)
		text = _resolve_values(text)
		text = _resolve_context(text, context)
		# Use a safe mapping that returns empty string for missing keys
		class _SafeDict(dict):
			def __missing__(self, key):
				return ""
		try:
			formatted = text.format_map(_SafeDict(context))
		except Exception as e:
			raise PromptError(f"Error rendering prompt: {e}") from e
		return formatted


_cache: Dict[str, PromptTemplate] = {}


def load_prompt(name: str) -> PromptTemplate:
	"""Load a prompt file by name.

	Name may be with or without extension. Tries exact name first then adds .txt
	if not present.

	Español: Carga un prompt por nombre (agrega .txt si falta).
	"""
	filename = name
	p = PROMPTS_DIR / filename
	if not p.exists():
		p = PROMPTS_DIR / f"{name}.txt"
	if not p.exists():
		raise PromptError(f"Prompt file not found: {name}")
	key = str(p.resolve())
	if key in _cache:
		return _cache[key]
	raw = p.read_text(encoding="utf-8")
	tmpl = PromptTemplate(name=name, raw_text=raw)
	_cache[key] = tmpl
	return tmpl


def _resolve_includes(text: str, *, max_depth: int = 5, _depth: int = 0) -> str:
	if _depth > max_depth:
		raise PromptError("Maximum include depth exceeded")

	def replace(match: re.Match) -> str:
		fname = match.group(1).strip()
		included = load_prompt(fname).raw_text
		return _resolve_includes(included, max_depth=max_depth, _depth=_depth + 1)

	return _INCLUDE_PROMPT_RE.sub(replace, text)


def _resolve_values(text: str) -> str:
	def replace(match: re.Match) -> str:
		return match.group(1)
	return _VALUE_RE.sub(replace, text)


def _resolve_context(text: str, context: Dict[str, Any]) -> str:
	def replace(match: re.Match) -> str:
		key = match.group(1).strip()
		if key not in context:
			raise PromptError(f"Context key not found: {key}")
		return str(context[key])
	return _CONTEXT_RE.sub(replace, text)


def render_prompt(name: str, context: Optional[Dict[str, Any]] = None) -> str:
	"""Convenience: load and render in one call / Cargar y renderizar en una llamada."""
	context = context or {}
	return load_prompt(name).render(context)


__all__ = [
	"PromptTemplate",
	"PromptError",
	"load_prompt",
	"render_prompt",
]
