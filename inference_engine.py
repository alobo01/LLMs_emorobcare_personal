"""Inference Engine Abstraction.

English / Español
=================
This module defines a minimal interface to interact with a Large Language Model (LLM).
It is designed to plug in a TensorRT-LLM backend in production while offering a
lightweight mock implementation for development and testing without GPU resources.

Este módulo define una interfaz mínima para interactuar con un modelo de lenguaje.
Permite conectar un backend TensorRT-LLM en producción y un mock ligero para desarrollo.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional
import os
try:
	from config_loader import get_llama_model_path, get_engine_settings, get_generation_defaults  # type: ignore
except Exception:  # pragma: no cover
	def get_llama_model_path():  # fallback if loader missing
		return None
	def get_engine_settings(kind: str) -> dict:  # fallback
		return {}
import random
import hashlib


class LLMEngine(ABC):
	"""Abstract base class for inference backends / Clase base abstracta."""

	@abstractmethod
	def generate(self, prompt: str, *, max_tokens: int = 128, temperature: float = 0.7) -> str:
		"""Generate a single completion.

		Español: Genera una única continuación.
		"""

	def batch_generate(self, prompts: List[str], **kwargs) -> List[str]:
		"""Default naive batch implementation.

		Español: Implementación por defecto para lotes.
		"""
		return [self.generate(p, **kwargs) for p in prompts]


class MockDeterministicEngine(LLMEngine):
	"""Deterministic pseudo-generation for offline development.

	English: Produces variations by hashing and simple transformations.
	Español: Produce variaciones usando hashes y transformaciones simples.
	"""

	def generate(self, prompt: str, *, max_tokens: int = 128, temperature: float = 0.7) -> str:
		# Create a pseudo-random but deterministic variant based on prompt hash.
		h = hashlib.sha256(prompt.encode('utf-8')).hexdigest()[:8]
		
		# If it's an evaluation prompt (contains JSON format), return mock JSON
		if "JSON ESTRICTO" in prompt and "observaciones" in prompt:
			if "rephrasing" in prompt.lower() or "alternativas" in prompt:
				return f'{{"observaciones": "Mock evaluation {h}", "violaciones_prohibidas": [], "puntuacion_global": 85}}'
			elif "pista" in prompt or "hint" in prompt.lower():
				return f'{{"observaciones": "Mock hint evaluation {h}", "puntuacion_global": 75, "cumple_formato": true}}'
		
		# Regular generation for other prompts
		words = [w for w in prompt.split() if len(w) > 3]
		if not words:
			return f"Respuesta-{h}"
		random.seed(h)
		random.shuffle(words)
		sample = words[: min(6, len(words))]
		return " ".join(sample) + f" ({h})"


class TensorRTLLMEngine(LLMEngine):
	"""TensorRT-LLM engine for production inference.

	Español: Motor TensorRT-LLM para inferencia en producción.
	"""

	def __init__(self, engine_path: Optional[str] = None, **kwargs):
		cfg = get_engine_settings("tensorrt")
		self.engine_path = engine_path or cfg.get("engine_path") or os.environ.get("TRTLLM_ENGINE", "models/tensorrt/engine.plan")
		self._initialized = False
		self._runtime = None
		# Store additional config for later use
		self._config = cfg

	def _lazy_init(self):  # pragma: no cover (environment dependent)
		if self._initialized:
			return
		if not os.path.exists(self.engine_path):
			raise FileNotFoundError(f"TensorRT engine file not found: {self.engine_path}")
		try:
			# Try to import and initialize TensorRT-LLM
			import tensorrt_llm
			from tensorrt_llm.runtime import ModelRunner
			
			# Initialize the runtime with the engine
			self._runtime = ModelRunner.from_dir(
				engine_dir=os.path.dirname(self.engine_path),
				lora_dir=None,
				rank=0,
				debug_mode=False
			)
			self._initialized = True
		except ImportError as e:
			raise RuntimeError("tensorrt-llm not installed. Install tensorrt-llm package.") from e
		except Exception as e:
			raise RuntimeError(f"Failed to initialize TensorRT-LLM engine: {e}") from e

	def generate(self, prompt: str, *, max_tokens: int = 128, temperature: float = 0.7) -> str:  # pragma: no cover
		self._lazy_init()
		gen = get_generation_defaults()
		max_tokens = max_tokens if max_tokens is not None else gen.get("max_tokens", 128)
		temperature = temperature if temperature is not None else gen.get("temperature", 0.7)
		
		# Map generation parameters for TensorRT-LLM
		sampling_config = {
			"max_new_tokens": max_tokens,
			"temperature": temperature,
		}
		
		# Add optional parameters if available
		if gen.get("top_p") is not None:
			sampling_config["top_p"] = gen["top_p"]
		if gen.get("top_k") is not None:
			sampling_config["top_k"] = gen["top_k"]
		if gen.get("repeat_penalty") is not None:
			sampling_config["repetition_penalty"] = gen["repeat_penalty"]
		if gen.get("presence_penalty") is not None:
			sampling_config["presence_penalty"] = gen["presence_penalty"]
		if gen.get("frequency_penalty") is not None:
			sampling_config["frequency_penalty"] = gen["frequency_penalty"]
		if gen.get("seed") is not None:
			sampling_config["random_seed"] = gen["seed"]
		
		try:
			# Generate with TensorRT-LLM
			outputs = self._runtime.generate(
				batch_input_ids=[prompt],
				sampling_config=sampling_config,
				streaming=False
			)
			
			if outputs and len(outputs) > 0:
				return outputs[0].strip() or "(vacío)"
			return "(vacío)"
			
		except Exception as e:
			# Fallback to simple hash-based response if TensorRT-LLM fails
			import hashlib
			h = hashlib.sha256((prompt + str(max_tokens) + str(temperature)).encode('utf-8')).hexdigest()[:8]
			return f"[TRTLLM-ERROR:{h}] {str(e)[:50]}"


class LlamaCppEngine(LLMEngine):
	"""llama.cpp Python binding engine loading local GGUF.

	Español: Motor basado en llama.cpp cargando archivos GGUF locales.
	Env vars / Variables de entorno:
	  LLAMA_MODEL or default path models/llama/model.gguf
	"""

	def __init__(self, model_path: Optional[str] = None, n_ctx: Optional[int] = None, **kwargs):
		cfg = get_engine_settings("llama")
		cfg_path = get_llama_model_path()
		self.model_path = model_path or cfg.get("model_path") or os.environ.get("LLAMA_MODEL", cfg_path or "models/llama/model.gguf")
		self.n_ctx = n_ctx or cfg.get("n_ctx", 2048)
		self._llm = None

	def _lazy_init(self):  # pragma: no cover
		if self._llm is not None:
			return
		if not os.path.exists(self.model_path):
			raise FileNotFoundError(f"GGUF model not found: {self.model_path}")
		try:	
			from llama_cpp import Llama  # type: ignore
		except ImportError as e:  # Provide clear guidance
			raise RuntimeError("llama-cpp-python not installed. pip install llama-cpp-python") from e
		# Optional extra settings for constructor
		init_kwargs: Dict[str, Any] = {}
		cfg = get_engine_settings("llama")
		threads = cfg.get("threads")
		if threads:
			init_kwargs["n_threads"] = threads
		self._llm = Llama(
			model_path=self.model_path,
			n_ctx=self.n_ctx,
			logits_all=False,
			verbose=bool(cfg.get("verbose", False)),
			**init_kwargs,
		)

	def generate(self, prompt: str, *, max_tokens: int = 128, temperature: float = 0.7) -> str:  # pragma: no cover
		self._lazy_init()
		gen = get_generation_defaults()
		max_tokens = max_tokens if max_tokens is not None else gen.get("max_tokens", 128)
		temperature = temperature if temperature is not None else gen.get("temperature", 0.7)
		cfg = get_engine_settings("llama")
		stop = cfg.get("stop") or gen.get("stop") or ["\n\n"]
		
		# Map all generation parameters
		call_kwargs = {
			"max_tokens": max_tokens,
			"temperature": temperature,
			"stop": stop,
		}
		
		# Optional advanced parameters
		if gen.get("top_p") is not None:
			call_kwargs["top_p"] = gen["top_p"]
		if gen.get("top_k") is not None:
			call_kwargs["top_k"] = gen["top_k"]
		if gen.get("repeat_penalty") is not None:
			call_kwargs["repeat_penalty"] = gen["repeat_penalty"]
		if gen.get("presence_penalty") is not None:
			call_kwargs["presence_penalty"] = gen["presence_penalty"]
		if gen.get("frequency_penalty") is not None:
			call_kwargs["frequency_penalty"] = gen["frequency_penalty"]
		if gen.get("seed") is not None:
			call_kwargs["seed"] = gen["seed"]
			
		out = self._llm(prompt, **call_kwargs)
		return out.get("choices", [{}])[0].get("text", "").strip() or "(vacío)"


class OllamaEngine(LLMEngine):
	"""Ollama API engine.

	Español: Motor que usa la API de Ollama.
	Env vars: OLLAMA_MODEL (default 'llama3.2'), OLLAMA_HOST (default 'http://localhost:11434')
	"""

	def __init__(self, model: Optional[str] = None, host: Optional[str] = None):
		cfg = get_engine_settings("ollama")
		self.model = model or cfg.get("model") or os.environ.get("OLLAMA_MODEL", "llama3.2")
		self.host = host or cfg.get("host") or os.environ.get("OLLAMA_HOST", "http://localhost:11434")
		self._check_connection()

	def _check_connection(self):
		try:
			import requests
		except ImportError:
			raise RuntimeError("requests not installed. pip install requests") from ImportError
		try:
			resp = requests.get(f"{self.host}/api/tags", timeout=5)
			resp.raise_for_status()
		except Exception as e:
			raise RuntimeError(f"Cannot connect to Ollama at {self.host}: {e}") from e

	def generate(self, prompt: str, *, max_tokens: int = 128, temperature: float = 0.7) -> str:
		import requests
		gen = get_generation_defaults()
		max_tokens = max_tokens if max_tokens is not None else gen.get("max_tokens", 128)
		temperature = temperature if temperature is not None else gen.get("temperature", 0.7)
		
		# Build options with all supported parameters
		options = {
			"num_predict": max_tokens,
			"temperature": temperature,
		}
		
		# Map additional parameters supported by Ollama
		if gen.get("top_p") is not None:
			options["top_p"] = gen["top_p"]
		if gen.get("top_k") is not None:
			options["top_k"] = gen["top_k"]
		if gen.get("repeat_penalty") is not None:
			options["repeat_penalty"] = gen["repeat_penalty"]
		if gen.get("presence_penalty") is not None:
			options["presence_penalty"] = gen["presence_penalty"]
		if gen.get("frequency_penalty") is not None:
			options["frequency_penalty"] = gen["frequency_penalty"]
		if gen.get("seed") is not None:
			options["seed"] = gen["seed"]
		if gen.get("stop"):
			options["stop"] = gen["stop"]
			
		payload = {
			"model": self.model,
			"prompt": prompt,
			"stream": False,
			"options": options
		}
		resp = requests.post(f"{self.host}/api/generate", json=payload)
		resp.raise_for_status()
		data = resp.json()
		return data.get("response", "").strip() or "(vacío)"


def get_engine(kind: str = "mock", **kwargs) -> LLMEngine:
	"""Factory to obtain an engine instance.

	kind: 'mock' (default), 'tensorrt', 'llama', 'llamaconda', 'ollama'
	Español: Factoría para obtener instancia del motor.
	"""
	if kind == "mock":
		return MockDeterministicEngine()
	if kind == "tensorrt":
		cfg = get_engine_settings("tensorrt") if 'get_engine_settings' in globals() else {}
		kwargs = {**cfg, **kwargs}
		return TensorRTLLMEngine(**kwargs)
	if kind in ("llama", "llamaconda"):
		cfg = get_engine_settings("llama") if 'get_engine_settings' in globals() else {}
		kwargs = {**cfg, **kwargs}
		return LlamaCppEngine(**kwargs)
	if kind == "ollama":
		cfg = get_engine_settings("ollama") if 'get_engine_settings' in globals() else {}
		kwargs = {**cfg, **kwargs}
		return OllamaEngine(**kwargs)
	raise ValueError(f"Unknown engine kind: {kind}")


__all__ = [
	"LLMEngine",
	"MockDeterministicEngine",
	"TensorRTLLMEngine",
	"get_engine",
]

