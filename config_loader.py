"""Global configuration loader.

English / Español
=================
Loads `config.yaml` at project root providing access to global settings like model paths.

Carga `config.yaml` en la raíz del proyecto dando acceso a rutas de modelos globales.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional
import yaml

_CONFIG_CACHE: Dict[str, Any] | None = None
_CONFIG_PATH: Optional[Path] = None
_GEN_OVERRIDES: Dict[str, Any] = {}


def _candidate_paths() -> List[Path]:
    """Return candidate paths to look for config.yaml.

    Order of precedence:
    1) Environment variable APP_CONFIG (absolute or relative)
    2) Same directory as this file: <module_dir>/config.yaml
    3) Project root guess (parent): <module_dir>/../config.yaml
    4) config folder in project: <module_dir>/../config/config.yaml
    """
    paths: List[Path] = []
    # 1) Env override
    import os
    env_path = os.environ.get("APP_CONFIG") or os.environ.get("LLM_APP_CONFIG")
    if env_path:
        paths.append(Path(env_path))
    # 2) Module dir
    module_dir = Path(__file__).parent
    paths.append(module_dir / "config.yaml")
    # 3) Parent root guess
    root_guess = module_dir.parent
    paths.append(root_guess / "config.yaml")
    # 4) config/ subfolder
    paths.append(root_guess / "config" / "config.yaml")
    # 5) Current working directory as a last resort (useful in ad-hoc runs)
    try:
        cwd = Path.cwd()
        paths.append(cwd / "config.yaml")
        paths.append(cwd / "config" / "config.yaml")
    except Exception:
        pass
    # Deduplicate while preserving order
    uniq: List[Path] = []
    seen: set[str] = set()
    for p in paths:
        key = str(p.resolve()) if p.is_absolute() else str(p)
        if key not in seen:
            seen.add(key)
            uniq.append(p)
    return uniq


def load_config(force: bool = False) -> Dict[str, Any]:
    """Load configuration from YAML using robust path resolution.

    Returns an empty dict if no readable config is found.
    """
    global _CONFIG_CACHE, _CONFIG_PATH
    if _CONFIG_CACHE is not None and not force:
        return _CONFIG_CACHE

    for candidate in _candidate_paths():
        try:
            if candidate.exists() and candidate.is_file():
                # Skip zero-length files (common with interrupted syncs)
                if candidate.stat().st_size == 0:
                    continue
                text = candidate.read_text(encoding="utf-8")
                # Guard against files that exist but are effectively empty
                if not text.strip():
                    continue
                data = yaml.safe_load(text) or {}
                if isinstance(data, dict):
                    _CONFIG_CACHE = data
                    _CONFIG_PATH = candidate.resolve()
                    return _CONFIG_CACHE
        except Exception:
            # Try next candidate on any error
            continue

    # Nothing found
    _CONFIG_CACHE = {}
    _CONFIG_PATH = None
    return _CONFIG_CACHE


def get_llama_model_path() -> str | None:
    cfg = load_config()
    return cfg.get("llama_model_path")

def get_default_engine() -> str | None:
    cfg = load_config()
    # Prefer engines.default if present, else top-level default_engine
    engines = cfg.get("engines", {}) or {}
    if isinstance(engines, dict):
        val = engines.get("default")
        if isinstance(val, str) and val:
            return val
    return cfg.get("default_engine")

def get_default_eval_engine() -> str | None:
    cfg = load_config()
    engines = cfg.get("engines", {}) or {}
    if isinstance(engines, dict):
        val = engines.get("eval_default")
        if isinstance(val, str) and val:
            return val
    return cfg.get("default_eval_engine")

def get_engine_settings(kind: str) -> dict:
    cfg = load_config()
    engines = cfg.get("engines", {}) or {}
    return engines.get(kind, {})

def get_prompt_name(task: str, fallback: str) -> str:
    cfg = load_config()
    prompts = cfg.get("prompts", {}) or {}
    return prompts.get(task, fallback)

def get_generation_defaults() -> dict:
    cfg = load_config()
    base = cfg.get("generation_defaults", {}) or {}
    # Apply runtime overrides if provided
    if _GEN_OVERRIDES:
        merged = {**base, **_GEN_OVERRIDES}
        return {k: v for k, v in merged.items() if v is not None and v != ""}
    return base

def get_app_settings() -> dict:
    cfg = load_config()
    return cfg.get("app", {}) or {}

__all__ = [
    "load_config", 
    "get_llama_model_path", 
    "get_default_engine", 
    "get_default_eval_engine",
    "get_engine_settings",
    "get_prompt_name",
    "get_generation_defaults",
    "get_app_settings",
]


def get_config_path() -> str | None:
    """Return the resolved config path, if any."""
    # Ensure load attempted
    if _CONFIG_PATH is None and _CONFIG_CACHE is None:
        load_config()
    return str(_CONFIG_PATH) if _CONFIG_PATH else None

__all__.append("get_config_path")


def set_generation_overrides(**kwargs) -> None:
    """Set runtime generation overrides (e.g., max_tokens, temperature, top_p, top_k, penalties, seed, stop).

    Pass None to skip a key. Empty strings are ignored.
    """
    global _GEN_OVERRIDES
    # Normalize keys and remove Nones/empties
    clean = {k: v for k, v in kwargs.items() if v is not None and v != ""}
    _GEN_OVERRIDES.update(clean)


def clear_generation_overrides() -> None:
    global _GEN_OVERRIDES
    _GEN_OVERRIDES.clear()

__all__ += ["set_generation_overrides", "clear_generation_overrides"]

