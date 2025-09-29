from __future__ import annotations

import logging
from typing import Optional
from config_loader import get_app_settings


_LEVELS = {
    "debug": logging.DEBUG,
    "info": logging.INFO,
    "warning": logging.WARNING,
    "error": logging.ERROR,
    "critical": logging.CRITICAL,
}


def setup_logging(level_override: Optional[str] = None) -> None:
    cfg = get_app_settings()
    level_name = (level_override or cfg.get("verbosity") or "info").lower()
    level = _LEVELS.get(level_name, logging.INFO)

    # force=True ensures reconfiguration if basicConfig was called earlier
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        force=True,
    )

    logging.getLogger(__name__).debug("Logging initialized at %s", level_name)
