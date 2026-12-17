"""Structured logging helpers used across the platform."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from .config import resolve_path

_LOGGERS: dict[str, logging.Logger] = {}

LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"


def setup_logging(
    name: str = "industrialguard",
    level: str = "INFO",
    log_file: str | Path | None = None,
) -> logging.Logger:
    """Configure and return a logger with stdout and optional file handlers.

    The function is idempotent: repeated calls with the same name do not duplicate
    handlers, which matters for Streamlit reruns and FastAPI reloads.
    """
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, str(level).upper(), logging.INFO))
    logger.propagate = False

    if not logger.handlers:
        formatter = logging.Formatter(LOG_FORMAT)
        stdout_handler = logging.StreamHandler(sys.stdout)
        stdout_handler.setFormatter(formatter)
        logger.addHandler(stdout_handler)

        if log_file is not None:
            path = resolve_path(log_file)
            path.parent.mkdir(parents=True, exist_ok=True)
            file_handler = logging.FileHandler(path, encoding="utf-8")
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)

    _LOGGERS[name] = logger
    return logger


def get_logger(name: str = "industrialguard") -> logging.Logger:
    """Return a configured logger, creating a default one if necessary."""
    if name in _LOGGERS:
        return _LOGGERS[name]
    return setup_logging(name=name)
