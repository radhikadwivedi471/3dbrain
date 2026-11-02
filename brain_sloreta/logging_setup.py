"""Structured logging configuration for the application.

Kept separate from :mod:`brain_sloreta.config` so that configuration
remains a pure scientific-settings module.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

LOG_FORMAT: str = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
DATE_FORMAT: str = "%Y-%m-%d %H:%M:%S"


def setup_logging(
    level: int = logging.INFO,
    log_file: Path | None = None,
) -> None:
    """Configure the root logger once, safely.

    Idempotent: repeated calls replace existing handlers instead of
    duplicating them.

    Parameters
    ----------
    level
        Root logging level.
    log_file
        Optional file handler destination. Parent directories are created.
    """
    root = logging.getLogger()
    root.setLevel(level)

    for handler in list(root.handlers):
        root.removeHandler(handler)
        handler.close()

    formatter = logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT)

    stream_handler = logging.StreamHandler(stream=sys.stderr)
    stream_handler.setFormatter(formatter)
    root.addHandler(stream_handler)

    if log_file is not None:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(formatter)
        root.addHandler(file_handler)


def get_logger(name: str) -> logging.Logger:
    """Return a namespaced logger under the application root namespace."""
    return logging.getLogger(f"brain_sloreta.{name}")
