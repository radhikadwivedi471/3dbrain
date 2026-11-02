"""Tests for logging infrastructure."""

from __future__ import annotations

import logging
from pathlib import Path

from brain_sloreta.logging_setup import get_logger, setup_logging


class TestSetupLogging:
    def test_idempotent_handlers(self) -> None:
        setup_logging()
        n_before = len(logging.getLogger().handlers)
        setup_logging()
        assert len(logging.getLogger().handlers) == n_before

    def test_file_handler_created(self, tmp_path: Path) -> None:
        log_file = tmp_path / "nested" / "app.log"
        setup_logging(log_file=log_file)
        get_logger("test").info("hello")
        for handler in logging.getLogger().handlers:
            handler.flush()
        assert log_file.exists()
        assert "hello" in log_file.read_text(encoding="utf-8")

    def test_namespaced_logger(self) -> None:
        logger = get_logger("eeg")
        assert logger.name == "brain_sloreta.eeg"
