"""Application entry point.

Starts logging and (in later phases) the PySide6 application.
No scientific calculations belong in this module.
"""

from __future__ import annotations

import sys

from brain_sloreta.config import default_config
from brain_sloreta.logging_setup import get_logger, setup_logging


def main() -> int:
    """Initialize logging and report the active scientific configuration."""
    setup_logging()
    log = get_logger("main")
    config = default_config()
    log.info(
        "Scientific configuration: anatomy=%s source_space=%s method=%s "
        "window=%.2fs update=%.2fs sfreq=%.1f Hz",
        config.anatomy,
        config.source_space,
        config.inverse_method,
        config.window_seconds,
        config.update_seconds,
        config.sampling_rate,
    )
    log.info("GUI startup is implemented in Phase 10.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
