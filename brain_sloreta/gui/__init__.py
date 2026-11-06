"""Phase 10: PySide6 desktop GUI shell (presentation/orchestration only).

Importing this package forces a *single* Qt binding for the whole
process: PySide6. The Phase 9.5 visualization stack (pyvistaqt → qtpy)
honors ``QT_API``, so the MNE Brain window and the GUI share one binding.
This must be set before the first qtpy import — hence at package import
time, before any visualization module is imported.
"""

from __future__ import annotations

import os

os.environ.setdefault("QT_API", "pyside6")

from brain_sloreta.gui.state import (  # noqa: E402  (env must be set first)
    AppState,
    InvalidTransition,
    StateMachine,
    TRANSITIONS,
)

__all__ = [
    "AppState",
    "InvalidTransition",
    "MainWindow",
    "StateMachine",
    "TRANSITIONS",
    "run_app",
]


def __getattr__(name: str):  # noqa: D401 - lazy attribute access
    """Lazily expose GUI classes (keeps ``import brain_sloreta.gui`` fast)."""
    if name == "MainWindow":
        from brain_sloreta.gui.main_window import MainWindow

        return MainWindow
    if name == "run_app":
        from brain_sloreta.gui.app import run_app

        return run_app
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
