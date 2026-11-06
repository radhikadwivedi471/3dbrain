"""Phase 10 application bootstrap: QApplication + MainWindow + exec loop.

No scientific logic lives here — only Qt application plumbing. Model
preparation, LSL I/O and sLORETA all happen in the existing modules via
:class:`~brain_sloreta.gui.main_window.MainWindow`.
"""

from __future__ import annotations

import os
import sys
from typing import Sequence

os.environ.setdefault("QT_API", "pyside6")  # one binding for GUI + pyvistaqt


def run_app(argv: Sequence[str] | None = None) -> int:
    """Create the QApplication + MainWindow, run the event loop, exit clean."""
    from PySide6.QtWidgets import QApplication

    from brain_sloreta.gui.main_window import MainWindow

    args = list(sys.argv if argv is None else argv)
    app = QApplication.instance()
    if app is None:
        app = QApplication(args)
    app.setApplicationName("Brain sLORETA")
    app.setOrganizationName("brain-sloreta")

    window = MainWindow()
    window.show()
    code = app.exec()
    window.shutdown()  # idempotent: closeEvent already ran on window close
    return int(code)
