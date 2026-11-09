"""Shared bootstrap for the standalone example / validation drivers.

Every driver is run as ``python examples/<name>.py`` from any working
directory, so importing this module first puts the project root on
``sys.path``. It also provides the one helper all drivers repeat: a line
log that prints to the console (cp1252-safe on Windows) and keeps the
lines for the UTF-8 validation log written at the end.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

#: Where every driver writes its UTF-8 validation log.
VALIDATION_DIR: Path = PROJECT_ROOT / "validation"

#: The project's single test recording; every driver uses this one.
REFERENCE_RECORDING: str = "eyeblinknishant"


class Log:
    """Line log: prints each line and collects it for the log file."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.lines: list[str] = []

    def __call__(self, message: str = "") -> None:
        self.lines.append(message)
        # degrade only when the console codepage cannot hold the text
        # (cp1252 on legacy Windows terminals); the file stays UTF-8
        enc = getattr(sys.stdout, "encoding", None) or "ascii"
        try:
            message.encode(enc)
        except UnicodeEncodeError:
            message = message.encode(enc, "replace").decode(enc)
        print(message, flush=True)

    def write(self) -> Path:
        """Write every collected line as UTF-8; returns the path written."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text("\n".join(self.lines) + "\n", encoding="utf-8")
        return self.path
