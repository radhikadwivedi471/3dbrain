"""Phase 10 presentation widgets (pure Qt; no scientific logic).

All widgets here are dumb views: they receive data prepared elsewhere
(Device Analyzer report, model status, ``CommonEEG`` chunks, the
persistent :class:`~brain_sloreta.visualization.CortexViewer`) and display
it. Nothing in this module runs sLORETA, touches the inverse model or
parses LSL metadata.

The live EEG plot is a lightweight ``QPainter`` view (no additional
plotting dependency): it renders a bounded ring buffer of the *displayed*
subset of channels. The scientific signal consumed by ``RealtimeEngine``
is never modified — the plot reads the same validated ``CommonEEG``
objects through a latest-only slot.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from brain_sloreta.device import DeviceReport
from brain_sloreta.eeg import CommonEEG
from brain_sloreta.gui.state import AppState
from brain_sloreta.gui.workers import StreamEntry

# ---------------------------------------------------------------------------
# Theme — lab instrument / oscilloscope front panel
# ---------------------------------------------------------------------------

#: Instrument chassis: graphite panels, 1px rules, sharp corners, no pills.
#: Numeric readouts are monospace; UI chrome is a normal UI font.
DARK_STYLESHEET = """
QWidget {
    color: #d7dee7;
    font-family: "Segoe UI", "Inter", "Noto Sans", sans-serif;
    font-size: 12px;
}
QMainWindow { background-color: #0b0e13; }
QWidget#central { background-color: #0b0e13; }

QFrame#card {
    background-color: #0f1319;
    border: 1px solid #232a34;
    border-radius: 0;
}
QFrame#headerStrip {
    background-color: #161c25;
    border: none;
    border-bottom: 2px solid #2b3542;
}
QFrame#sourcePanel {
    background-color: #12161d;
    border: 1px solid #232a34;
    border-radius: 0;
}
QFrame#dashPanel {
    background-color: #0d1117;
    border: 1px solid #232a34;
    border-radius: 0;
}
QFrame#panelHeader {
    background-color: #161c25;
    border: none;
    border-bottom: 1px solid #232a34;
}
QFrame#separator {
    border: none;
    border-top: 1px solid #232a34;
    max-height: 1px;
    background-color: transparent;
}

QLabel { background-color: transparent; }
QLabel#title {
    color: #e8eef5;
    font-size: 13px;
    font-weight: 700;
}
QLabel#panelTitle {
    color: #8b98a8;
    font-size: 11px;
    font-weight: 700;
}
QLabel#readout {
    color: #9fb0c3;
    font-family: Consolas, "Cascadia Mono", "DejaVu Sans Mono", monospace;
    font-size: 11px;
}
QLabel#dimLabel { color: #7d8a99; font-weight: 600; }
QLabel#hint { color: #7d8a99; }
QLabel#value { color: #d7dee7; }
QLabel#error { color: #ff7b8a; }
QLabel#warning { color: #e8b45a; }
QLabel#footer {
    color: #7d8a99;
    font-family: Consolas, "Cascadia Mono", "DejaVu Sans Mono", monospace;
    font-size: 11px;
}
QLabel#diagnostics {
    color: #5d6b7c;
    font-family: Consolas, "Cascadia Mono", "DejaVu Sans Mono", monospace;
    font-size: 11px;
}

QComboBox {
    background-color: #0d1117;
    border: 1px solid #2b3542;
    border-radius: 0;
    padding: 5px 10px;
    min-height: 22px;
    color: #d7dee7;
}
QComboBox:hover { border-color: #39c0e8; }
QComboBox:focus { border-color: #39c0e8; }
QComboBox:disabled {
    color: #4d5a6b;
    border-color: #1c232d;
    background-color: #0d1117;
}
QComboBox::drop-down {
    subcontrol-origin: padding;
    subcontrol-position: right center;
    width: 24px;
    border: none;
    border-left: 1px solid #2b3542;
}
QComboBox::down-arrow {
    image: url("__ARROW_DOWN__");
    width: 10px;
    height: 7px;
}
QComboBox QAbstractItemView {
    background-color: #0d1117;
    border: 1px solid #2b3542;
    color: #d7dee7;
    selection-background-color: #1d3646;
    selection-color: #e8eef5;
    outline: 0;
}
QComboBox QAbstractItemView::item {
    padding: 5px 9px;
    min-height: 18px;
}
QComboBox QAbstractItemView::item:disabled {
    color: #4d5a6b;
    background-color: transparent;
}

QPushButton {
    background-color: #161c25;
    border: 1px solid #2b3542;
    border-radius: 0;
    padding: 6px 14px;
    font-weight: 600;
    color: #d7dee7;
}
QPushButton:hover { background-color: #1d2530; border-color: #3a4657; }
QPushButton:pressed { background-color: #0d1117; }
QPushButton:disabled {
    color: #4d5a6b;
    background-color: #10141a;
    border-color: #1c232d;
}
QPushButton#pillCyan {
    border: 1px solid #2b7f9e;
    color: #7fd6f0;
    background-color: #10222c;
}
QPushButton#pillCyan:hover { background-color: #153040; border-color: #39c0e8; }
QPushButton#pillCyan:disabled {
    border-color: #1c232d;
    color: #4d5a6b;
    background-color: #10141a;
}
QPushButton#pillGreen {
    border: 1px solid #2ea56a;
    color: #6fe0ab;
    background-color: #0f2318;
    padding: 8px 30px;
    font-weight: 700;
}
QPushButton#pillGreen:hover { background-color: #14301f; border-color: #45c98a; }
QPushButton#pillGreen:disabled {
    border-color: #1c2a22;
    color: #3f5c4e;
    background-color: #10141a;
}
QPushButton#pillRed {
    border: 1px solid #c23b4e;
    color: #ff8f9d;
    background-color: #25121a;
    padding: 8px 30px;
    font-weight: 700;
}
QPushButton#pillRed:hover { background-color: #33161f; border-color: #e05468; }
QPushButton#pillRed:disabled {
    border-color: #2a1c21;
    color: #6b454e;
    background-color: #10141a;
}
QPushButton#ghost {
    background-color: transparent;
    border: 1px solid transparent;
    color: #7d8a99;
    padding: 5px 9px;
    font-weight: 500;
}
QPushButton#ghost:hover {
    background-color: #161c25;
    border-color: #2b3542;
    color: #b7c3d1;
}
QPushButton#ghost:disabled {
    color: #4d5a6b;
    background-color: transparent;
    border-color: transparent;
}
QPushButton#pager {
    background-color: transparent;
    border: 1px solid #232a34;
    color: #7d8a99;
    padding: 0 5px;
    font-weight: 600;
    font-size: 11px;
    min-width: 22px;
    max-height: 16px;
}
QPushButton#pager:hover {
    background-color: #161c25;
    border-color: #2b3542;
    color: #d7dee7;
}
QPushButton#pager:disabled {
    color: #3d4653;
    background-color: transparent;
    border-color: #1a212b;
}
QPushButton#pager:checked {
    background-color: #1d2530;
    border-color: #3a4657;
    color: #d7dee7;
}
QPushButton#pager:checked:disabled {
    background-color: #141920;
    border-color: #232a34;
    color: #5d6b7c;
}

QGroupBox {
    background-color: #12161d;
    border: 1px solid #232a34;
    border-radius: 0;
    margin-top: 13px;
    padding-top: 7px;
    font-weight: 600;
    color: #8b98a8;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 9px;
    padding: 0 6px;
    background-color: #161c25;
}
"""

#: Absolute path to the combo drop-down triangle (QSS resolves relative
#: paths against the app directory, which differs between python/pythonw).
DARK_STYLESHEET = DARK_STYLESHEET.replace(
    "__ARROW_DOWN__",
    os.path.join(os.path.dirname(__file__), "arrow_down.png").replace("\\", "/"),
)

_STATE_COLORS: dict[AppState, str] = {
    AppState.DISCONNECTED: "#7d8a99",
    AppState.DISCOVERING: "#e8b45a",
    AppState.CONNECTING: "#e8b45a",
    AppState.ANALYZING_DEVICE: "#e8b45a",
    AppState.PREPARING: "#e8b45a",
    AppState.READY: "#45c98a",
    AppState.RUNNING: "#39c0e8",
    AppState.STOPPING: "#e8b45a",
    AppState.ERROR: "#ff7b8a",
}

_STATE_LABELS: dict[AppState, str] = {
    AppState.DISCONNECTED: "DISCONNECTED",
    AppState.DISCOVERING: "DISCOVERING",
    AppState.CONNECTING: "CONNECTING",
    AppState.ANALYZING_DEVICE: "ANALYZING DEVICE",
    AppState.PREPARING: "PREPARING MODEL",
    AppState.READY: "READY",
    AppState.RUNNING: "RUNNING",
    AppState.STOPPING: "STOPPING",
    AppState.ERROR: "ERROR",
}


def state_label(state: AppState) -> str:
    """Human-readable label for one application state."""
    return _STATE_LABELS.get(state, state.value.upper())


# ---------------------------------------------------------------------------
# State indicator
# ---------------------------------------------------------------------------


class StateIndicator(QWidget):
    """Status line: colored dot + state text + optional detail message."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        prefix = QLabel("STATE")
        prefix.setObjectName("dimLabel")
        self._dot = QLabel("●")
        self._badge = QLabel("DISCONNECTED")
        self._detail = QLabel("")
        self._detail.setObjectName("hint")
        self._detail.setWordWrap(False)
        layout.addWidget(prefix)
        layout.addWidget(self._dot)
        layout.addWidget(self._badge)
        layout.addSpacing(6)
        layout.addWidget(self._detail, stretch=1)
        self.set_state(AppState.DISCONNECTED, "")

    @property
    def badge_text(self) -> str:
        """Displayed state label (for tests/validation)."""
        return self._badge.text()

    @property
    def detail_text(self) -> str:
        """Displayed detail message (for tests/validation)."""
        return self._detail.text()

    def set_state(self, state: AppState, detail: str = "") -> None:
        self._badge.setText(state_label(state))
        color = _STATE_COLORS.get(state, "#7d8a99")
        self._dot.setStyleSheet(f"color: {color}; font-size: 13px;")
        self._badge.setStyleSheet(
            f"color: {color}; font-weight: 700; background-color: transparent;"
        )
        self._detail.setText(detail)
        self._detail.setObjectName(
            "error" if state is AppState.ERROR else "hint"
        )
        # re-polish so the objectName-driven stylesheet applies
        self._detail.style().unpolish(self._detail)
        self._detail.style().polish(self._detail)


# ---------------------------------------------------------------------------
# LSL stream list
# ---------------------------------------------------------------------------


class StreamListWidget(QFrame):
    """LSL source row: dropdown + Refresh / Connect / Disconnect."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("sourcePanel")
        outer = QVBoxLayout(self)
        outer.setContentsMargins(12, 10, 12, 10)
        outer.setSpacing(8)

        row = QHBoxLayout()
        row.setSpacing(8)
        caption = QLabel("EEG SOURCE")
        caption.setObjectName("dimLabel")
        self.combo = QComboBox()
        self.combo.setPlaceholderText("No streams — press DISCOVER to scan")
        self.combo.setSizePolicy(QSizePolicy.Policy.Expanding,
                                 QSizePolicy.Policy.Fixed)
        self.refresh_button = QPushButton("DISCOVER")
        self.refresh_button.setObjectName("ghost")
        self.refresh_button.setToolTip("Discover LSL streams")
        self.connect_button = QPushButton("CONNECT")
        self.connect_button.setObjectName("pillCyan")
        self.disconnect_button = QPushButton("DISCONNECT")
        self.disconnect_button.setObjectName("ghost")
        row.addWidget(caption)
        row.addWidget(self.combo, stretch=1)
        row.addWidget(self.refresh_button)
        row.addWidget(self.connect_button)
        row.addWidget(self.disconnect_button)
        outer.addLayout(row)

        self.status_label = QLabel("Press DISCOVER to scan for LSL streams.")
        self.status_label.setObjectName("hint")
        outer.addWidget(self.status_label)

        self._streams: list[StreamEntry] = []
        self.set_actions(refresh=True, connect=False, disconnect=False)

    # -- data ---------------------------------------------------------------

    def set_streams(self, entries: Sequence[StreamEntry]) -> None:
        """Replace the discovered-stream list (empty list = no streams)."""
        self._streams = list(entries)
        self.combo.blockSignals(True)
        self.combo.clear()
        for entry in self._streams:
            label = (
                f"{entry.name}   |   type={entry.stream_type}   |   "
                f"{entry.channel_count} ch   |   "
                f"{entry.srate:g} Hz   |   src={entry.source_id or '-'}"
            )
            if not entry.is_eeg:
                label += "   [not EEG — cannot connect]"
            self.combo.addItem(label, entry)
            item = self.combo.model().item(self.combo.count() - 1)
            if not entry.is_eeg and item is not None:
                item.setFlags(
                    item.flags()
                    & ~Qt.ItemFlag.ItemIsSelectable
                    & ~Qt.ItemFlag.ItemIsEnabled
                )
        if self._streams:
            eeg_idx = next(
                (
                    i
                    for i, e in enumerate(self._streams)
                    if e.is_eeg
                ),
                None,
            )
            if eeg_idx is not None:
                self.combo.setCurrentIndex(eeg_idx)
        self.combo.blockSignals(False)
        if not self._streams:
            self.status_label.setText(
                "No LSL streams found — is the source running?"
            )
            self.status_label.setObjectName("warning")
        else:
            n_eeg = sum(1 for e in self._streams if e.is_eeg)
            self.status_label.setText(
                f"{len(self._streams)} stream(s) found, {n_eeg} EEG."
            )
            self.status_label.setObjectName("hint")
        self.status_label.style().unpolish(self.status_label)
        self.status_label.style().polish(self.status_label)
        self._sync_connect_button()

    def selected(self) -> StreamEntry | None:
        """The selected EEG stream (None when nothing usable is selected)."""
        entry = self.combo.currentData()
        return entry if isinstance(entry, StreamEntry) and entry.is_eeg else None

    @property
    def streams(self) -> tuple[StreamEntry, ...]:
        """All discovered streams (display order)."""
        return tuple(self._streams)

    def select_source_id(self, source_id: str) -> bool:
        """Select the stream with ``source_id``; returns found/selected."""
        for i, entry in enumerate(self._streams):
            if entry.source_id == source_id:
                if self.combo.currentIndex() != i:
                    self.combo.setCurrentIndex(i)
                return self.selected() is not None
        return False

    def set_status(self, text: str, level: str = "hint") -> None:
        self.status_label.setText(text)
        self.status_label.setObjectName(level)
        self.status_label.style().unpolish(self.status_label)
        self.status_label.style().polish(self.status_label)

    def set_list_enabled(self, enabled: bool) -> None:
        self.combo.setEnabled(enabled)
        self.refresh_button.setEnabled(enabled)

    # -- actions ------------------------------------------------------------

    def set_actions(
        self, *, refresh: bool, connect: bool, disconnect: bool
    ) -> None:
        self.refresh_button.setEnabled(refresh)
        self.disconnect_button.setEnabled(disconnect)
        self._connect_enabled = connect
        self._sync_connect_button()

    def _sync_connect_button(self) -> None:
        self.connect_button.setEnabled(
            bool(getattr(self, "_connect_enabled", False))
            and self.selected() is not None
        )


# ---------------------------------------------------------------------------
# Device / EEG metadata panel
# ---------------------------------------------------------------------------


def _fmt_meta(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


class DevicePanel(QGroupBox):
    """Connection/device metadata from the existing Device Analyzer path."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__("DEVICE / EEG", parent)
        grid = QGridLayout(self)
        grid.setVerticalSpacing(3)
        self._labels: dict[str, QLabel] = {}
        rows = (
            ("channels", "Channels"),
            ("eeg_channels", "EEG channels"),
            ("sfreq", "Sampling rate"),
            ("reference", "Reference"),
            ("coordinate_frame", "Coordinate frame"),
            ("geometry", "Montage / geometry"),
            ("bads", "Bad channels"),
            ("channel_names", "Channel names"),
            ("device_metadata", "Device metadata"),
            ("messages", "Analyzer messages"),
        )
        for r, (key, caption) in enumerate(rows):
            grid.addWidget(QLabel(caption + ":"), r, 0)
            value = QLabel("-")
            value.setObjectName("value")
            value.setWordWrap(True)
            if key in ("channel_names", "device_metadata", "messages"):
                value.setFont(QFont("Consolas", 9))
            self._labels[key] = value
            grid.addWidget(value, r, 1)

    def clear(self) -> None:
        for label in self._labels.values():
            label.setText("-")
            label.setObjectName("value")
            label.style().unpolish(label)
            label.style().polish(label)

    def texts(self) -> dict[str, str]:
        """Current displayed field texts (for tests/validation asserts)."""
        return {key: label.text() for key, label in self._labels.items()}

    def set_report(
        self, report: DeviceReport, stream: StreamEntry | None = None
    ) -> None:
        meta = report.metadata_summary or {}
        names = list(meta.get("channel_names", []))
        shown = ", ".join(names[:16])
        if len(names) > 16:
            shown += f", … (+{len(names) - 16})"
        device = meta.get("device_metadata", {}) or {}
        device_str = (
            ", ".join(f"{k}={_fmt_meta(v)}" for k, v in list(device.items())[:6])
            or "-"
        )
        geometry = report.geometry
        self._set("channels", str(report.n_channels))
        self._set("eeg_channels", str(report.n_eeg_channels))
        self._set(
            "sfreq", f"{report.sfreq:g} Hz"
            + (f"  (stream {stream.name!r})" if stream else "")
        )
        self._set("reference", _fmt_meta(meta.get("reference", "-")))
        self._set("coordinate_frame", _fmt_meta(meta.get("coordinate_frame")))
        self._set(
            "geometry",
            f"{geometry.source} ({geometry.coordinate_frame})"
            if geometry is not None
            else "MISSING",
        )
        self._set("bads", ", ".join(meta.get("bads", [])) or "none")
        self._set("channel_names", shown or "-")
        self._set("device_metadata", device_str)
        messages = list(report.issues) + list(report.warnings)
        label = self._labels["messages"]
        if messages:
            label.setText("; ".join(messages))
            label.setObjectName(
                "error" if report.issues else "warning"
            )
        else:
            label.setText("OK — analyzer found no issues.")
            label.setObjectName("value")
        label.style().unpolish(label)
        label.style().polish(label)

    def _set(self, key: str, text: str) -> None:
        label = self._labels[key]
        label.setText(text or "-")
        label.setObjectName("value")
        label.style().unpolish(label)
        label.style().polish(label)


# ---------------------------------------------------------------------------
# Model status panel
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelStatus:
    """Runtime model readiness — always derived from real objects/state."""

    anatomy: str = "-"
    source_space: str = "-"
    n_sources: int | None = None
    forward: str = "NOT PREPARED"
    inverse: str = "NOT PREPARED"
    sloreta: str = "NOT PREPARED"
    detail: str = ""

    @classmethod
    def not_prepared(cls) -> "ModelStatus":
        return cls()

    @classmethod
    def from_pipeline(
        cls, anatomy: Any, sloreta: Any, config: Any
    ) -> "ModelStatus":
        """Build status from the objects produced by the prepare stage.

        ``READY`` is only reported when the corresponding object actually
        exists (never hard-coded); failures carry the error detail.
        """
        n_sources = getattr(anatomy, "n_sources", None)
        prepared = anatomy is not None and sloreta is not None
        ready = "READY (cached or prepared)" if prepared else "NOT PREPARED"
        return cls(
            anatomy=str(getattr(config, "anatomy", "-")),
            source_space=str(getattr(config, "source_space", "-")),
            n_sources=int(n_sources) if n_sources is not None else None,
            forward=ready,
            inverse=ready,
            sloreta=ready,
            detail="" if prepared else "pipeline not prepared",
        )

    @classmethod
    def failed(cls, message: str) -> "ModelStatus":
        return cls(
            forward="ERROR",
            inverse="ERROR",
            sloreta="ERROR",
            detail=message,
        )


class ModelPanel(QGroupBox):
    """Anatomy / source space / forward / inverse / sLORETA status."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__("MODEL STATUS", parent)
        grid = QGridLayout(self)
        grid.setVerticalSpacing(3)
        self._labels: dict[str, QLabel] = {}
        rows = (
            ("anatomy", "Anatomy"),
            ("source_space", "Source space"),
            ("n_sources", "Sources"),
            ("forward", "Forward"),
            ("inverse", "Inverse"),
            ("sloreta", "sLORETA"),
            ("detail", "Detail"),
        )
        for r, (key, caption) in enumerate(rows):
            grid.addWidget(QLabel(caption + ":"), r, 0)
            value = QLabel("-")
            value.setObjectName("value")
            value.setWordWrap(True)
            self._labels[key] = value
            grid.addWidget(value, r, 1)
        self.set_status(ModelStatus.not_prepared())

    def texts(self) -> dict[str, str]:
        """Current displayed field texts (for tests/validation asserts)."""
        return {key: label.text() for key, label in self._labels.items()}

    def set_status(self, status: ModelStatus) -> None:
        texts = {
            "anatomy": status.anatomy,
            "source_space": status.source_space,
            "n_sources": str(status.n_sources) if status.n_sources else "-",
            "forward": status.forward,
            "inverse": status.inverse,
            "sloreta": status.sloreta,
            "detail": status.detail or "-",
        }
        for key, text in texts.items():
            label = self._labels[key]
            label.setText(text)
            level = "value"
            upper = text.upper()
            if upper.startswith("ERROR"):
                level = "error"
            elif upper.startswith("NOT PREPARED") or text == "-":
                level = "hint"
            label.setObjectName(level)
            label.style().unpolish(label)
            label.style().polish(label)


# ---------------------------------------------------------------------------
# Live EEG plot (QPainter; presentation only)
# ---------------------------------------------------------------------------

#: Channels drawn simultaneously — the page size of the channel pager.
MAX_PLOT_CHANNELS = 8

#: Visible time window (seconds).
PLOT_WINDOW_S = 5.0

#: Muted instrument palette: distinguishable on graphite, no candy hues.
_PLOT_COLORS = (
    "#5ec8e8",
    "#e8875a",
    "#8fd09a",
    "#d9c369",
    "#b39ae0",
    "#e87fa0",
    "#6fa3e0",
    "#a8cf6f",
)

#: Graticule / trace ink (single source of truth for the plot restyle).
_GRID_MAJOR = "#1e2732"
_GRID_MINOR = "#161c25"
_GRID_ROW = "#1a212b"
_BASELINE = "#232c38"
_GUTTER_BG = "#0a0e13"
_TEXT_DIM = "#5d6b7c"
_TEXT_LABEL = "#8b98a8"
_TEXT_HL = "#d7dee7"
_PLOT_BG = "#0d1117"


class EegPlotWidget(QWidget):
    """Scrolling multi-channel EEG trace (presentation view only).

    ``configure`` records every configured channel and selects page 0 of the
    channel pager; ``push`` appends one validated ``CommonEEG`` chunk into a
    bounded per-channel ring holding only the channels of the *current*
    page (at most ``PLOT_WINDOW_S`` + 1 s of samples). Paging is a display
    concern only — the scientific engine consumes the very same objects and
    always sees every channel.
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(180)
        self._all_names: list[str] = []
        self._ch_names: list[str] = []
        self._subset: np.ndarray = np.zeros(0, dtype=np.int64)
        self._page = 0
        self._sfreq = 500.0
        self._cap = 0
        self._ring: np.ndarray | None = None  # (k, cap)
        self._total = 0
        self._n_pushed = 0
        self._ignored = 0

    # -- configuration -----------------------------------------------------

    @property
    def channel_labels(self) -> tuple[str, ...]:
        return tuple(self._ch_names)

    @property
    def n_points(self) -> int:
        """Samples currently retained in the plot ring."""
        return min(self._total, self._cap) if self._ring is not None else 0

    @property
    def n_pushed(self) -> int:
        """Chunks accepted since the last configure/clear."""
        return self._n_pushed

    @property
    def n_ignored(self) -> int:
        """Chunks rejected (channel-count mismatch after configure)."""
        return self._ignored

    @property
    def display_channels(self) -> tuple[str, ...]:
        """The plotted subset of channel names."""
        return tuple(self._ch_names)

    def configure(self, ch_names: Sequence[str], sfreq: float) -> None:
        """(Re)establish the full channel list, current page and ring size."""
        self._all_names = [str(ch) for ch in ch_names]
        self._page = 0
        self._sfreq = max(float(sfreq), 1e-6)
        self._cap = int((PLOT_WINDOW_S + 1.0) * self._sfreq)
        self._n_pushed = 0
        self._ignored = 0
        self._apply_page()

    # -- channel pager (display only: never touches the science) -----------

    @property
    def all_channel_names(self) -> tuple[str, ...]:
        """Every configured channel, across all pages."""
        return tuple(self._all_names)

    @property
    def n_pages(self) -> int:
        """Number of channel pages (always at least 1)."""
        n = len(self._all_names)
        return max(1, (n + MAX_PLOT_CHANNELS - 1) // MAX_PLOT_CHANNELS)

    @property
    def sfreq(self) -> float:
        """Sampling rate last supplied to :meth:`configure`."""
        return self._sfreq

    @property
    def page_index(self) -> int:
        """Zero-based index of the page currently drawn."""
        return self._page

    @property
    def page_label(self) -> str:
        """``"1-8/32"`` — 1-based inclusive range of drawn channels."""
        if not self._all_names:
            return "0/0"
        if self._subset.size == 0:
            return f"0/{len(self._all_names)}"
        lo = int(self._subset[0]) + 1
        hi = int(self._subset[-1]) + 1
        return f"{lo}-{hi}/{len(self._all_names)}"

    @property
    def has_prev_page(self) -> bool:
        """Whether ``prev_page`` would move back a page."""
        return self._page > 0

    @property
    def has_next_page(self) -> bool:
        """Whether ``next_page`` would advance a page."""
        return self._page + 1 < self.n_pages

    def set_page(self, page: int) -> bool:
        """Select a page (clamped); True when the drawn page changed."""
        target = max(0, min(int(page), self.n_pages - 1))
        if target == self._page:
            return False
        self._page = target
        self._apply_page()
        return True

    def next_page(self) -> bool:
        """Advance one page (clamped); True when the drawn page changed."""
        return self.set_page(self._page + 1)

    def prev_page(self) -> bool:
        """Move back one page (clamped); True when the drawn page changed."""
        return self.set_page(self._page - 1)

    def _apply_page(self) -> None:
        """Re-point the drawn subset at the current page and reset the ring."""
        n = len(self._all_names)
        self._page = max(0, min(self._page, max(self.n_pages - 1, 0)))
        if n <= 0:
            self._subset = np.zeros(0, dtype=np.int64)
        else:
            start = self._page * MAX_PLOT_CHANNELS
            stop = min(start + MAX_PLOT_CHANNELS, n)
            self._subset = np.arange(start, stop, dtype=np.int64)
        self._ch_names = [self._all_names[int(i)] for i in self._subset]
        self._ring = np.zeros((len(self._ch_names), self._cap))
        self._total = 0
        self.update()

    def clear(self) -> None:
        if self._ring is not None:
            self._ring[:] = 0.0
        self._total = 0
        self._n_pushed = 0
        self._ignored = 0
        self.update()

    # -- data ingestion (GUI thread only) -----------------------------------

    def push(self, chunk: CommonEEG) -> bool:
        """Append one chunk's displayed channels; returns accepted flag."""
        if self._ring is None or self._subset.size == 0:
            return False
        data = np.asarray(chunk.data)
        if data.ndim != 2 or data.shape[0] != int(chunk.n_channels):
            self._ignored += 1
            return False
        if data.shape[0] <= int(self._subset.max()):
            self._ignored += 1
            return False
        src = data[self._subset, :]  # (k, n) — read-only view, never mutated
        k, n = src.shape
        if n >= self._cap:
            src = src[:, -self._cap:]
            n = self._cap
            self._ring[:] = 0.0
            self._ring[:, :n] = src
            self._total = n
        else:
            pos = self._total % self._cap
            first = min(n, self._cap - pos)
            self._ring[:, pos : pos + first] = src[:, :first]
            if first < n:
                self._ring[:, : n - first] = src[:, first:]
            self._total += n
        self._n_pushed += 1
        self.update()
        return True

    # -- painting ----------------------------------------------------------

    def _draw_graticule(
        self, painter: QPainter, plot: QRectF, window: int
    ) -> None:
        """Instrument graticule: 0.5 s minor / 1.0 s major time lines."""
        duration = max(window / self._sfreq, 1e-6)
        t = 0.0
        while t <= duration + 1e-9:
            x = plot.right() - (t / duration) * plot.width()
            major = abs(t - round(t)) < 1e-6
            painter.setPen(QPen(QColor(_GRID_MAJOR if major else _GRID_MINOR), 1))
            painter.drawLine(QPointF(x, plot.top()), QPointF(x, plot.bottom()))
            t += 0.5
        n_ch = len(self._ch_names)
        if n_ch:
            row_h = plot.height() / n_ch
            painter.setPen(QPen(QColor(_GRID_ROW), 1))
            for c in range(n_ch + 1):
                y = plot.top() + c * row_h
                painter.drawLine(
                    QPointF(plot.left(), y), QPointF(plot.right(), y)
                )

    def _paint_placeholder(self, painter: QPainter, rect: QRectF) -> None:
        """Idle state: graticule + NO SIGNAL readout (presentation only)."""
        left, right, top, bottom = 86, 8, 14, 18
        plot = QRectF(
            left, top, rect.width() - left - right, rect.height() - top - bottom
        )
        painter.fillRect(QRectF(rect.left(), rect.top(), left, rect.height()),
                         QColor(_GUTTER_BG))
        if plot.width() <= 4 or plot.height() <= 4:
            return
        self._draw_graticule(
            painter, plot, int(PLOT_WINDOW_S * self._sfreq)
        )
        painter.setFont(QFont("Consolas", 11, QFont.Weight.Bold))
        painter.setPen(QColor(_TEXT_HL))
        painter.drawText(
            plot, Qt.AlignmentFlag.AlignCenter, "NO SIGNAL"
        )
        painter.setFont(QFont("Consolas", 9))
        painter.setPen(QColor(_TEXT_DIM))
        sub = QRectF(plot.left(), plot.center().y() + 16, plot.width(), 16)
        painter.drawText(
            sub, Qt.AlignmentFlag.AlignCenter, "AWAITING EEG STREAM"
        )

    def paintEvent(self, event: Any) -> None:  # noqa: D102 - Qt callback
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        rect = self.rect()
        painter.fillRect(rect, QColor(_PLOT_BG))
        left, right, top, bottom = 86, 8, 14, 18
        painter.fillRect(
            QRectF(rect.left(), rect.top(), left, rect.height()),
            QColor(_GUTTER_BG),
        )
        if self._ring is None or self._ch_names == []:
            self._paint_placeholder(painter, QRectF(rect))
            return

        plot = QRectF(
            left, top, rect.width() - left - right, rect.height() - top - bottom
        )
        if plot.width() <= 4 or plot.height() <= 4:
            return
        n_ch = len(self._ch_names)
        row_h = plot.height() / n_ch
        window = min(
            self.n_points, int(PLOT_WINDOW_S * self._sfreq)
        )
        if window < 2 or self._total < 2:
            self._paint_placeholder(painter, QRectF(rect))
            return

        self._draw_graticule(painter, plot, window)

        label_font = QFont("Consolas", 8)
        time_font = QFont("Consolas", 8)
        start = self._total - window
        duration = window / self._sfreq
        for c in range(n_ch):
            y0 = plot.top() + c * row_h
            # ring slice for the visible window
            idx = (start + np.arange(window)) % self._cap
            values = self._ring[c, idx] * 1e6  # V → µV for display
            # The raw recording carries large per-channel DC offsets (the
            # reference recording reaches ~30 mV). An oscilloscope is
            # baseline-referenced, so remove the window mean before scaling;
            # otherwise every trace pins to one edge of its row.
            values = values - float(np.mean(values))
            peak = float(np.max(np.abs(values))) if window else 0.0
            scale = max(peak, 10.0)  # µV floor
            mid = y0 + row_h / 2.0
            # per-channel baseline
            painter.setPen(QPen(QColor(_BASELINE), 1))
            painter.drawLine(
                QPointF(plot.left(), mid), QPointF(plot.right(), mid)
            )
            # trace (paint-only decimation)
            stride = max(1, window // int(max(plot.width(), 1)))
            xs = np.arange(0, window, stride, dtype=float)
            ys = mid - (values[::stride] / scale) * (row_h * 0.42)
            poly = QPolygonF(
                [QPointF(plot.left() + x, float(y)) for x, y in zip(xs, ys)]
            )
            painter.setPen(QPen(QColor(_PLOT_COLORS[c % len(_PLOT_COLORS)]), 1))
            painter.drawPolyline(poly)
            # gutter: channel name + full-scale range
            painter.setPen(QColor(_TEXT_LABEL))
            painter.setFont(label_font)
            painter.drawText(
                QRectF(4, y0, left - 10, row_h),
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight,
                f"{self._ch_names[c]}",
            )
            painter.setPen(QColor(_TEXT_DIM))
            painter.drawText(
                QRectF(4, y0 + row_h / 2, left - 10, row_h / 2),
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight,
                f"±{scale:.0f} µV",
            )

        # time axis: edge labels + one label per interior 1 s gridline
        painter.setPen(QColor(_TEXT_DIM))
        painter.setFont(time_font)
        axis = QRectF(plot.left(), rect.bottom() - bottom + 3, plot.width(), 12)
        painter.drawText(axis, Qt.AlignmentFlag.AlignLeft, f"−{duration:.1f} s")
        painter.drawText(axis, Qt.AlignmentFlag.AlignRight, "0 s")
        t = 1.0
        while t < duration - 0.05:
            x = plot.right() - (t / duration) * plot.width()
            painter.drawText(
                QRectF(x - 20, axis.top(), 40, 12),
                Qt.AlignmentFlag.AlignCenter,
                f"−{t:.0f}",
            )
            t += 1.0


# ---------------------------------------------------------------------------
# Cortex host (embedding wrapper; visualization logic stays outside)
# ---------------------------------------------------------------------------


class CortexHost(QWidget):
    """Isolated wrapper that embeds the Phase 9.5 Brain window.

    The persistent :class:`CortexViewer` remains authoritative: this widget
    only reparents the Brain's Qt window into the main window layout (the
    one embedding concern that *is* a GUI concern). If reparenting is not
    possible the placeholder text explains that the cortex window stays a
    separate window — visualization logic is never moved here.
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        # message label: hidden until embedding fails (then it explains)
        self._placeholder = QLabel("")
        self._placeholder.setObjectName("hint")
        self._placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._placeholder.setWordWrap(True)
        self._placeholder.hide()
        self._layout.addWidget(self._placeholder)
        self._brain_id: int | None = None
        self._embedded = False

    @property
    def embedded(self) -> bool:
        return self._embedded

    @property
    def embedded_brain_id(self) -> int | None:
        return self._brain_id

    def paintEvent(self, event: Any) -> None:  # noqa: D102 - Qt callback
        # idle-state text only when neither the Brain nor a message shows
        if self._embedded or self._placeholder.isVisible():
            return
        painter = QPainter(self)
        rect = self.rect()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        painter.fillRect(rect, QColor(_PLOT_BG))
        painter.setPen(QColor(_TEXT_HL))
        painter.setFont(QFont("Consolas", 11, QFont.Weight.Bold))
        painter.drawText(
            QRectF(rect.left(), rect.center().y() - 24, rect.width(), 20),
            Qt.AlignmentFlag.AlignCenter,
            "NO SOURCE ESTIMATE",
        )
        painter.setPen(QColor(_TEXT_DIM))
        painter.setFont(QFont("Consolas", 9))
        painter.drawText(
            QRectF(rect.left(), rect.center().y() + 2, rect.width(), 16),
            Qt.AlignmentFlag.AlignCenter,
            "CONNECT + START TO RENDER",
        )

    def embed(self, viewer: Any) -> bool:
        """Embed ``viewer``'s Brain window; returns success."""
        if self._embedded:
            return True
        try:
            brain = viewer.brain
            if brain is None:
                raise RuntimeError("viewer has no Brain yet")
            window = brain.plotter.window()
            self._placeholder.hide()
            self._layout.addWidget(window, stretch=1)
            self._brain_id = id(brain)
            self._embedded = True
            self.update()
            return True
        except Exception:
            self._placeholder.setText(
                "Cortex window could not be embedded — it stays a "
                "separate window (visualization unchanged)."
            )
            self._placeholder.show()
            return False
