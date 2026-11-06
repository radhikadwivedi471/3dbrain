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
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen, QPolygonF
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
# Theme
# ---------------------------------------------------------------------------

#: Terminal-style theme: deep navy canvas, dashed cyan card, bracket pills.
DARK_STYLESHEET = """
QWidget {
    color: #e6edf3;
    font-family: Consolas, "Cascadia Mono", "DejaVu Sans Mono", monospace;
    font-size: 13px;
}
QMainWindow { background-color: #0a0e17; }
QWidget#central { background-color: #0a0e17; }
QFrame#card {
    background-color: #0d1524;
    border: 2px dashed #3dd0f2;
    border-radius: 16px;
}
QFrame#sourcePanel {
    background-color: #0e1728;
    border: 1px solid #1e3350;
    border-radius: 10px;
}
QFrame#dashPanel {
    background-color: #0b1322;
    border: 2px dashed #2a6f9a;
    border-radius: 12px;
}
QFrame#separator {
    border: none;
    border-top: 1px dashed #1f3b52;
    max-height: 1px;
    background-color: transparent;
}
QLabel { background-color: transparent; }
QLabel#title {
    color: #3dd0f2;
    font-size: 20px;
    font-weight: 700;
}
QLabel#dimLabel { color: #8fa0b8; }
QLabel#hint { color: #8fa0b8; }
QLabel#value { color: #e6edf3; }
QLabel#error { color: #f4506e; }
QLabel#warning { color: #f0b429; }
QLabel#footer { color: #8fa0b8; font-size: 12px; }
QLabel#diagnostics { color: #41556b; font-size: 11px; }
QComboBox {
    background-color: #0b1322;
    border: 1px solid #2a6f9a;
    border-radius: 8px;
    padding: 6px 12px;
    min-height: 24px;
    color: #e6edf3;
}
QComboBox:hover { border-color: #3dd0f2; }
QComboBox:disabled {
    color: #41556b;
    border-color: #1e3350;
    background-color: #0b1322;
}
QComboBox::drop-down {
    subcontrol-origin: padding;
    subcontrol-position: right center;
    width: 26px;
    border: none;
}
QComboBox::down-arrow {
    image: url("__ARROW_DOWN__");
    width: 12px;
    height: 8px;
}
QComboBox QAbstractItemView {
    background-color: #0b1322;
    border: 1px solid #2a6f9a;
    color: #e6edf3;
    selection-background-color: #12405c;
    selection-color: #e6edf3;
    outline: 0;
}
QComboBox QAbstractItemView::item {
    padding: 6px 10px;
    min-height: 20px;
}
QComboBox QAbstractItemView::item:disabled {
    color: #41556b;
    background-color: transparent;
}
QPushButton {
    background-color: transparent;
    border: none;
    border-radius: 8px;
    padding: 7px 16px;
    font-weight: 600;
    color: #e6edf3;
}
QPushButton:hover { background-color: #16233a; }
QPushButton:pressed { background-color: #0b1322; }
QPushButton:disabled { color: #34455a; background-color: transparent; }
QPushButton#pillCyan {
    border: 1px solid #3dd0f2;
    color: #3dd0f2;
    background-color: #0a1c28;
}
QPushButton#pillCyan:hover { background-color: #10283a; }
QPushButton#pillCyan:disabled {
    border: 1px solid #274055;
    color: #41556b;
    background-color: transparent;
}
QPushButton#pillGreen {
    border: 2px solid #34d399;
    color: #34d399;
    background-color: #0a2018;
    padding: 8px 26px;
    border-radius: 10px;
}
QPushButton#pillGreen:hover { background-color: #10301f; }
QPushButton#pillGreen:disabled {
    border: 2px solid #1f3d33;
    color: #35544a;
    background-color: transparent;
}
QPushButton#pillRed {
    border: 2px solid #f4506e;
    color: #f4506e;
    background-color: #24101a;
    padding: 8px 26px;
    border-radius: 10px;
}
QPushButton#pillRed:hover { background-color: #33121f; }
QPushButton#pillRed:disabled {
    border: 2px solid #3f2530;
    color: #5c3d47;
    background-color: transparent;
}
QPushButton#ghost {
    color: #5f7d95;
    padding: 6px 10px;
    font-weight: 400;
}
QPushButton#ghost:hover { background-color: #16233a; color: #8fb3cc; }
QPushButton#ghost:disabled { color: #34455a; background-color: transparent; }
QGroupBox {
    background-color: #0b1322;
    border: 1px solid #1e3350;
    border-radius: 8px;
    margin-top: 14px;
    padding-top: 8px;
    font-weight: 600;
    color: #8fa0b8;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 6px;
}
"""

#: Absolute path to the combo drop-down triangle (QSS resolves relative
#: paths against the app directory, which differs between python/pythonw).
DARK_STYLESHEET = DARK_STYLESHEET.replace(
    "__ARROW_DOWN__",
    os.path.join(os.path.dirname(__file__), "arrow_down.png").replace("\\", "/"),
)

_STATE_COLORS: dict[AppState, str] = {
    AppState.DISCONNECTED: "#8fa0b8",
    AppState.DISCOVERING: "#f0b429",
    AppState.CONNECTING: "#f0b429",
    AppState.ANALYZING_DEVICE: "#f0b429",
    AppState.PREPARING: "#f0b429",
    AppState.READY: "#34d399",
    AppState.RUNNING: "#3dd0f2",
    AppState.STOPPING: "#f0b429",
    AppState.ERROR: "#f4506e",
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
        prefix = QLabel("Status:")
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
        color = _STATE_COLORS.get(state, "#8fa0b8")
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
        caption = QLabel("EEG Source:")
        caption.setObjectName("dimLabel")
        self.combo = QComboBox()
        self.combo.setPlaceholderText("No streams — press ↻ to discover")
        self.combo.setSizePolicy(QSizePolicy.Policy.Expanding,
                                 QSizePolicy.Policy.Fixed)
        self.refresh_button = QPushButton("↻")
        self.refresh_button.setObjectName("ghost")
        self.refresh_button.setToolTip("Discover LSL streams")
        self.connect_button = QPushButton("[ CONNECT ]")
        self.connect_button.setObjectName("pillCyan")
        self.disconnect_button = QPushButton("[ DISCONNECT ]")
        self.disconnect_button.setObjectName("ghost")
        row.addWidget(caption)
        row.addWidget(self.combo, stretch=1)
        row.addWidget(self.refresh_button)
        row.addWidget(self.connect_button)
        row.addWidget(self.disconnect_button)
        outer.addLayout(row)

        self.status_label = QLabel("Press ↻ to discover LSL streams.")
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
        super().__init__("Device / EEG", parent)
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
        super().__init__("Model", parent)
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

#: Channels drawn simultaneously (a readable subset of 32).
MAX_PLOT_CHANNELS = 8

#: Visible time window (seconds).
PLOT_WINDOW_S = 5.0

_PLOT_COLORS = (
    "#7dd3fc",
    "#f472b6",
    "#4ade80",
    "#facc15",
    "#c084fc",
    "#fb923c",
    "#38bdf8",
    "#a3e635",
)


def _draw_pulse_icon(
    painter: QPainter, cx: float, top: float, width: float, color: str
) -> float:
    """Draw a square-wave pulse glyph; returns the icon's bottom y."""
    height = width * 0.34
    pen = QPen(QColor(color), 3)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    painter.setPen(pen)
    left = cx - width / 2.0
    y_top = top + height * 0.12
    y_bot = top + height * 0.88
    mid = top + height / 2.0
    pts = (
        (0.00, mid), (0.10, mid), (0.10, y_top), (0.34, y_top),
        (0.34, y_bot), (0.58, y_bot), (0.58, y_top), (0.82, y_top),
        (0.82, mid), (1.00, mid),
    )
    path = QPainterPath(QPointF(left + pts[0][0] * width, pts[0][1]))
    for fx, fy in pts[1:]:
        path.lineTo(left + fx * width, fy)
    painter.drawPath(path)
    return top + height


class EegPlotWidget(QWidget):
    """Scrolling multi-channel EEG trace (presentation view only).

    ``configure`` records the displayed subset of channels; ``push``
    appends one validated ``CommonEEG`` chunk into a bounded per-channel
    ring (only the displayed subset is retained, at most
    ``PLOT_WINDOW_S`` + 1 s of samples). Reading/plotting never mutates
    the samples — the scientific engine consumes the very same objects
    independently.
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(180)
        self._ch_names: list[str] = []
        self._subset: np.ndarray = np.zeros(0, dtype=np.int64)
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
        """(Re)establish the displayed channel subset and ring size."""
        n = len(ch_names)
        k = min(MAX_PLOT_CHANNELS, n)
        if k <= 0:
            self._subset = np.zeros(0, dtype=np.int64)
        elif k == 1:
            self._subset = np.zeros(1, dtype=np.int64)
        else:
            # evenly spaced subset so frontal/central/occipital all show
            self._subset = np.round(
                np.linspace(0, n - 1, k)
            ).astype(np.int64)
        self._ch_names = [str(ch_names[i]) for i in self._subset]
        self._sfreq = max(float(sfreq), 1e-6)
        self._cap = int((PLOT_WINDOW_S + 1.0) * self._sfreq)
        self._ring = np.zeros((self._ch_names.__len__(), self._cap))
        self._total = 0
        self._n_pushed = 0
        self._ignored = 0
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

    def _paint_placeholder(self, painter: QPainter, rect: QRectF) -> None:
        """Idle-state art: pulse icon + panel titles (presentation only)."""
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        cx = rect.center().x()
        icon_w = min(72.0, max(48.0, rect.width() * 0.14))
        block_h = icon_w * 0.34 + 10 + 18 + 4 + 14
        top = rect.center().y() - block_h / 2.0
        bottom = _draw_pulse_icon(painter, cx, top, icon_w, "#3dd0f2")
        title_font = QFont("Consolas", 13, QFont.Weight.Bold)
        sub_font = QFont("Consolas", 10)
        painter.setFont(title_font)
        painter.setPen(QColor("#e6edf3"))
        title_rect = QRectF(rect.left(), bottom + 8, rect.width(), 20)
        painter.drawText(
            title_rect, Qt.AlignmentFlag.AlignCenter, "EEG SIGNAL"
        )
        painter.setFont(sub_font)
        painter.setPen(QColor("#8fa0b8"))
        sub_rect = QRectF(rect.left(), title_rect.bottom() + 2, rect.width(), 16)
        painter.drawText(
            sub_rect, Qt.AlignmentFlag.AlignCenter, "LIVE PLOT"
        )
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)

    def paintEvent(self, event: Any) -> None:  # noqa: D102 - Qt callback
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        rect = self.rect()
        painter.fillRect(rect, QColor("#0b1322"))
        if self._ring is None or self._ch_names == []:
            self._paint_placeholder(painter, QRectF(rect))
            return

        left, right, top, bottom = 78, 8, 14, 16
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

        label_font = QFont("Consolas", 8)
        time_font = QFont("Consolas", 8)
        start = self._total - window
        for c in range(n_ch):
            y0 = plot.top() + c * row_h
            # ring slice for the visible window
            idx = (start + np.arange(window)) % self._cap
            values = self._ring[c, idx] * 1e6  # V → µV for display
            peak = float(np.max(np.abs(values))) if window else 0.0
            scale = max(peak, 10.0)  # µV floor
            mid = y0 + row_h / 2.0
            # baseline
            painter.setPen(QPen(QColor("#1e2a3d"), 1))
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
            # channel label + scale
            painter.setPen(QColor("#8fa0b8"))
            painter.setFont(label_font)
            painter.drawText(
                QRectF(2, y0, left - 6, row_h),
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight,
                f"{self._ch_names[c]}",
            )
            painter.setPen(QColor("#41556b"))
            painter.drawText(
                QRectF(2, y0 + row_h / 2, left - 6, row_h / 2),
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight,
                f"±{scale:.0f}µV",
            )

        painter.setPen(QColor("#41556b"))
        painter.setFont(time_font)
        painter.drawText(
            QRectF(plot.left(), rect.bottom() - bottom + 2, plot.width(), 12),
            Qt.AlignmentFlag.AlignLeft,
            f"-{window / self._sfreq:.1f} s",
        )
        painter.drawText(
            QRectF(plot.left(), rect.bottom() - bottom + 2, plot.width(), 12),
            Qt.AlignmentFlag.AlignRight,
            "0 s (latest)",
        )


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
        # idle-state art only when neither the Brain nor a message shows
        if self._embedded or self._placeholder.isVisible():
            return
        painter = QPainter(self)
        rect = self.rect()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        cx = rect.center().x()
        block_h = 40 + 10 + 18 + 4 + 14
        top = rect.center().y() - block_h / 2.0
        icon_font = QFont("Segoe UI Emoji", 30)
        if not icon_font.exactMatch():
            icon_font = QFont("Consolas", 26, QFont.Weight.Bold)
        painter.setFont(icon_font)
        painter.setPen(QColor("#a78bfa"))
        painter.drawText(
            QRectF(rect.left(), top, rect.width(), 40),
            Qt.AlignmentFlag.AlignCenter,
            "🧠",
        )
        title_font = QFont("Consolas", 13, QFont.Weight.Bold)
        sub_font = QFont("Consolas", 10)
        painter.setFont(title_font)
        painter.setPen(QColor("#e6edf3"))
        title_rect = QRectF(rect.left(), top + 44, rect.width(), 20)
        painter.drawText(
            title_rect, Qt.AlignmentFlag.AlignCenter, "3D CORTEX"
        )
        painter.setFont(sub_font)
        painter.setPen(QColor("#8fa0b8"))
        painter.drawText(
            QRectF(rect.left(), title_rect.bottom() + 2, rect.width(), 16),
            Qt.AlignmentFlag.AlignCenter,
            "sLORETA ACTIVITY",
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
