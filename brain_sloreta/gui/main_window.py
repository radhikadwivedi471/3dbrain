"""Phase 10 main window: a thin PySide6 orchestration/presentation layer.

Architecture (most important rule)::

    INPUT (LSL) → CommonEEG → Device Analyzer → Model → RealtimeEngine
        → sLORETA → Phase 9.5 CortexViewer → PySide6 GUI

The window *calls* existing project APIs; it contains no sLORETA math,
no forward/inverse/BEM/source-space logic, no preprocessing and no
device-analysis implementation. Its own logic is limited to:

* the explicit :class:`~brain_sloreta.gui.state.StateMachine`,
* spawning background workers (:mod:`brain_sloreta.gui.workers`),
* pumping the existing latest-only visualization bridge on the GUI
  thread (Phase 9.5 GUI-thread enforcement is respected),
* presenting Device Analyzer / model status in plain widgets.

Threading: discovery + connect/prepare run in ``QThread`` workers; the
Phase 8 engine owns its own worker thread; every MNE/VTK/bridge call
happens on this (GUI) thread via a ``QTimer`` run tick. Shutdown stops
realtime, drains the bridge, closes the viewer and joins all workers.
"""

from __future__ import annotations

import dataclasses
import time
from collections.abc import Sequence
from typing import Any, Callable

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from brain_sloreta.config import ScientificConfig, default_config
from brain_sloreta.eeg import CommonEEG
from brain_sloreta.logging_setup import get_logger
from brain_sloreta.lsl_replay import DisplayInlet
from brain_sloreta.realtime import LslStreamSource, RealtimeEngine
from brain_sloreta.visualization import (
    CortexViewer,
    RealtimeCortexBridge,
    VisualizationConfig,
)

from brain_sloreta.gui.state import AppState, InvalidTransition, StateMachine
from brain_sloreta.gui.widgets import (
    DARK_STYLESHEET,
    ColorScaleBar,
    CortexHost,
    DevicePanel,
    EegPlotWidget,
    ModelPanel,
    ModelStatus,
    StreamListWidget,
)
from brain_sloreta.gui.workers import (
    ConnectResult,
    ConnectWorker,
    DiscoveryWorker,
    LatestEegSlot,
    StreamEntry,
    TappedSampleSource,
    wait_qthread,
)

logger = get_logger("gui.main")

#: Run-tick interval (ms): EEG push every tick; cortex pump rate-limited.
RUN_TICK_MS = 30

#: Minimum seconds between cortex VTK renders on the GUI thread.
CORTEX_PUMP_MIN_INTERVAL_S = 0.10

#: Consecutive visualization failures (e.g. VTK out-of-memory) before the
#: run is failed; a single OOM only skips that frame — EEG and the
#: scientific engine keep running.
VIZ_FAILURE_LIMIT = 5

#: Free physical RAM (MiB) below which START logs a low-memory warning.
LOW_RAM_WARN_MB = 600.0


def _available_ram_mb() -> float | None:
    """Best-effort free physical RAM in MiB (``None`` when unavailable)."""
    import ctypes
    import platform

    if platform.system() != "Windows":
        return None
    try:
        class _MemoryStatusEx(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = _MemoryStatusEx()
        status.dwLength = ctypes.sizeof(_MemoryStatusEx)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(
            ctypes.byref(status)
        ):
            return None
        return float(status.ullAvailPhys) / (1024.0 * 1024.0)
    except Exception:  # noqa: BLE001 - diagnostics never block START
        return None


def _default_engine_factory(
    sloreta: Any,
    source: Any,
    *,
    config: ScientificConfig,
    on_result: Callable[[Any], None],
) -> RealtimeEngine:
    return RealtimeEngine(
        sloreta, source, config=config, on_result=on_result
    )


class MainWindow(QMainWindow):
    """The Phase 10 desktop shell around the existing scientific system.

    Parameters
    ----------
    config
        Scientific configuration (window/step/sfreq — unchanged).
    viz_config
        Phase 9.5 visualization configuration (tests pass
        ``offscreen=True``; production defaults to an onscreen brain).
    viewer
        Optional pre-built persistent :class:`CortexViewer` (tests inject
        one; production creates it during model preparation — exactly one
        Brain for the whole application lifetime).
    engine_factory / connect_factory
        Injection seams for tests; production defaults build the real
        :class:`~brain_sloreta.realtime.RealtimeEngine` and
        :class:`~brain_sloreta.gui.workers.ConnectWorker`.
    montage_name
        Standard montage used by the Device Analyzer only when the
        stream carries no electrode positions (never inferred from a
        device name).
    """

    def __init__(
        self,
        config: ScientificConfig | None = None,
        *,
        viz_config: VisualizationConfig | None = None,
        viewer: CortexViewer | None = None,
        engine_factory: Callable[..., Any] | None = None,
        connect_factory: Callable[..., Any] | None = None,
        montage_name: str = "standard_1020",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._config = config or default_config()
        self._viz_config = viz_config or VisualizationConfig(
            subject="fsaverage",
            surf="pial",
            hemi="both",
            # sLORETA standard spectrum: dark blue (min) → cyan → green →
            # yellow → red (max); "hot" (black-red-white) is not the
            # sLORETA/eLORETA convention
            colormap="jet",
            # MNE's own default (add_data None → 7): 1 left every mesh
            # vertex its raw value — a speckled "dots" look
            smoothing_steps=7,
            # display transform only: end-of-window sample, not a science change
            reduction="latest",
            offscreen=False,
            views="dorsal",
            # the panel header carries the compact unnumbered scale strip
            # (ColorScaleBar); MNE's own scalar bar is far too wide and
            # labels its ticks with numbers nobody reads here
            colorbar=False,
            transparent=False,
            # percentile scale held between refreshes (not first-frame latch)
            clim={"kind": "percentile", "percentiles": [5.0, 50.0, 99.0]},
        )
        self._engine_factory = engine_factory or _default_engine_factory
        self._connect_factory = connect_factory or ConnectWorker
        self._montage_name = montage_name

        # -- session components (created by the flows) --------------------
        self._viewer: CortexViewer | None = viewer
        self._bridge: RealtimeCortexBridge | None = None
        self._engine: RealtimeEngine | None = None
        self._connect_result: ConnectResult | None = None
        self._entry: StreamEntry | None = None
        self._discovery: DiscoveryWorker | None = None
        self._connect_worker: ConnectWorker | None = None
        self._shutting_down = False
        self._last_error = ""
        self._last_cortex_pump_perf: float = 0.0
        self._run_started_perf: float | None = None
        self._viz_pump_count_at_start: int = 0
        self._viz_consecutive_failures: int = 0

        # -- state machine ------------------------------------------------
        self._machine = StateMachine(
            AppState.DISCONNECTED, on_transition=self._on_transition
        )

        # -- presentation-only EEG tap ------------------------------------
        self._eeg_slot = LatestEegSlot()
        # GUI-owned second LSL inlet for smooth display; None → engine tap
        self._display_inlet: DisplayInlet | None = None
        self._display_produced = False

        self._build_ui()
        self._sync_actions()

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        self.setWindowTitle("Brain sLORETA — Real-time EEG Source Localization")
        self.setMinimumSize(1024, 620)
        # default size: designed 1180x780, clamped to the screen work area
        # (small laptop screens would otherwise push the footer off-screen);
        # 48px covers the window frame + title bar on this layout.
        screen = QApplication.primaryScreen()
        avail = screen.availableGeometry() if screen is not None else None
        target_w, target_h = 1180, 780
        if avail is not None:
            target_w = min(target_w, max(avail.width() - 48, 1024))
            target_h = min(target_h, max(avail.height() - 48, 620))
        self.resize(target_w, target_h)
        self.setStyleSheet(DARK_STYLESHEET)

        central = QWidget()
        central.setObjectName("central")
        root = QVBoxLayout(central)
        root.setContentsMargins(10, 8, 10, 8)
        root.setSpacing(0)

        # -- instrument chassis --------------------------------------------
        card = QFrame()
        card.setObjectName("card")
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(0, 0, 0, 0)
        card_layout.setSpacing(0)

        # header strip removed: the card starts with the source row

        body = QVBoxLayout()
        body.setContentsMargins(14, 10, 14, 10)
        body.setSpacing(8)

        # -- source row: label + dropdown + transport/details controls --------
        self.start_button = QPushButton("START")
        self.start_button.setObjectName("pillGreen")
        self.stop_button = QPushButton("STOP")
        self.stop_button.setObjectName("pillRed")
        self.details_button = QPushButton("DETAILS")
        self.details_button.setObjectName("ghost")
        self.stream_list = StreamListWidget(
            trailing=(self.start_button, self.stop_button, self.details_button)
        )
        body.addWidget(self.stream_list)

        # -- two panels, each with an instrument header bar ------------------
        panels = QHBoxLayout()
        panels.setSpacing(10)

        self.eeg_panel = QFrame()
        self.eeg_panel.setObjectName("dashPanel")
        eeg_box = QVBoxLayout(self.eeg_panel)
        eeg_box.setContentsMargins(0, 0, 0, 0)
        eeg_box.setSpacing(0)
        self.eeg_page_prev = QPushButton("◀")
        self.eeg_page_prev.setObjectName("pager")
        self.eeg_page_prev.setFixedHeight(16)
        self.eeg_page_prev.setToolTip("Previous page of channels")
        self.eeg_page_next = QPushButton("▶")
        self.eeg_page_next.setObjectName("pager")
        self.eeg_page_next.setFixedHeight(16)
        self.eeg_page_next.setToolTip("Next page of channels")
        eeg_header = _panel_header(
            "EEG SIGNAL",
            trailing=(self.eeg_page_prev, self.eeg_page_next),
        )
        eeg_box.addWidget(eeg_header)
        self.eeg_plot = EegPlotWidget()
        self.eeg_plot.configure((), 500.0)
        eeg_box.addWidget(self.eeg_plot, stretch=1)
        self.eeg_panel.setMinimumHeight(160)

        self.cortex_panel = QFrame()
        self.cortex_panel.setObjectName("dashPanel")
        cortex_box = QVBoxLayout(self.cortex_panel)
        cortex_box.setContentsMargins(0, 0, 0, 0)
        cortex_box.setSpacing(0)
        self.view_top_button = QPushButton("TOP")
        self.view_top_button.setObjectName("pager")
        self.view_top_button.setCheckable(True)
        self.view_top_button.setFixedHeight(16)
        self.view_top_button.setToolTip("Camera from above (dorsal)")
        self.view_side_button = QPushButton("SIDE")
        self.view_side_button.setObjectName("pager")
        self.view_side_button.setCheckable(True)
        self.view_side_button.setFixedHeight(16)
        self.view_side_button.setToolTip("Camera from the side (lateral)")
        self._view_group = QButtonGroup(self)
        self._view_group.setExclusive(True)
        self._view_group.addButton(self.view_top_button)
        self._view_group.addButton(self.view_side_button)
        start_view = self._viz_config.views
        if not isinstance(start_view, str):
            start_view = str(start_view[0]) if len(start_view) else "dorsal"
        if start_view == "lateral":
            self.view_side_button.setChecked(True)
        else:
            self.view_top_button.setChecked(True)
        self.cortex_scale = ColorScaleBar(self._viz_config.colormap)
        self.rate_label = QLabel("sci – Hz · viz – Hz")
        self.rate_label.setObjectName("rateReadout")
        self.rate_label.setToolTip(
            "Measured scientific update rate and cortex render rate"
        )
        cortex_header = _panel_header(
            "SOURCE ESTIMATE · sLORETA",
            trailing=(
                self.view_top_button,
                self.view_side_button,
                self.rate_label,
                self.cortex_scale,
            ),
        )
        cortex_box.addWidget(cortex_header)
        self.cortex_host = CortexHost()
        cortex_box.addWidget(self.cortex_host, stretch=1)
        self.cortex_panel.setMinimumHeight(160)

        panels.addWidget(self.eeg_panel, stretch=1)
        panels.addWidget(self.cortex_panel, stretch=1)
        body.addLayout(panels, stretch=1)

        # -- collapsible Device / Model detail drawer (hidden by default) -----
        self.details_frame = QFrame()
        details_box = QHBoxLayout(self.details_frame)
        details_box.setContentsMargins(0, 4, 0, 0)
        details_box.setSpacing(12)
        self.device_panel = DevicePanel()
        self.model_panel = ModelPanel()
        details_box.addWidget(self.device_panel, stretch=1)
        details_box.addWidget(self.model_panel, stretch=1)
        self.details_frame.hide()
        body.addWidget(self.details_frame)

        card_layout.addLayout(body, stretch=1)
        root.addWidget(card)
        self.setCentralWidget(central)

        self.stream_list.refresh_button.clicked.connect(self.refresh_streams)
        self.stream_list.connect_button.clicked.connect(self.connect_selected)
        self.stream_list.disconnect_button.clicked.connect(
            self.disconnect_stream
        )
        self.stream_list.combo.currentIndexChanged.connect(self._sync_actions)
        self.start_button.clicked.connect(self.start_acquisition)
        self.stop_button.clicked.connect(self.stop_acquisition)
        self.details_button.clicked.connect(self._toggle_details)
        self.eeg_page_prev.clicked.connect(lambda: self._flip_eeg_page(-1))
        self.eeg_page_next.clicked.connect(lambda: self._flip_eeg_page(+1))
        self.view_top_button.clicked.connect(
            lambda: self._set_cortex_view("dorsal")
        )
        self.view_side_button.clicked.connect(
            lambda: self._set_cortex_view("lateral")
        )

        # single run tick: EEG first every tick; cortex pump rate-limited
        self._run_timer = QTimer(self)
        self._run_timer.setInterval(RUN_TICK_MS)
        self._run_timer.timeout.connect(self._on_run_tick)
        self._sync_pager()

    def _flip_eeg_page(self, delta: int) -> None:
        """Move the EEG panel to the previous/next channel page."""
        plot = self.eeg_plot
        if delta > 0:
            plot.next_page()
        else:
            plot.prev_page()
        self._sync_pager()

    def _sync_pager(self) -> None:
        """Refresh the channel-pager switches."""
        plot = self.eeg_plot
        self.eeg_page_prev.setEnabled(plot.has_prev_page)
        self.eeg_page_next.setEnabled(plot.has_next_page)

    def _set_cortex_view(self, view: str) -> None:
        """Switch the cortex camera (presentation only; no data changes)."""
        self._viz_config = dataclasses.replace(self._viz_config, views=view)
        viewer = self._viewer
        if viewer is None:
            return  # nothing rendered yet; the config applies at construction
        try:
            viewer.show_view(view)
        except Exception as exc:  # noqa: BLE001 - a camera failure is not fatal
            logger.warning("Camera switch to '%s' failed: %s", view, exc)

    # ------------------------------------------------------------------
    # State plumbing
    # ------------------------------------------------------------------

    @property
    def state(self) -> AppState:
        return self._machine.state

    @property
    def machine(self) -> StateMachine:
        return self._machine

    @property
    def viewer(self) -> CortexViewer | None:
        return self._viewer

    @property
    def bridge(self) -> RealtimeCortexBridge | None:
        return self._bridge

    @property
    def engine(self) -> RealtimeEngine | None:
        return self._engine

    @property
    def connect_result(self) -> ConnectResult | None:
        """Current session (stream receiver + device report + model)."""
        return self._connect_result

    @property
    def discovery_worker(self) -> DiscoveryWorker | None:
        return self._discovery

    @property
    def connect_worker(self) -> ConnectWorker | None:
        return self._connect_worker

    @property
    def shutting_down(self) -> bool:
        return self._shutting_down

    @property
    def last_error(self) -> str:
        return self._last_error

    @property
    def run_tick_active(self) -> bool:
        """True while the run-tick QTimer is running (for tests)."""
        return self._run_timer.isActive()

    def _go(self, target: AppState) -> bool:
        """Request a transition; returns False when illegal (no crash)."""
        if not self._machine.can(target):
            logger.debug(
                "Ignoring transition %s -> %s (illegal).",
                self._machine.state.value, target.value,
            )
            return False
        try:
            self._machine.go(target)
        except InvalidTransition as exc:  # pragma: no cover - guarded by can()
            logger.error("Transition rejected: %s", exc)
            return False
        return True

    def _on_transition(self, old: AppState, new: AppState) -> None:
        self._sync_actions()
        logger.info("State: %s -> %s", old.value, new.value)

    def _sync_actions(self) -> None:
        state = self._machine.state
        at_error = state is AppState.ERROR
        at_disconnected = state in (
            AppState.DISCONNECTED,
            AppState.DISCOVERING,
            AppState.ERROR,
        )
        busy = state in (
            AppState.CONNECTING,
            AppState.ANALYZING_DEVICE,
            AppState.PREPARING,
        )
        self.stream_list.set_list_enabled(at_disconnected and not busy)
        self.stream_list.set_actions(
            refresh=at_disconnected and not busy,
            connect=(state in (AppState.DISCONNECTED, AppState.ERROR))
            and not busy,
            disconnect=state is AppState.READY or at_error,
        )
        self.start_button.setEnabled(state is AppState.READY)
        self.stop_button.setEnabled(state is AppState.RUNNING)

    def _fail(self, message: str) -> None:
        """Surface an error: visible state, stopped timers/engine, no swallow."""
        logger.error("GUI error: %s", message)
        self._last_error = message
        self._run_timer.stop()
        self._close_display_inlet()
        engine = self._engine
        if engine is not None and engine.is_running:
            try:
                engine.stop(timeout=10.0)
            except Exception as exc:  # noqa: BLE001 - best-effort stop
                logger.error("Engine stop after failure also failed: %s", exc)
        if self._machine.state is not AppState.ERROR:
            self._go(AppState.ERROR)
        self.model_panel.set_status(ModelStatus.failed(message))
        # there is no status line any more: the detail drawer is the only
        # place a failure message can be read, so surface it on failure
        if self.details_frame.isHidden():
            self.details_frame.show()
            self.details_button.setText("HIDE DETAILS")
        self._sync_actions()

    # ------------------------------------------------------------------
    # Presentation helpers (detail drawer)
    # ------------------------------------------------------------------

    def _toggle_details(self) -> None:
        """Show/hide the Device/Model detail drawer."""
        visible = not self.details_frame.isVisible()
        self.details_frame.setVisible(visible)
        self.details_button.setText(
            "HIDE DETAILS" if visible else "DETAILS"
        )

    # ------------------------------------------------------------------
    # Flow: discovery
    # ------------------------------------------------------------------

    def refresh_streams(self) -> None:
        """Discover visible LSL streams (background; never blocks GUI)."""
        if self._discovery is not None and self._discovery.isRunning():
            logger.debug("Discovery already running; ignoring refresh.")
            return
        if self._machine.state is AppState.ERROR:
            self._reset_session()
            self._go(AppState.DISCONNECTED)
        if not self._go(AppState.DISCOVERING):
            return
        worker = DiscoveryWorker(self)
        worker.found.connect(self._on_streams_found)
        worker.failed.connect(self._on_discovery_failed)
        self._discovery = worker
        worker.start()

    def _on_streams_found(self, entries: list) -> None:
        if self._shutting_down:
            return
        if self._machine.state is not AppState.DISCOVERING:
            return  # stale (user already moved on)
        streams = [e for e in entries if isinstance(e, StreamEntry)]
        self._go(AppState.DISCONNECTED)
        self.stream_list.set_streams(streams)
        self._sync_actions()

    def _on_discovery_failed(self, message: str) -> None:
        if self._shutting_down:
            return
        if self._machine.state is not AppState.DISCOVERING:
            return  # stale worker from an abandoned refresh
        self._fail(f"LSL discovery failed: {message}")

    # ------------------------------------------------------------------
    # Flow: connect → analyze → prepare
    # ------------------------------------------------------------------

    def connect_selected(self) -> None:
        """Connect the selected stream and prepare the model (workers)."""
        if self._machine.state is AppState.ERROR:
            self._reset_session()
            self._go(AppState.DISCONNECTED)
        entry = self.stream_list.selected()
        if entry is None:
            return
        if not self._go(AppState.CONNECTING):
            return
        if self._connect_worker is not None and self._connect_worker.isRunning():
            logger.debug("Connect worker already running; ignoring request.")
            return
        self._entry = entry
        try:
            worker = self._connect_factory(
                entry, config=self._config, montage_name=self._montage_name
            )
        except Exception as exc:  # noqa: BLE001 - construction failure
            self._fail(f"Could not start connect worker: {exc}")
            return
        worker.stage.connect(self._on_connect_stage)
        worker.finished_with.connect(self._on_connect_finished)
        worker.failed.connect(self._on_connect_failed)
        self._connect_worker = worker
        worker.start()

    def _on_connect_stage(self, stage: object) -> None:
        if self._shutting_down:
            return
        if not isinstance(stage, AppState):
            return
        if stage in (
            AppState.ANALYZING_DEVICE,
            AppState.PREPARING,
            AppState.CONNECTING,
        ):
            self._go(stage)

    def _on_connect_finished(self, result: object) -> None:
        if self._shutting_down:
            return
        if self._machine.state not in (
            AppState.CONNECTING,
            AppState.ANALYZING_DEVICE,
            AppState.PREPARING,
        ):
            logger.debug("Ignoring stale connect result (state=%s).",
                         self._machine.state.value)
            return
        if not isinstance(result, ConnectResult):
            self._fail(f"unexpected connect result: {result!r}")
            return
        try:
            # paint the PREPARING status before the one-time VTK init blocks
            from PySide6.QtWidgets import QApplication

            app = QApplication.instance()
            if app is not None:
                app.processEvents()
            bridge = self._ensure_viewer(result)
            bridge.attach_engine(None)
        except Exception as exc:  # noqa: BLE001 - visualization failure
            self._fail(f"Cortex viewer failed: {exc}")
            return

        self._connect_result = result
        self._entry = result.entry
        self.device_panel.set_report(result.report, result.entry)
        status = ModelStatus.from_pipeline(
            result.anatomy, result.sloreta, self._config
        )
        self.model_panel.set_status(status)
        self.eeg_plot.configure(
            list(result.probe_eeg.ch_names), float(result.probe_eeg.sfreq)
        )
        # Smooth EEG display: open the GUI-owned second LSL inlet with the
        # session (it buffers the same backlog the science inlet does) so
        # the plot pulls at run-tick cadence (~30 ms) instead of waiting
        # for the engine worker's science pulls (350 ms+ under sLORETA
        # load). Receivers without the method (fakes) and open failures
        # fall back to the engine-tap slot.
        self._open_display_inlet(result)
        self._sync_pager()
        self._go(AppState.READY)

    def _on_connect_failed(self, message: str) -> None:
        if self._shutting_down:
            return
        if self._machine.state not in (
            AppState.CONNECTING,
            AppState.ANALYZING_DEVICE,
            AppState.PREPARING,
        ):
            logger.debug("Ignoring stale connect failure (state=%s).",
                         self._machine.state.value)
            return
        self._fail(message)

    def _ensure_viewer(self, result: ConnectResult) -> RealtimeCortexBridge:
        """Create/embed the ONE persistent viewer + bridge (GUI thread)."""
        if self._bridge is not None:
            return self._bridge
        if self._viewer is None:
            self._viewer = CortexViewer(
                config=self._viz_config, src=result.anatomy.src
            )
        self.cortex_host.embed(self._viewer)
        self._bridge = RealtimeCortexBridge(self._viewer)
        logger.info(
            "Cortex viewer ready (brain id=%#x, embedded=%s).",
            id(self._viewer.brain),
            self.cortex_host.embedded,
        )
        return self._bridge

    # ------------------------------------------------------------------
    # Flow: start / stop
    # ------------------------------------------------------------------

    def start_acquisition(self) -> None:
        """START: only from READY, never twice (state machine enforced)."""
        if not self._machine.can_start:
            logger.debug(
                "START rejected (state=%s).", self._machine.state.value
            )
            return
        result = self._connect_result
        bridge = self._bridge
        if result is None or bridge is None:
            self._fail("internal state lost — reconnect required.")
            return
        free_mb = _available_ram_mb()
        if free_mb is not None and free_mb < LOW_RAM_WARN_MB:
            logger.warning(
                "Low free memory before START: %.0f MiB available "
                "(threshold %.0f MiB); visualization frames may be "
                "skipped under pressure.",
                free_mb,
                LOW_RAM_WARN_MB,
            )
        if self._display_inlet is None:
            # retry an inlet that failed to open at connect time
            self._open_display_inlet(result)
        try:
            tapped = TappedSampleSource(
                LslStreamSource(result.receiver), self._eeg_slot
            )
            engine = self._engine_factory(
                result.sloreta,
                tapped,
                config=self._config,
                on_result=bridge.on_result,
            )
            bridge.attach_engine(engine)
            engine.start()
        except Exception as exc:  # noqa: BLE001 - engine start failure
            self._fail(f"Realtime start failed: {exc}")
            return
        self._engine = engine
        self.eeg_plot.clear()
        self._run_started_perf = time.perf_counter()
        self._viz_pump_count_at_start = (
            bridge.n_pumped if bridge is not None else 0
        )
        self._last_cortex_pump_perf = 0.0
        self._viz_consecutive_failures = 0
        self.rate_label.setText("sci – Hz · viz – Hz")
        self._go(AppState.RUNNING)
        self._run_timer.start()

    def stop_acquisition(self) -> None:
        """STOP: joins the engine worker, drains results, back to READY."""
        if not self._machine.can_stop:
            logger.debug(
                "STOP rejected (state=%s).", self._machine.state.value
            )
            return
        self._go(AppState.STOPPING)
        self._run_timer.stop()
        engine = self._engine
        if engine is None:
            self._go(AppState.READY)
            return
        try:
            engine.stop(timeout=10.0)
        except Exception as exc:  # noqa: BLE001 - surfaced, state ERROR
            self._fail(f"Realtime stop failed: {exc}")
            return
        bridge = self._bridge
        if bridge is not None:
            try:
                bridge.pump()  # render at most the one pending estimate
            except Exception as exc:  # noqa: BLE001
                logger.error("Final pump failed: %s", exc)
            bridge.stop()  # discard pending + drain the engine queue
        if engine.error is not None:
            self._fail(f"Realtime loop failed: {engine.error!r}")
            return
        self._go(AppState.READY)

    # ------------------------------------------------------------------
    # Flow: disconnect / reset
    # ------------------------------------------------------------------

    def disconnect_stream(self) -> None:
        """Close the session (READY or ERROR → DISCONNECTED).

        The persistent viewer/bridge is NOT destroyed — only the engine,
        receiver and session references are released.
        """
        state = self._machine.state
        if state is AppState.ERROR:
            self._reset_session()
            self._go(AppState.DISCONNECTED)
            return
        if state is not AppState.READY:
            logger.debug(
                "DISCONNECT rejected (state=%s).", state.value
            )
            return
        self._reset_session()
        self.device_panel.clear()
        self._go(AppState.DISCONNECTED)

    def _reset_session(self) -> None:
        """Release engine/receiver/workers; keep the persistent viewer."""
        self._run_timer.stop()
        self._close_display_inlet()
        engine = self._engine
        self._engine = None
        if engine is not None:
            try:
                engine.close()  # stop + close source (releases the inlet)
            except Exception as exc:  # noqa: BLE001 - reset must not raise
                logger.error("Engine close during reset failed: %s", exc)
        result = self._connect_result
        self._connect_result = None
        if result is not None and engine is None:
            try:
                result.receiver.close()
            except Exception:  # noqa: BLE001 - best effort
                pass
        if self._bridge is not None:
            self._bridge.stop()
            self._bridge.attach_engine(None)
        wait_qthread(self._connect_worker, ms=5000)
        self._connect_worker = None
        self._eeg_slot.clear()
        self._entry = None
        self._sync_pager()

    # ------------------------------------------------------------------
    # Run tick (GUI thread): visualization pump + EEG presentation
    # ------------------------------------------------------------------

    def _open_display_inlet(self, result: ConnectResult) -> None:
        """Open the GUI-owned display inlet (session-scoped, optional)."""
        if self._display_inlet is not None:
            return
        opener = getattr(result.receiver, "open_display_inlet", None)
        if not callable(opener):
            return
        try:
            self._display_inlet = opener(timeout=2.0)
            self._display_produced = False
        except Exception as exc:  # noqa: BLE001 - display is optional
            logger.warning(
                "Display inlet unavailable (%s); using engine tap.", exc
            )
            self._display_inlet = None

    def _next_display_chunk(self) -> CommonEEG | None:
        """Newest EEG chunk: GUI display inlet when active, else engine tap.

        The display inlet pulls at tick cadence (~30 ms latency) instead
        of waiting for the engine worker's science pulls (350 ms+ under
        load). Until the display proves it works (it may have opened
        after the stream already ended), the engine tap serves as
        fallback — once the display produces a chunk the slot is never
        taken again, so the same samples can never be pushed twice.
        """
        inlet = self._display_inlet
        if inlet is None:
            return self._eeg_slot.take()
        chunk = inlet.pull(timeout=0.0)
        if chunk is not None:
            self._display_produced = True
            return chunk
        if not self._display_produced:
            return self._eeg_slot.take()
        return None

    def _close_display_inlet(self) -> None:
        """Close the GUI display inlet (idempotent, never raises)."""
        inlet = self._display_inlet
        self._display_inlet = None
        if inlet is not None:
            try:
                inlet.close()
            except Exception:  # noqa: BLE001 - best effort
                pass

    def _on_run_tick(self) -> None:
        if self._shutting_down:
            return
        # A crashed worker sets engine.error and leaves the engine STOPPED;
        # without this check the window would sit in RUNNING forever.
        engine = self._engine
        if engine is not None and engine.error is not None:
            self._fail(f"Realtime loop failed: {engine.error!r}")
            return

        # 1. EEG presentation first so a slow cortex render cannot starve it.
        chunk = self._next_display_chunk()
        if chunk is not None:
            self.eeg_plot.push(chunk)

        # 2. Always release queued engine results (each holds a full
        #    source-estimate array). Render only when pending and within
        #    the cortex budget — VTK blocks the GUI thread.
        bridge = self._bridge
        if bridge is not None:
            try:
                bridge.drain()
            except Exception as exc:  # noqa: BLE001 - queue release is best-effort
                logger.debug("Bridge drain failed: %s", exc)
            if bridge.pending_count > 0:
                now = time.perf_counter()
                if now - self._last_cortex_pump_perf >= CORTEX_PUMP_MIN_INTERVAL_S:
                    self._last_cortex_pump_perf = now
                    try:
                        bridge.pump()  # Phase 9.5: GUI-thread VTK only
                    except Exception as exc:  # noqa: BLE001 - e.g. VTK OOM
                        self._viz_consecutive_failures += 1
                        logger.warning(
                            "Visualization update failed (%d/%d): %s",
                            self._viz_consecutive_failures,
                            VIZ_FAILURE_LIMIT,
                            exc,
                        )
                        if self._viz_consecutive_failures >= VIZ_FAILURE_LIMIT:
                            self._fail(f"Visualization update failed: {exc}")
                        # Recoverable: this frame is dropped (pump already
                        # consumed pending); EEG + engine keep running.
                        return
                    self._viz_consecutive_failures = 0
                    self._update_rate_readout(now)

    def _update_rate_readout(self, now: float | None = None) -> None:
        """Refresh the compact sci/viz Hz label (presentation only)."""
        engine = self._engine
        bridge = self._bridge
        started = self._run_started_perf
        if engine is None or bridge is None or started is None:
            return
        now = time.perf_counter() if now is None else now
        elapsed = now - started
        if elapsed <= 0.0:
            return
        stats = engine.stats
        sci_hz = stats.n_updates / elapsed
        viz_hz = (bridge.n_pumped - self._viz_pump_count_at_start) / elapsed
        self.rate_label.setText(f"sci {sci_hz:.1f} Hz · viz {viz_hz:.1f} Hz")

    # ------------------------------------------------------------------
    # Shutdown
    # ------------------------------------------------------------------

    def shutdown(self) -> None:
        """Ordered clean shutdown (idempotent; safe to call twice).

        GUI → stop realtime → stop bridge → release stream/inlet →
        close visualization → terminate worker threads. Nothing is left
        running: the engine joins its worker and every ``QThread`` is
        waited on.
        """
        if self._shutting_down:
            return
        self._shutting_down = True
        self._run_timer.stop()
        self._close_display_inlet()

        # 1. realtime (joins the engine worker thread)
        engine = self._engine
        self._engine = None
        if engine is not None:
            try:
                engine.close()
            except Exception as exc:  # noqa: BLE001 - shutdown continues
                logger.error("Engine close during shutdown failed: %s", exc)

        # 2./3. bridge (discard pending + drain queue) and inlet release
        result = self._connect_result
        self._connect_result = None
        if result is not None:
            try:
                result.receiver.close()
            except Exception:  # noqa: BLE001 - best effort
                pass
        bridge = self._bridge
        if bridge is not None:
            try:
                bridge.stop()
            except Exception as exc:  # noqa: BLE001
                logger.error("Bridge stop during shutdown failed: %s", exc)

        # 4. visualization
        if bridge is not None:
            try:
                bridge.close()  # also closes the viewer/Brain window
            except Exception as exc:  # noqa: BLE001
                logger.error("Bridge close during shutdown failed: %s", exc)
        elif self._viewer is not None:
            try:
                self._viewer.close()
            except Exception as exc:  # noqa: BLE001
                logger.error("Viewer close during shutdown failed: %s", exc)

        # 5. worker threads (pump events while joining: every handler is
        #    guarded by _shutting_down, so a long join cannot freeze the UI)
        wait_qthread(self._discovery, ms=15000, pump=True)
        self._discovery = None
        wait_qthread(self._connect_worker, ms=15000, pump=True)
        self._connect_worker = None
        logger.info("MainWindow shutdown complete.")

    def closeEvent(self, event: Any) -> None:  # noqa: N802 - Qt naming
        self.shutdown()
        super().closeEvent(event)

    # convenience for tests/validation -------------------------------

    def process_ui(self, seconds: float = 0.05) -> None:
        """Run the Qt event loop for a bounded time (tests/validation)."""
        from PySide6.QtWidgets import QApplication

        app = QApplication.instance()
        deadline = time.perf_counter() + seconds
        while time.perf_counter() < deadline:
            if app is not None:
                app.processEvents()
            time.sleep(0.01)


def _panel_header(
    title: str,
    trailing: QWidget | Sequence[QWidget] | None = None,
) -> QFrame:
    """Panel header bar: left title with optional controls on the right.

    ``trailing`` inserts one or more widgets (pager switches, toggles,
    colour scale) after the stretched title.
    """
    frame = QFrame()
    frame.setObjectName("panelHeader")
    box = QHBoxLayout(frame)
    box.setContentsMargins(10, 5, 10, 5)
    box.setSpacing(6)
    label = QLabel(title)
    label.setObjectName("panelTitle")
    box.addWidget(label, stretch=1)
    if trailing is not None:
        for widget in (trailing if isinstance(trailing, Sequence) else (trailing,)):
            box.addWidget(widget)
        box.addSpacing(4)
    frame.setFixedHeight(26)
    return frame
