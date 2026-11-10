"""Phase 10 GUI window tests: unit tests with fakes + real-data integration.

Unit tests drive the real ``MainWindow`` (state machine, flows, timers)
with injected fake workers/engines so they are fast and deterministic.
One integration test replays the real ``eyeblinknishant`` recording
through the *production* connect/engine/viewer path (no fakes) and
verifies real EEG → estimates → cortex renders → clean shutdown.

GUI binding: ``QT_API=pyside6`` is set in ``tests/conftest.py`` before the
first qtpy import (one binding for the whole test process).
"""

from __future__ import annotations

import threading
import time
import uuid
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import QApplication

import brain_sloreta.gui.main_window as main_window
from brain_sloreta.device import DeviceReport
from brain_sloreta.eeg import CommonEEG
from brain_sloreta.gui.main_window import MainWindow
from brain_sloreta.gui.state import AppState
from brain_sloreta.gui.workers import ConnectResult, StreamEntry
from brain_sloreta.visualization import CortexViewer, VisualizationConfig

TEST_CH_NAMES = (
    "Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4",
    "O1", "O2", "Fz", "Cz", "F7", "F8", "T7", "T8",
)


# ---------------------------------------------------------------------------
# Helpers / fakes
# ---------------------------------------------------------------------------


def wait_until(predicate, timeout: float, window, label: str = "") -> bool:
    """Pump the GUI event loop until ``predicate()`` or timeout."""
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        if predicate():
            return True
        window.process_ui(0.05)
        time.sleep(0.01)
    ok = bool(predicate())
    if not ok and label:
        pytest.fail(f"timed out waiting for: {label}")
    return ok


def make_entry(
    name: str = "TestEEG",
    source_id: str = "test-eeg-unit",
    stream_type: str = "EEG",
    channel_count: int = 16,
    srate: float = 500.0,
) -> StreamEntry:
    return StreamEntry(
        name=name,
        stream_type=stream_type,
        channel_count=channel_count,
        srate=srate,
        source_id=source_id,
        info=None,
    )


def make_probe_eeg(n_ch: int = 16, n_times: int = 8, sfreq: float = 500.0) -> CommonEEG:
    names = tuple(TEST_CH_NAMES[:n_ch])
    return CommonEEG(
        data=np.zeros((n_ch, n_times)),
        timestamps=np.arange(n_times) / sfreq,
        sfreq=sfreq,
        ch_names=names,
        ch_types=tuple("eeg" for _ in names),
    )


def make_report(n_ch: int = 16, sfreq: float = 500.0) -> DeviceReport:
    return DeviceReport(
        ok=True,
        n_channels=n_ch,
        n_eeg_channels=n_ch,
        sfreq=sfreq,
        issues=(),
        warnings=(),
        geometry=None,
        metadata_summary={
            "channel_names": list(TEST_CH_NAMES[:n_ch]),
            "reference": "unknown",
            "coordinate_frame": "unknown",
            "device_metadata": {},
            "bads": [],
        },
    )


class FakeReceiver:
    """Minimal LSLReceiver stand-in (never touches the network)."""

    def __init__(self) -> None:
        self.is_connected = True
        self.closed = False

    def connect(self, timeout: float | None = None) -> None:
        self.is_connected = True

    def close(self) -> None:
        self.is_connected = False
        self.closed = True


class FakeDisplayInlet:
    """Stand-in for the object returned by ``receiver.open_display_inlet``."""

    def __init__(self, chunks: list[CommonEEG] | None = None) -> None:
        self._chunks = list(chunks or [])
        self.closed = False
        self.n_pulls = 0

    def pull(self, timeout: float = 0.0) -> CommonEEG | None:
        self.n_pulls += 1
        if self._chunks:
            return self._chunks.pop(0)
        return None

    def close(self) -> None:
        self.closed = True


class DisplayFakeReceiver(FakeReceiver):
    """FakeReceiver that offers a display inlet (smooth-EEG path)."""

    def __init__(self, chunks: list[CommonEEG] | None = None) -> None:
        super().__init__()
        self.display_inlet = FakeDisplayInlet(chunks)
        self.display_opens = 0

    def open_display_inlet(self, timeout: float | None = None) -> FakeDisplayInlet:
        self.display_opens += 1
        return self.display_inlet


def make_result(
    anatomy,
    entry: StreamEntry | None = None,
    receiver: FakeReceiver | None = None,
) -> ConnectResult:
    return ConnectResult(
        entry=entry or make_entry(),
        receiver=receiver if receiver is not None else FakeReceiver(),
        probe_eeg=make_probe_eeg(),
        report=make_report(),
        sloreta=object(),
        anatomy=anatomy,
    )


class FakeEngine:
    """RealtimeEngine stand-in exercising the GUI lifecycle contract."""

    def __init__(self, sloreta=None, source=None, *, config=None, on_result=None) -> None:
        self.sloreta = sloreta
        self.source = source
        self.config = config
        self.on_result = on_result
        self.is_running = False
        self.error = None
        self.state = None
        self.pending_results = 0
        self.started = 0
        self.stopped = 0
        self.closed = 0
        self.stats = SimpleNamespace(
            n_updates=0,
            dropped_results=0,
            mean_total_scientific_s=0.0,
            samples_received=0,
        )

    def start(self) -> None:
        self.started += 1
        self.is_running = True

    def stop(self, timeout: float | None = None) -> bool:
        self.stopped += 1
        self.is_running = False
        return True

    def close(self) -> None:
        self.closed += 1
        self.is_running = False

    def drain_results(self) -> list:
        return []


def make_engine_factory(calls: list):
    def factory(sloreta, source, *, config, on_result):
        engine = FakeEngine(sloreta=sloreta, source=source, config=config, on_result=on_result)
        calls.append(engine)
        return engine

    return factory


class FakeConnectWorker(QThread):
    """ConnectWorker stand-in emitting the same stage/result/failure signals."""

    stage = Signal(object)
    finished_with = Signal(object)
    failed = Signal(str)

    def __init__(
        self,
        entry,
        config=None,
        montage_name: str = "standard_1020",
        parent=None,
        *,
        builder=None,
        error: str | None = None,
    ) -> None:
        super().__init__(parent)
        self._entry = entry
        self._config = config
        self._montage_name = montage_name
        self._builder = builder
        self._error = error

    def run(self) -> None:  # noqa: D102
        self.stage.emit(AppState.CONNECTING)
        if self._error is not None:
            self.failed.emit(self._error)
            return
        self.stage.emit(AppState.ANALYZING_DEVICE)
        self.stage.emit(AppState.PREPARING)
        result = self._builder(self._entry)
        result.entry = self._entry
        self.finished_with.emit(result)


def make_connect_factory(calls: list, builder):
    """Factory matching MainWindow's ``connect_factory(entry, **kw)`` call.

    Set ``factory.error = "msg"`` to make every subsequent connection fail
    (used by the ERROR-state tests); reset it to ``None`` to succeed.
    """

    def factory(entry, *, config=None, montage_name="standard_1020"):
        worker = FakeConnectWorker(
            entry,
            config=config,
            montage_name=montage_name,
            builder=builder,
            error=factory.error,
        )
        calls.append(worker)
        return worker

    factory.error = None  # type: ignore[attr-defined]
    return factory


class FakeDiscoveryWorker(QThread):
    """DiscoveryWorker stand-in (no LSL wait, deterministic payload)."""

    found = Signal(list)
    failed = Signal(str)

    def __init__(self, parent=None, *, streams=(), error: str | None = None) -> None:
        super().__init__(parent)
        self._streams = list(streams)
        self._error = error

    def run(self) -> None:  # noqa: D102
        time.sleep(0.02)
        if self._error is not None:
            self.failed.emit(self._error)
        else:
            self.found.emit(list(self._streams))


def patch_discovery(monkeypatch, streams=(), error: str | None = None) -> None:
    def factory(parent=None):
        return FakeDiscoveryWorker(parent, streams=streams, error=error)

    monkeypatch.setattr(main_window, "DiscoveryWorker", factory)


def refresh_and_wait(window, timeout: float = 10.0) -> None:
    window.refresh_streams()
    wait_until(lambda: window.state is not AppState.DISCOVERING, timeout, window,
               "discovery to finish")


def connect_and_wait(window, timeout: float = 15.0) -> None:
    window.connect_selected()
    wait_until(
        lambda: window.state in (AppState.READY, AppState.ERROR),
        timeout, window, "connect to READY/ERROR",
    )
    assert window.state is AppState.READY, f"connect failed: {window.last_error}"


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication(["test_gui_window"])
    return app


@pytest.fixture(scope="module")
def offscreen_viz_config():
    return VisualizationConfig(
        subject="fsaverage",
        surf="inflated",
        hemi="both",
        colormap="viridis",
        smoothing_steps=3,
        reduction="rms",
        offscreen=True,
    )


def build_window(
    qapp,
    offscreen_viz_config,
    anatomy,
    *,
    viewer: CortexViewer | None = None,
    engines: list | None = None,
    connects: list | None = None,
):
    engines = [] if engines is None else engines
    connects = [] if connects is None else connects
    window = MainWindow(
        viz_config=offscreen_viz_config,
        viewer=viewer,
        engine_factory=make_engine_factory(engines),
        connect_factory=make_connect_factory(connects, lambda entry: make_result(anatomy, entry)),
    )
    return SimpleNamespace(window=window, engines=engines, connects=connects)


@pytest.fixture
def env(qapp, offscreen_viz_config, anatomy):
    """MainWindow with fake workers/engine; viewer created on first READY."""
    e = build_window(qapp, offscreen_viz_config, anatomy)
    try:
        yield e
    finally:
        e.window.shutdown()
        e.window.close()


# ---------------------------------------------------------------------------
# Window basics
# ---------------------------------------------------------------------------


class TestWindowBasics:
    def test_initial_state_and_actions(self, env):
        window = env.window
        assert window.state is AppState.DISCONNECTED
        assert not window.start_button.isEnabled()
        assert not window.stop_button.isEnabled()
        assert not window.stream_list.connect_button.isEnabled()
        assert window.stream_list.refresh_button.isEnabled()
        assert not window.run_tick_active
        assert window.viewer is None  # created on first connect only
        assert window.minimumWidth() >= 1024
        assert window.minimumHeight() >= 620

    def test_empty_chrome_is_gone(self, env):
        """Status row / diagnostics readout / STATE badge / footer are gone."""
        window = env.window
        for attr in (
            "action_hint",
            "diagnostics_label",
            "state_indicator",
            "footer_model",
            "footer_device",
        ):
            assert not hasattr(window, attr), attr
        # no per-panel readouts either (model/anatomy readout, CH/sfreq line)
        assert not hasattr(window, "eeg_header_readout")
        assert not hasattr(window, "cortex_header_readout")
        assert not hasattr(window.stream_list, "status_label")

    def test_transport_lives_in_the_source_row(self, env):
        """START/STOP/DETAILS squeeze the stream combo instead of a row."""
        window = env.window
        for button in (
            window.start_button,
            window.stop_button,
            window.details_button,
        ):
            assert window.stream_list.isAncestorOf(button)
        assert window.details_frame.isHidden()

    def test_start_rejected_while_disconnected(self, env):
        window = env.window
        window.start_acquisition()
        assert window.state is AppState.DISCONNECTED
        assert env.engines == []
        assert not window.run_tick_active

    def test_connect_without_selection_warns(self, env):
        window = env.window
        window.connect_selected()
        assert window.state is AppState.DISCONNECTED
        assert env.connects == []

    def test_view_switch_records_the_camera_preference(self, env):
        """Presentation-only camera choice, recorded before any viewer exists."""
        window = env.window
        assert window.viewer is None
        assert window._viz_config.views == "lateral"
        assert window.view_side_button.isChecked()
        assert not window.view_top_button.isChecked()

        window.view_top_button.click()
        assert window._viz_config.views == "dorsal"
        assert window.view_top_button.isChecked()
        assert not window.view_side_button.isChecked()

        window.view_side_button.click()
        assert window._viz_config.views == "lateral"
        assert window.view_side_button.isChecked()


# ---------------------------------------------------------------------------
# Discovery flow
# ---------------------------------------------------------------------------


class TestDiscoveryFlow:
    def test_streams_discovered_and_selected(self, env, monkeypatch):
        window = env.window
        eeg_entry = make_entry(name="FakeEEG", source_id="fake-eeg")
        marker_entry = make_entry(
            name="FakeMarkers", source_id="fake-markers", stream_type="Markers"
        )
        patch_discovery(monkeypatch, streams=[eeg_entry, marker_entry])
        refresh_and_wait(window)

        assert window.state is AppState.DISCONNECTED
        streams = window.stream_list.streams
        assert len(streams) == 2
        assert window.stream_list.selected() is eeg_entry
        assert window.stream_list.connect_button.isEnabled()

        # non-EEG dropdown entry must not be selectable
        item = window.stream_list.combo.model().item(1)
        assert not bool(item.flags() & Qt.ItemFlag.ItemIsSelectable)
        # explicit selection helper
        assert window.stream_list.select_source_id("fake-eeg")
        assert not window.stream_list.select_source_id("missing-id")

    def test_no_streams_found_is_benign(self, env, monkeypatch):
        window = env.window
        patch_discovery(monkeypatch, streams=[])
        refresh_and_wait(window)
        assert window.state is AppState.DISCONNECTED
        assert not window.stream_list.connect_button.isEnabled()

    def test_discovery_failure_surfaces_error(self, env, monkeypatch):
        window = env.window
        patch_discovery(monkeypatch, error="resolver blew up")
        refresh_and_wait(window)
        assert window.state is AppState.ERROR
        assert "LSL discovery failed" in window.last_error
        # ERROR resets through Refresh
        patch_discovery(monkeypatch, streams=[make_entry()])
        refresh_and_wait(window)
        assert window.state is AppState.DISCONNECTED


# ---------------------------------------------------------------------------
# Connect / READY / metadata
# ---------------------------------------------------------------------------


class TestConnectFlow:
    def test_connect_reaches_ready_and_shows_metadata(self, env, monkeypatch):
        window = env.window
        patch_discovery(monkeypatch, streams=[make_entry()])
        refresh_and_wait(window)
        connect_and_wait(window)

        assert window.state is AppState.READY
        assert window.start_button.isEnabled()
        assert not window.stop_button.isEnabled()
        assert window.stream_list.disconnect_button.isEnabled()

        device = window.device_panel.texts()
        assert device["channels"] == "16"
        assert "500" in device["sfreq"]
        assert "Fp1" in device["channel_names"]
        assert "TestEEG" in device["sfreq"]  # stream name shown

        model = window.model_panel.texts()
        assert model["anatomy"] == "fsaverage"
        assert model["source_space"] == "oct6"
        assert model["n_sources"] == "8196"
        assert model["forward"].startswith("READY")
        assert model["inverse"].startswith("READY")
        assert model["sloreta"].startswith("READY")

        # EEG plot configured from the probe chunk (all 16 fit one page)
        assert len(window.eeg_plot.channel_labels) == 16
        assert window.eeg_plot.display_channels[0] == "Fp1"
        assert window.viewer is not None
        assert window.cortex_host.embedded
        assert window.bridge is not None

    def test_connect_error_state_and_reset(self, env, monkeypatch):
        window = env.window
        patch_discovery(monkeypatch, streams=[make_entry()])
        refresh_and_wait(window)

        window._connect_factory.error = "connection exploded"  # noqa: SLF001
        window.connect_selected()
        wait_until(lambda: window.state is AppState.ERROR, 10, window, "ERROR state")
        assert "connection exploded" in window.last_error
        # with no status line left, a failure surfaces in the detail drawer
        model = window.model_panel.texts()
        assert model["detail"] == "connection exploded"
        assert model["forward"] == "ERROR"
        assert not window.details_frame.isHidden()
        assert not window.start_button.isEnabled()

        # reset through Disconnect (ERROR -> DISCONNECTED)
        window.disconnect_stream()
        assert window.state is AppState.DISCONNECTED

        # and the next connect works again
        window._connect_factory.error = None  # noqa: SLF001
        connect_and_wait(window)
        assert window.state is AppState.READY

    def test_error_connect_can_be_retried_via_connect_button(self, env, monkeypatch):
        window = env.window
        patch_discovery(monkeypatch, streams=[make_entry()])
        refresh_and_wait(window)
        window._connect_factory.error = "transient"  # noqa: SLF001
        window.connect_selected()
        wait_until(lambda: window.state is AppState.ERROR, 10, window, "ERROR state")
        # pressing Connect in ERROR resets and retries in one click
        window._connect_factory.error = None  # noqa: SLF001
        connect_and_wait(window)
        assert window.state is AppState.READY


# ---------------------------------------------------------------------------
# Start / stop lifecycle (fake engine)
# ---------------------------------------------------------------------------


class TestStartStopLifecycle:
    def test_start_stop_duplicate_and_disconnect(self, env, monkeypatch):
        window = env.window
        patch_discovery(monkeypatch, streams=[make_entry()])
        refresh_and_wait(window)
        connect_and_wait(window)

        window.start_acquisition()
        assert window.state is AppState.RUNNING
        assert len(env.engines) == 1
        engine = env.engines[0]
        assert engine.started == 1
        assert engine.is_running
        assert window.run_tick_active
        assert window.stop_button.isEnabled()
        assert not window.start_button.isEnabled()

        # duplicate START is ignored (state machine + guard)
        window.start_acquisition()
        assert window.state is AppState.RUNNING
        assert len(env.engines) == 1
        assert engine.started == 1

        # STOP joins the engine and returns to READY
        window.stop_acquisition()
        assert window.state is AppState.READY
        assert engine.stopped == 1
        assert not engine.is_running
        assert not window.run_tick_active
        assert window.start_button.isEnabled()

        # STOP while not running is ignored
        window.stop_acquisition()
        assert window.state is AppState.READY
        assert engine.stopped == 1

        # DISCONNECT releases the session (engine closed), keeps the viewer
        viewer = window.viewer
        window.disconnect_stream()
        assert window.state is AppState.DISCONNECTED
        assert engine.closed == 1
        assert window.connect_result is None
        assert window.engine is None
        assert window.viewer is viewer  # viewer persists

    def test_eeg_chunk_flows_through_run_tick(self, env, monkeypatch):
        window = env.window
        patch_discovery(monkeypatch, streams=[make_entry()])
        refresh_and_wait(window)
        connect_and_wait(window)
        # FakeReceiver has no display inlet → the engine-tap slot path
        assert window._display_inlet is None  # noqa: SLF001
        window.start_acquisition()
        assert window.run_tick_active

        chunk = make_probe_eeg()
        window._eeg_slot.offer(chunk)  # noqa: SLF001 - simulate the tap
        wait_until(lambda: window.eeg_plot.n_pushed >= 1, 5.0, window, "EEG push")
        assert window.eeg_plot.n_points > 0

        window.stop_acquisition()
        assert window.state is AppState.READY

    def test_display_inlet_drives_plot_and_closes_on_disconnect(
        self, qapp, offscreen_viz_config, anatomy, monkeypatch
    ):
        """A receiver with a display inlet: smooth path + lifecycle."""
        chunks = [make_probe_eeg(), make_probe_eeg()]
        receiver = DisplayFakeReceiver(chunks)
        window = MainWindow(
            viz_config=offscreen_viz_config,
            engine_factory=make_engine_factory([]),
            connect_factory=make_connect_factory(
                [], lambda entry: make_result(anatomy, entry, receiver=receiver)
            ),
        )
        try:
            patch_discovery(monkeypatch, streams=[make_entry()])
            refresh_and_wait(window)
            connect_and_wait(window)
            # the display inlet opens with the session (connect time)
            assert window._display_inlet is receiver.display_inlet  # noqa: SLF001
            assert receiver.display_opens == 1
            assert not window._display_produced  # noqa: SLF001

            window.start_acquisition()
            assert window.run_tick_active
            wait_until(lambda: window.eeg_plot.n_pushed >= 1, 5.0, window,
                       "display-driven EEG push")
            assert receiver.display_inlet.n_pulls > 0
            assert window._display_produced  # noqa: SLF001

            # once the display works the engine-tap slot is never taken
            slot_chunk = make_probe_eeg()
            window._eeg_slot.offer(slot_chunk)  # noqa: SLF001
            wait_until(lambda: window.eeg_plot.n_pushed >= 2, 5.0, window,
                       "second display push")
            assert window._eeg_slot.take() is slot_chunk  # noqa: SLF001

            # STOP keeps the session-scoped inlet (backlog for re-START)
            window.stop_acquisition()
            assert window.state is AppState.READY
            assert window._display_inlet is receiver.display_inlet  # noqa: SLF001
            assert not receiver.display_inlet.closed

            # DISCONNECT releases it
            window.disconnect_stream()
            assert window.state is AppState.DISCONNECTED
            assert receiver.display_inlet.closed
            assert window._display_inlet is None  # noqa: SLF001
        finally:
            window.shutdown()
            window.close()

    def test_display_inlet_open_failure_falls_back_to_tap(
        self, env, monkeypatch
    ):
        """A receiver whose display inlet raises uses the engine tap."""
        window = env.window

        def boom(self, timeout=None):
            raise RuntimeError("display unavailable")

        monkeypatch.setattr(
            FakeReceiver, "open_display_inlet", boom, raising=False
        )
        patch_discovery(monkeypatch, streams=[make_entry()])
        refresh_and_wait(window)
        connect_and_wait(window)  # failure is caught, state stays READY
        assert window._display_inlet is None  # noqa: SLF001

        window.start_acquisition()
        assert window.run_tick_active
        window._eeg_slot.offer(make_probe_eeg())  # noqa: SLF001
        wait_until(lambda: window.eeg_plot.n_pushed >= 1, 5.0, window,
                   "tap fallback push")
        window.stop_acquisition()
        assert window.state is AppState.READY

    def test_run_tick_pushes_eeg_before_cortex_pump(self, env, monkeypatch):
        """EEG is presented first; cortex pump is rate-limited and drains queue."""
        window = env.window
        patch_discovery(monkeypatch, streams=[make_entry()])
        refresh_and_wait(window)
        connect_and_wait(window)
        window.start_acquisition()
        assert window.run_tick_active
        # Drive the tick by hand so the QTimer cannot race the spies.
        window._run_timer.stop()

        order: list[str] = []
        original_push = window.eeg_plot.push
        original_pump = window._bridge.pump
        original_drain = window._bridge.drain

        def spy_push(chunk):
            order.append("eeg")
            return original_push(chunk)

        def spy_pump():
            order.append("pump")
            return original_pump()

        def spy_drain():
            order.append("drain")
            return original_drain()

        window.eeg_plot.push = spy_push
        window._bridge.pump = spy_pump
        window._bridge.drain = spy_drain

        window._eeg_slot.offer(make_probe_eeg())  # noqa: SLF001
        # Force a pending cortex result so the tick will consider a pump.
        from brain_sloreta.visualization import TOTAL_SOURCES

        window._bridge.on_result(np.ones(TOTAL_SOURCES))
        window._last_cortex_pump_perf = 0.0

        # First eligible tick: EEG before any cortex work.
        window._on_run_tick()
        assert order[0] == "eeg"
        assert "drain" in order
        # pump may be rate-limited on a later tick, but EEG must never be
        # starved behind a long VTK render.
        if "pump" in order:
            assert order.index("eeg") < order.index("pump")

        # Immediate second tick: drain still runs; pump may be skipped.
        order.clear()
        window._bridge.on_result(np.ones(TOTAL_SOURCES) * 2.0)
        window._eeg_slot.offer(make_probe_eeg())  # noqa: SLF001
        window._on_run_tick()
        assert order[0] == "eeg"
        assert "drain" in order

        window._run_timer.start()
        window.stop_acquisition()
        assert window.state is AppState.READY

    def test_rate_label_updates_after_pump(self, env, monkeypatch):
        window = env.window
        patch_discovery(monkeypatch, streams=[make_entry()])
        refresh_and_wait(window)
        connect_and_wait(window)
        window.start_acquisition()
        assert "Hz" in window.rate_label.text()

        from brain_sloreta.visualization import TOTAL_SOURCES

        window._bridge.on_result(np.ones(TOTAL_SOURCES))
        window._last_cortex_pump_perf = 0.0
        window._on_run_tick()
        text = window.rate_label.text()
        assert "sci" in text and "viz" in text and "Hz" in text

        window.stop_acquisition()
        assert window.state is AppState.READY

    def test_viz_oom_skips_frame_and_keeps_running(self, env, monkeypatch):
        """A single visualization OOM drops the frame — never fails the run."""
        window = env.window
        patch_discovery(monkeypatch, streams=[make_entry()])
        refresh_and_wait(window)
        connect_and_wait(window)
        window.start_acquisition()
        window._run_timer.stop()  # drive ticks by hand (no timer race)

        from brain_sloreta.visualization import TOTAL_SOURCES

        def oom_pump():
            raise MemoryError("simulated VTK OOM")

        window._bridge.pump = oom_pump
        window._bridge.on_result(np.ones(TOTAL_SOURCES))

        for attempt in range(1, 4):
            window._last_cortex_pump_perf = 0.0
            window._on_run_tick()
            assert window.state is AppState.RUNNING, window.last_error
            assert window._viz_consecutive_failures == attempt
            # a fresh pending frame each attempt (engine keeps producing)
            window._bridge.on_result(np.ones(TOTAL_SOURCES))

        window.stop_acquisition()
        assert window.state is AppState.READY

    def test_viz_failure_counter_resets_on_success(self, env, monkeypatch):
        """One failed frame then a good frame clears the failure streak."""
        window = env.window
        patch_discovery(monkeypatch, streams=[make_entry()])
        refresh_and_wait(window)
        connect_and_wait(window)
        window.start_acquisition()
        window._run_timer.stop()

        from brain_sloreta.visualization import TOTAL_SOURCES

        original_pump = window._bridge.pump

        def oom_pump():
            raise MemoryError("simulated VTK OOM")

        window._bridge.pump = oom_pump
        window._bridge.on_result(np.ones(TOTAL_SOURCES))
        window._last_cortex_pump_perf = 0.0
        window._on_run_tick()
        assert window._viz_consecutive_failures == 1
        assert window.state is AppState.RUNNING

        # good frame: real pump renders, streak resets
        window._bridge.pump = original_pump
        window._bridge.on_result(np.ones(TOTAL_SOURCES))
        window._last_cortex_pump_perf = 0.0
        window._on_run_tick()
        assert window._viz_consecutive_failures == 0
        assert window.state is AppState.RUNNING

        window.stop_acquisition()
        assert window.state is AppState.READY

    def test_viz_fails_run_after_consecutive_limit(self, env, monkeypatch):
        """The 5th consecutive visualization failure surfaces as ERROR."""
        window = env.window
        patch_discovery(monkeypatch, streams=[make_entry()])
        refresh_and_wait(window)
        connect_and_wait(window)
        window.start_acquisition()
        window._run_timer.stop()

        from brain_sloreta.gui.main_window import VIZ_FAILURE_LIMIT
        from brain_sloreta.visualization import TOTAL_SOURCES

        def oom_pump():
            raise MemoryError("simulated VTK OOM")

        window._bridge.pump = oom_pump
        window._bridge.on_result(np.ones(TOTAL_SOURCES))

        for attempt in range(1, VIZ_FAILURE_LIMIT):
            window._last_cortex_pump_perf = 0.0
            window._on_run_tick()
            assert window.state is AppState.RUNNING, window.last_error

        window._last_cortex_pump_perf = 0.0
        window._on_run_tick()
        assert window.state is AppState.ERROR
        assert "Visualization update failed" in window.last_error
        assert not window.run_tick_active


# ---------------------------------------------------------------------------
# Persistent viewer (one Brain across sessions)
# ---------------------------------------------------------------------------


class TestPersistentViewer:
    def test_viewer_reused_across_stop_disconnect_reconnect(
        self, qapp, offscreen_viz_config, anatomy, monkeypatch
    ):
        viewer = CortexViewer(config=offscreen_viz_config, src=anatomy.src)
        e = build_window(
            qapp, offscreen_viz_config, anatomy, viewer=viewer
        )
        window = e.window
        try:
            patch_discovery(monkeypatch, streams=[make_entry()])
            refresh_and_wait(window)
            connect_and_wait(window)
            brain_id = id(window.viewer.brain)
            assert window.cortex_host.embedded
            assert window.cortex_host.embedded_brain_id == brain_id

            window.start_acquisition()
            assert window.state is AppState.RUNNING
            window.stop_acquisition()
            window.disconnect_stream()
            assert window.state is AppState.DISCONNECTED
            assert window.viewer is viewer
            assert id(window.viewer.brain) == brain_id
            assert not viewer.is_closed

            # second session: no new Brain, same embedding
            connect_and_wait(window)
            assert window.state is AppState.READY
            assert window.viewer is viewer
            assert id(window.viewer.brain) == brain_id
            assert window.cortex_host.embedded
            assert window.cortex_host.embedded_brain_id == brain_id
            assert window.bridge is not None
        finally:
            window.shutdown()
            window.close()
            viewer.close()


# ---------------------------------------------------------------------------
# Shutdown
# ---------------------------------------------------------------------------


class TestShutdown:
    def test_ordered_shutdown_while_running(self, env, monkeypatch):
        window = env.window
        patch_discovery(monkeypatch, streams=[make_entry()])
        refresh_and_wait(window)
        connect_and_wait(window)
        window.start_acquisition()
        assert window.state is AppState.RUNNING

        viewer = window.viewer
        receiver = window.connect_result.receiver
        discovery = window.discovery_worker
        connect = window.connect_worker
        engine = env.engines[0]

        window.shutdown()
        assert window.shutting_down
        assert not window.run_tick_active
        assert engine.closed >= 1
        assert not engine.is_running
        assert viewer.is_closed
        assert receiver.closed and not receiver.is_connected
        assert discovery is None or not discovery.isRunning()
        assert connect is None or not connect.isRunning()

        # idempotent: a second shutdown (e.g. closeEvent after shutdown) is safe
        window.shutdown()
        window.close()


# ---------------------------------------------------------------------------
# Widget-level presentation tests
# ---------------------------------------------------------------------------


class TestEegPlotWidget:
    def test_configure_push_and_mismatch(self, qapp):
        from brain_sloreta.gui.widgets import MAX_PLOT_CHANNELS, EegPlotWidget

        assert MAX_PLOT_CHANNELS == 32  # paging only past 32 channels
        plot = EegPlotWidget()
        plot.configure(TEST_CH_NAMES, 500.0)
        # 16 channels fit on the single page (page size is 32)
        assert plot.channel_labels == TEST_CH_NAMES
        assert plot.page_label == "1-16/16"

        ok = plot.push(make_probe_eeg())
        assert ok
        assert plot.n_pushed == 1
        assert plot.n_ignored == 0
        assert plot.n_points == 8

        wrong = make_probe_eeg(n_ch=4)
        assert not plot.push(wrong)
        assert plot.n_ignored == 1
        assert plot.n_pushed == 1

        plot.clear()
        assert plot.n_pushed == 0 and plot.n_points == 0

        # ring is bounded: push more than the visible window
        for _ in range(300):
            plot.push(make_probe_eeg(n_times=64))
        from brain_sloreta.gui.widgets import PLOT_WINDOW_S

        assert plot.n_points <= int((PLOT_WINDOW_S + 1.0) * 500.0)

    def test_reconfigure_resets(self, qapp):
        from brain_sloreta.gui.widgets import EegPlotWidget

        plot = EegPlotWidget()
        plot.configure(TEST_CH_NAMES, 500.0)
        plot.push(make_probe_eeg())
        plot.configure(TEST_CH_NAMES[:4], 250.0)
        assert len(plot.channel_labels) == 4
        assert plot.n_pushed == 0
        assert plot.n_points == 0

    def test_channel_paging_is_display_only(self, qapp):
        from brain_sloreta.gui.widgets import EegPlotWidget

        names = tuple(f"CH{i:02d}" for i in range(40))  # > one page
        plot = EegPlotWidget()
        plot.configure(names, 500.0)
        assert plot.all_channel_names == names
        assert plot.n_pages == 2
        assert plot.page_index == 0
        assert plot.has_prev_page is False
        assert plot.has_next_page is True

        assert plot.prev_page() is False  # clamped at the first page
        assert plot.next_page() is True
        assert plot.page_index == 1
        assert plot.page_label == "33-40/40"
        assert plot.display_channels == names[32:]
        assert plot.has_prev_page is True
        assert plot.has_next_page is False
        assert plot.next_page() is False  # clamped at the last page

        # every configured channel stays recognized, whatever page is drawn
        probe = CommonEEG(
            data=np.zeros((len(names), 8)),
            timestamps=np.arange(8) / 500.0,
            sfreq=500.0,
            ch_names=names,
            ch_types=tuple("eeg" for _ in names),
        )
        assert plot.push(probe) is True
        assert plot.n_pushed == 1
        assert plot.n_points > 0

        # a page change resets only the visible ring, not the push counters
        assert plot.set_page(0) is True
        assert plot.page_label == "1-32/40"
        assert plot.n_points == 0
        assert plot.n_pushed == 1

        # a montage that fits one page is never paged
        plot.configure(TEST_CH_NAMES, 500.0)
        assert plot.n_pages == 1
        assert plot.page_label == "1-16/16"
        assert plot.has_prev_page is False
        assert plot.has_next_page is False

        plot.configure(TEST_CH_NAMES[:4], 500.0)
        assert plot.n_pages == 1
        assert plot.page_label == "1-4/4"
        assert plot.has_prev_page is False
        assert plot.has_next_page is False

    def test_empty_configure_has_one_empty_page(self, qapp):
        from brain_sloreta.gui.widgets import EegPlotWidget

        plot = EegPlotWidget()
        plot.configure((), 500.0)
        assert plot.n_pages == 1
        assert plot.page_label == "0/0"
        assert plot.has_prev_page is False
        assert plot.has_next_page is False
        assert plot.push(make_probe_eeg()) is False

    def test_pager_switches_drive_the_channel_page(
        self, qapp, offscreen_viz_config
    ):
        window = MainWindow(viz_config=offscreen_viz_config)
        try:
            assert window.eeg_page_prev.isEnabled() is False
            assert window.eeg_page_next.isEnabled() is False

            names = tuple(f"CH{i:02d}" for i in range(40))
            window.eeg_plot.configure(names, 500.0)
            window._sync_pager()  # noqa: SLF001
            assert window.eeg_page_prev.isEnabled() is False
            assert window.eeg_page_next.isEnabled() is True

            window.eeg_page_next.click()
            assert window.eeg_page_prev.isEnabled() is True
            assert window.eeg_page_next.isEnabled() is False
            assert window.eeg_plot.page_index == 1

            window.eeg_page_prev.click()
            assert window.eeg_plot.page_index == 0

            # panel headers carry titles/controls only — no readouts
            assert not hasattr(window, "eeg_header_readout")
            assert not hasattr(window, "cortex_header_readout")
            assert window.cortex_scale.colormap
        finally:
            window.shutdown()
            window.close()


class TestColorScaleBar:
    def test_unnumbered_ramp_replaces_the_renderer_bar(self, qapp):
        from PySide6.QtGui import QPixmap

        from brain_sloreta.gui.widgets import ColorScaleBar

        bar = ColorScaleBar("hot")
        assert bar.colormap == "hot"
        assert bar.n_stops >= 2
        assert bar.width() < 200  # compact strip, not a panel-wide bar
        pix = QPixmap(bar.size())
        bar.render(pix)  # paint must not raise


class TestLatestEegSlot:
    def test_latest_only_semantics(self):
        from brain_sloreta.gui.workers import LatestEegSlot

        slot = LatestEegSlot()
        assert slot.take() is None
        first = make_probe_eeg(n_times=4)
        second = make_probe_eeg(n_times=6)
        slot.offer(first)
        slot.offer(second)  # overwrite (latest-only)
        assert slot.take() is second
        assert slot.take() is None  # consumed
        assert slot.n_offered == 2
        slot.offer(first)
        slot.clear()
        assert slot.take() is None


class TestTappedSampleSource:
    def test_tap_forwards_same_object_without_mutation(self):
        from brain_sloreta.gui.workers import LatestEegSlot, TappedSampleSource

        class Inner:
            def __init__(self, chunk):
                self._chunk = chunk
                self.opened = False
                self.closed = False

            def open(self):
                self.opened = True

            def pull(self, timeout):
                chunk, self._chunk = self._chunk, None
                return chunk

            def close(self):
                self.closed = True

        chunk = make_probe_eeg()
        slot = LatestEegSlot()
        inner = Inner(chunk)
        tapped = TappedSampleSource(inner, slot)
        tapped.open()
        assert inner.opened
        assert tapped.pull(0.1) is chunk
        assert slot.take() is chunk  # same object shared read-only
        assert tapped.pull(0.1) is None
        tapped.close()
        assert inner.closed
        assert tapped.inner is inner and tapped.slot is slot


# ---------------------------------------------------------------------------
# Real-data integration (production path: no fakes)
# ---------------------------------------------------------------------------


@pytest.fixture
def replay_outlet():
    """Real eyeblinknishant replay segment + started (handshaken) outlet."""
    from brain_sloreta.lsl_replay import (
        LSLReceiver,
        ReplayOutlet,
        perform_handshake,
        resolve_replay_stream,
    )
    from recording_helpers import REFERENCE_RECORDING, load_segment

    segment = load_segment(REFERENCE_RECORDING, 1000, 10000)  # 20 s @ 500 Hz

    source_id = f"phase10-pytest-{uuid.uuid4().hex[:10]}"
    outlet = ReplayOutlet(segment, source_id=source_id, speed=1.0)
    info = resolve_replay_stream(
        source_id=source_id, stream_name=outlet.stream_name, timeout=10.0
    )
    probe = LSLReceiver(info)
    probe.connect(timeout=10.0)
    perform_handshake(outlet, probe, timeout=10.0)
    probe.close()
    outlet.start()
    try:
        yield SimpleNamespace(
            outlet=outlet,
            source_id=source_id,
            n_channels=segment.n_channels,
            sfreq=float(segment.sfreq),
        )
    finally:
        outlet.close()


class TestRealDataEndToEnd:
    def test_replay_through_production_gui(self, qapp, offscreen_viz_config, replay_outlet):
        from brain_sloreta.lsl_replay import resolve_replay_stream

        window = MainWindow(viz_config=offscreen_viz_config)  # production workers/engine
        receiver = None
        try:
            assert window.state is AppState.DISCONNECTED

            # discovery (real pylsl, bounded wait)
            window.refresh_streams()
            wait_until(lambda: window.state is not AppState.DISCOVERING,
                       15.0, window, "discovery finish")
            found = window.stream_list.streams
            assert any(s.source_id == replay_outlet.source_id for s in found)
            assert window.stream_list.select_source_id(replay_outlet.source_id)

            # connect: LSL → CommonEEG → Device Analyzer → cached model
            window.connect_selected()
            wait_until(
                lambda: window.state in (AppState.READY, AppState.ERROR),
                120.0, window, "connect to READY",
            )
            assert window.state is AppState.READY, window.last_error

            device = window.device_panel.texts()
            assert device["channels"] == str(replay_outlet.n_channels)
            assert f"{replay_outlet.sfreq:g}" in device["sfreq"]
            assert "Fp1" in device["channel_names"]

            model = window.model_panel.texts()
            assert model["anatomy"] == "fsaverage"
            assert model["source_space"] == "oct6"
            assert model["n_sources"] == "8196"
            assert model["forward"].startswith("READY")
            assert model["inverse"].startswith("READY")
            assert model["sloreta"].startswith("READY")

            viewer = window.viewer
            assert viewer is not None
            brain_id = id(viewer.brain)
            assert window.cortex_host.embedded
            receiver = window.connect_result.receiver

            # GUI-thread safety: every render must happen on this thread
            main_ident = threading.get_ident()
            render_idents: list[int] = []
            original_update = viewer.update

            def spy_update(*args, **kwargs):
                render_idents.append(threading.get_ident())
                return original_update(*args, **kwargs)

            viewer.update = spy_update  # type: ignore[method-assign]

            # START: real engine over the live replay
            window.start_acquisition()
            assert window.state is AppState.RUNNING
            engine = window.engine
            assert engine is not None and engine.is_running

            wait_until(lambda: engine.stats.n_updates >= 2, 60.0, window,
                       "2 real estimates")
            assert engine.stats.samples_received > 0
            wait_until(lambda: window.eeg_plot.n_pushed >= 1, 15.0, window,
                       "EEG plot chunks")
            assert window.eeg_plot.n_points > 0

            wait_until(lambda: viewer.stats.n_updates >= 2, 45.0, window,
                       "cortex renders")
            assert wait_until(lambda: viewer.in_place_updates >= 1, 20.0, window,
                              "in-place cortex update")
            assert len(viewer.brain._actors.get("data", [])) == 2  # both hemispheres

            assert render_idents, "viewer.update never called"
            assert all(t == main_ident for t in render_idents), (
                f"visualization off the GUI thread: {set(render_idents)}"
            )

            # STOP → READY
            window.stop_acquisition()
            assert window.state is AppState.READY
            assert not engine.is_running

            # DISCONNECT keeps the persistent viewer
            window.disconnect_stream()
            assert window.state is AppState.DISCONNECTED
            assert window.viewer is viewer
            assert id(window.viewer.brain) == brain_id

            # ordered shutdown
            discovery = window.discovery_worker
            connect = window.connect_worker
            window.close()
            qapp.processEvents()
            assert window.shutting_down
            assert viewer.is_closed
            assert discovery is None or not discovery.isRunning()
            assert connect is None or not connect.isRunning()
            assert receiver is None or not receiver.is_connected
            leftovers = [
                t.name for t in threading.enumerate()
                if t is not threading.main_thread() and t.is_alive()
                and "sloreta-realtime" in t.name
            ]
            assert not leftovers, leftovers

            # outlet teardown removes the stream
            replay_outlet.outlet.close()
            with pytest.raises(Exception):
                resolve_replay_stream(source_id=replay_outlet.source_id, timeout=0.5)
        finally:
            window.shutdown()
            window.close()
