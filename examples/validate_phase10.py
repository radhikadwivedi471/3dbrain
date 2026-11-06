"""Phase 10 real-data end-to-end validation through the PySide6 GUI.

Full production chain (no synthetic EEG, recording never modified):

    BrainVision recording (D:\\3dbrain\\eeg data\\eyeblinknishant)
        → Phase 7 LSL replay (ReplayOutlet, speed=1.0)
        → GUI LSL discovery (DiscoveryWorker)
        → GUI connect (ConnectWorker: LSLReceiver → CommonEEG)
        → Device Analyzer (analyze_eeg, existing API)
        → cached fsaverage anatomy / forward / inverse (existing API)
        → RealtimeEngine (2 s window / 125-sample updates, unchanged)
        → sLORETA (unchanged)
        → Phase 9.5 CortexViewer (persistent Brain, in-place path)
        → PySide6 MainWindow (state machine, timers, EEG plot)

Verifies: discovery, connection, metadata display, model READY, START,
real EEG → estimates → 3D cortex updates (both hemispheres), STOP,
restart (second run produces estimates), disconnect, clean shutdown with
no leftover threads/streams. A log is written to
``validation/phase10_validation_log.txt``.

Usage (from the project root ``D:\\3dbrain``)::

    python examples/validate_phase10.py
"""

from __future__ import annotations

import os
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("QT_API", "pyside6")  # one binding: GUI + pyvistaqt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from brain_sloreta.config import default_config  # noqa: E402
from brain_sloreta.gui.state import AppState  # noqa: E402
from brain_sloreta.lsl_replay import (  # noqa: E402
    LSLReceiver,
    ReplayOutlet,
    perform_handshake,
    resolve_replay_stream,
)
from brain_sloreta.recordings import (  # noqa: E402
    discover_recordings,
    load_recording,
    recording_to_commoneeg,
    slice_commoneeg,
)

LOG_PATH = PROJECT_ROOT / "validation" / "phase10_validation_log.txt"
RECORDING_NAME = "eyeblinknishant"
SEGMENT_START = 1000
SEGMENT_N = 17000  # 34 s @ 500 Hz — outlives both GUI runs with margin
RUN1_TARGET = 5    # estimates required in the first run
RUN2_TARGET = 2    # estimates required after restart
CORTEX_TARGET = 3  # rendered cortex updates required overall

_lines: list[str] = []


def log(message: str = "") -> None:
    # console may be cp1252 (Windows); keep the file UTF-8
    safe = message.encode("cp1252", "replace").decode("cp1252")
    print(safe, flush=True)
    _lines.append(message)


def wait_until(
    predicate,
    timeout: float,
    window,
    label: str,
) -> bool:
    """Pump GUI events until ``predicate()`` or timeout; logs the wait."""
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        if predicate():
            return True
        window.process_ui(0.05)
        time.sleep(0.01)
    ok = bool(predicate())
    log(f"    wait '{label}': {'ok' if ok else 'TIMEOUT'}")
    return ok


def main() -> int:
    started = datetime.now(timezone.utc)
    all_ok = True
    checks: dict[str, bool] = {}

    log("Phase 10 PySide6 GUI real-data end-to-end validation")
    log(f"generated_utc: {started.isoformat()}")

    window = None
    outlet: ReplayOutlet | None = None
    brain_id_before: int | None = None
    viewer_ref = None
    run1_cortex = 0

    try:
        # -- real recording → replay segment --------------------------------
        recordings = [
            r
            for r in discover_recordings()
            if r.name == RECORDING_NAME
        ]
        rec = recordings[0] if recordings else None
        if rec is None:
            raise RuntimeError(
                f"reference recording {RECORDING_NAME!r} not found"
            )
        raw = load_recording(rec.vhdr_path)
        eeg = recording_to_commoneeg(raw, source_name=rec.name)
        segment = slice_commoneeg(eeg, SEGMENT_START, SEGMENT_N)
        log(f"recording: {rec.name} ({eeg.n_channels} ch, {eeg.sfreq:g} Hz)")
        log(f"replay segment: samples {SEGMENT_START}:{SEGMENT_START + SEGMENT_N}")

        source_id = f"phase10-validation-{uuid.uuid4().hex[:12]}"
        outlet = ReplayOutlet(segment, source_id=source_id, speed=1.0)
        # Publisher-side Phase 7 handshake (the GUI never touches the
        # outlet): prove the data path, then push real samples.
        info = resolve_replay_stream(
            source_id=source_id, stream_name=outlet.stream_name, timeout=10.0
        )
        probe = LSLReceiver(info)
        probe.connect(timeout=10.0)
        attempts = perform_handshake(outlet, probe, timeout=10.0)
        probe.close()
        outlet.start()
        log(
            f"LSL replay outlet started: {source_id} (speed=1.0, "
            f"handshake attempts={attempts})"
        )

        # -- GUI (production onscreen configuration) ------------------------
        from PySide6.QtWidgets import QApplication

        from brain_sloreta.gui.main_window import MainWindow

        app = QApplication.instance() or QApplication(sys.argv)
        window = MainWindow()
        window.show()
        window.process_ui(0.2)
        checks["initial_state_disconnected"] = (
            window.state is AppState.DISCONNECTED
        )
        checks["initial_start_disabled"] = not window.start_button.isEnabled()

        # -- discovery -------------------------------------------------------
        log("state: DISCOVERING (refresh)…")
        window.refresh_streams()
        wait_until(
            lambda: window.state is not AppState.DISCOVERING,
            15.0, window, "discovery finish",
        )
        found = window.stream_list.streams
        log(f"  discovered streams: {[(s.name, s.channel_count, s.srate) for s in found]}")
        checks["stream_discovered"] = any(
            s.source_id == source_id for s in found
        )
        selected = window.stream_list.select_source_id(source_id)
        checks["stream_selected"] = selected

        # -- connect → analyze → prepare → READY ----------------------------
        log("state: CONNECTING → ANALYZING DEVICE → PREPARING MODEL …")
        window.connect_selected()
        ok = wait_until(
            lambda: window.state in (AppState.READY, AppState.ERROR),
            90.0, window, "connect to READY",
        )
        if window.state is AppState.ERROR:
            log(f"  ERROR: {window.last_error}")
        checks["connection_succeeded"] = ok and window.state is AppState.READY

        if checks["connection_succeeded"]:
            device = window.device_panel.texts()
            log(f"  device: ch={device['channels']} sfreq={device['sfreq']}")
            log(f"  geometry: {device['geometry']}  reference: {device['reference']}")
            checks["metadata_channels"] = device["channels"] == "32"
            checks["metadata_sfreq"] = "500" in device["sfreq"]
            checks["metadata_channel_names"] = "Fp1" in device["channel_names"]

            model = window.model_panel.texts()
            log(
                f"  model: anatomy={model['anatomy']} src={model['source_space']} "
                f"n={model['n_sources']} fwd={model['forward']} "
                f"inv={model['inverse']} slor={model['sloreta']}"
            )
            checks["model_ready"] = (
                model["anatomy"] == "fsaverage"
                and model["source_space"] == "oct6"
                and model["n_sources"] == "8196"
                and model["forward"].startswith("READY")
                and model["inverse"].startswith("READY")
                and model["sloreta"].startswith("READY")
            )

            viewer = window.viewer
            viewer_ref = viewer
            checks["cortex_viewer_created"] = viewer is not None
            brain_id_before = id(viewer.brain) if viewer else None
            checks["cortex_embedded"] = window.cortex_host.embedded

        # -- START (run 1) ---------------------------------------------------
        log("state: RUNNING (run 1)…")
        window.start_acquisition()
        checks["start_worked"] = window.state is AppState.RUNNING
        if checks["start_worked"]:
            engine = window.engine
            ok = wait_until(
                lambda: engine.stats.n_updates >= RUN1_TARGET,
                60.0, window, f"run1 {RUN1_TARGET} estimates",
            )
            run1_updates = engine.stats.n_updates
            log(f"  run1 estimates: {run1_updates} (target {RUN1_TARGET})")
            checks["estimates_produced_run1"] = ok
            checks["eeg_arrived"] = window.eeg_plot.n_pushed > 0
            checks["eeg_chunks_tapped"] = (
                window.connect_result is not None
                and engine.stats.samples_received > 0
            )
            cortex_ok = wait_until(
                lambda: (window.viewer is not None
                         and window.viewer.stats.n_updates >= CORTEX_TARGET),
                30.0, window, "cortex updates",
            )
            run1_cortex = (
                window.viewer.stats.n_updates if window.viewer else 0
            )
            log(f"  run1 cortex updates rendered: {run1_cortex}")
            checks["cortex_updated_run1"] = cortex_ok
            viewer = window.viewer
            if viewer is not None and viewer.brain is not None:
                layers = len(viewer.brain._actors.get("data", []))
                checks["both_hemispheres"] = layers == 2
                log(f"  brain data layers: {layers}")
            checks["one_persistent_brain"] = (
                viewer is not None and id(viewer.brain) == brain_id_before
            )
            # screenshot of the real GUI (main window embeds the cortex)
            path = PROJECT_ROOT / "validation" / "phase10_gui_run1.png"
            window.process_ui(0.3)
            pix = app.primaryScreen().grabWindow(int(window.winId()))
            saved = (not pix.isNull()) and pix.save(str(path))
            log(
                f"  screenshot: {path.name} "
                f"({pix.width()}x{pix.height()}) saved={saved}"
            )
            checks["gui_screenshot_saved"] = bool(saved)

            # -- STOP --------------------------------------------------------
            log("state: STOPPING → READY …")
            window.stop_acquisition()
            checks["stop_worked"] = window.state is AppState.READY

            # -- restart (run 2) ---------------------------------------------
            log("state: RUNNING (run 2, restart)…")
            window.start_acquisition()
            checks["restart_start_worked"] = window.state is AppState.RUNNING
            if checks["restart_start_worked"]:
                engine = window.engine
                ok2 = wait_until(
                    lambda: engine.stats.n_updates >= RUN2_TARGET,
                    60.0, window, f"run2 {RUN2_TARGET} estimates",
                )
                run2_updates = engine.stats.n_updates
                log(f"  run2 estimates: {run2_updates} (target {RUN2_TARGET})")
                checks["estimates_produced_run2"] = ok2
                checks["cortex_updated_after_restart"] = (
                    window.viewer is not None
                    and window.viewer.stats.n_updates > run1_cortex
                )
                checks["in_place_updates_used"] = (
                    window.viewer is not None
                    and window.viewer.in_place_updates >= 1
                )
                window.stop_acquisition()
                checks["second_stop_worked"] = window.state is AppState.READY

            # -- disconnect ---------------------------------------------------
            log("state: DISCONNECTED (viewer persists)…")
            window.disconnect_stream()
            checks["disconnected"] = window.state is AppState.DISCONNECTED
            checks["viewer_persistent_after_disconnect"] = (
                window.viewer is not None
                and window.viewer is viewer_ref
                and id(window.viewer.brain) == brain_id_before
            )

        # -- shutdown --------------------------------------------------------
        log("closing GUI (ordered shutdown)…")
        discovery = window.discovery_worker
        connect = window.connect_worker
        receiver = (
            window.connect_result.receiver if window.connect_result else None
        )
        window.close()
        app.processEvents()
        checks["shutdown_flag"] = window.shutting_down
        checks["viewer_closed"] = (
            viewer_ref is not None and viewer_ref.is_closed
        )
        checks["workers_finished"] = all(
            w is None or not w.isRunning() for w in (discovery, connect)
        )
        checks["inlet_released"] = receiver is None or not receiver.is_connected
        leftovers = [
            t.name
            for t in threading.enumerate()
            if t is not threading.main_thread() and t.is_alive()
            and "sloreta-realtime" in t.name
        ]
        checks["no_realtime_threads_left"] = not leftovers
        log(f"  leftover realtime threads: {leftovers or 'none'}")

        outlet.close()
        try:
            resolve_replay_stream(source_id=source_id, timeout=0.5)
            checks["stream_removed"] = False
        except Exception:
            checks["stream_removed"] = True

    except Exception as exc:
        all_ok = False
        log(f"ERROR: {exc!r}")
        import traceback

        log(traceback.format_exc())
    finally:
        if window is not None:
            try:
                window.shutdown()
            except Exception:  # noqa: BLE001 - best effort
                pass
        if outlet is not None:
            try:
                outlet.close()
            except Exception:  # noqa: BLE001 - best effort
                pass

    all_ok = all(checks.values()) and bool(checks)
    log("")
    log("checks")
    for name, value in checks.items():
        log(f"  {name}: {value}")
    log("")
    log(
        "real-data validation through GUI (no synthetic EEG): "
        f"{bool(checks)}"
    )
    finished = datetime.now(timezone.utc)
    log(f"duration_s: {(finished - started).total_seconds():.1f}")
    log(f"all checks passed: {all_ok}")
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    LOG_PATH.write_text("\n".join(_lines) + "\n", encoding="utf-8")
    print(f"\nlog written: {LOG_PATH}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
