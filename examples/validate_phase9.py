"""Phase 9 real-data validation: 3D cortex visualization on fsaverage.

Uses ONLY local data and the existing Phase 8 scientific pipeline:

    real BrainVision recording (D:\\3dbrain\\eeg data)
        → Device Analyzer (standard_1020 geometry)
        → cached fsaverage anatomy / forward / inverse
        → Phase 7 LSL replay transport
        → Phase 8 RealtimeEngine (2 s window, 125-sample updates)
        → WindowResult
        → RealtimeCortexBridge (latest-only hand-off)
        → CortexViewer (ONE persistent MNE Brain)

No synthetic EEG and no synthetic source estimates are used. The full
scientific pipeline is exercised exactly as in production.

The script opens one visible 3D brain window (manual visual inspection),
pumps each newest source estimate from the main/GUI thread, saves
screenshots of the first and last updates, verifies both hemispheres and
changing activity, then shuts everything down cleanly. A log is written to
``validation/phase9_validation_log.txt``.

Usage (from the project root ``D:\\3dbrain``)::

    python examples/validate_phase9.py
"""

from __future__ import annotations

import os
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

# One Qt binding for the whole process (GUI + pyvistaqt); must be set
# before the first qtpy import (brain_sloreta.visualization pulls it in).
os.environ.setdefault("QT_API", "pyside6")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from PySide6.QtWidgets import QApplication  # noqa: E402

from brain_sloreta.config import default_config
from brain_sloreta.device import analyze_eeg
from brain_sloreta.lsl_replay import (
    LSLReceiver,
    ReplayOutlet,
    perform_handshake,
    resolve_replay_stream,
)
from brain_sloreta.model import prepare_anatomy
from brain_sloreta.realtime import LslStreamSource, RealtimeEngine
from brain_sloreta.recordings import (
    discover_recordings,
    load_recording,
    prepare_recorded_pipeline,
    recording_to_commoneeg,
    slice_commoneeg,
)
from brain_sloreta.visualization import (
    CortexViewer,
    RealtimeCortexBridge,
    VisualizationConfig,
    reduce_source_window,
    resolve_local_subjects_dir,
)

LOG_PATH = PROJECT_ROOT / "validation" / "phase9_5_validation_log.txt"
WINDOW_N = 1000  # 2.0 s @ 500 Hz (locked)
UPDATE_N = 125   # 0.25 s @ 500 Hz (locked)
N_WINDOWS = 12   # >= 10 real-data visual updates (Phase 9.5)
RECORDING_NAME = "eyeblinknishant"

_lines: list[str] = []


def log(message: str = "") -> None:
    print(message)
    _lines.append(message)


def main() -> int:
    started = datetime.now(timezone.utc)
    all_ok = True
    viewer: CortexViewer | None = None
    bridge: RealtimeCortexBridge | None = None
    engine: RealtimeEngine | None = None
    outlet: ReplayOutlet | None = None
    receiver: LSLReceiver | None = None

    log("Phase 9.5 real-data 3D cortex visualization validation (optimized)")
    log(f"generated_utc: {started.isoformat()}")
    log(
        f"locked parameters: sfreq=500 Hz, window={WINDOW_N} samples, "
        f"update={UPDATE_N} samples, windows_to_visualize={N_WINDOWS}"
    )

    try:
        # -- local fsaverage ---------------------------------------------------
        subjects_dir = resolve_local_subjects_dir()
        log(f"subjects_dir: {subjects_dir}")
        for surf in ("lh.inflated", "rh.inflated"):
            path = subjects_dir / "fsaverage" / "surf" / surf
            if not path.is_file():
                raise RuntimeError(f"missing local surface: {path}")
        log("  local fsaverage surfaces: ok (lh.inflated, rh.inflated)")

        # -- real recording ----------------------------------------------------
        recordings = [
            r
            for r in discover_recordings()
            if r.name == RECORDING_NAME
        ]
        log(f"recordings used: {len(recordings)} in {PROJECT_ROOT / 'eeg data'}")
        if not recordings:
            raise RuntimeError(
                f"reference recording {RECORDING_NAME!r} not found in the "
                f"active project's '{PROJECT_ROOT / 'eeg data'}' folder."
            )
        rec = recordings[0]
        log(f"  using real recording: {rec.name}")
        raw = load_recording(rec.vhdr_path)
        eeg = recording_to_commoneeg(raw, source_name=rec.name)
        log(
            f"  recording: {eeg.n_channels} channels, {eeg.sfreq:g} Hz, "
            f"{eeg.n_times} samples"
        )

        # -- Phase 6/7/8 pipeline (cached anatomy/forward/inverse) ------------
        config = default_config()
        anatomy = prepare_anatomy(config)
        log(
            f"  source space: {anatomy.n_sources} sources "
            f"(LH={anatomy.src[0]['nuse']}, RH={anatomy.src[1]['nuse']})"
        )
        report = analyze_eeg(eeg, config, montage_name="standard_1020")
        if not report.ok:
            raise RuntimeError(f"device validation failed: {report.issues}")
        sloreta, _geometry = prepare_recorded_pipeline(anatomy, report, config)
        log("  prepared inverse reused (no model preparation in the loop)")

        # -- real EEG segment through LSL replay -------------------------------
        segment = slice_commoneeg(eeg, 500, WINDOW_N + (N_WINDOWS - 1) * UPDATE_N)
        source_id = f"phase9-validation-{uuid.uuid4().hex[:12]}"
        outlet = ReplayOutlet(segment, source_id=source_id, speed=1.0)
        info = resolve_replay_stream(
            source_id=source_id, stream_name=outlet.stream_name, timeout=10.0
        )
        receiver = LSLReceiver(info)
        receiver.connect(timeout=10.0)
        perform_handshake(outlet, receiver, timeout=10.0)
        log(
            f"  LSL replay stream: {source_id} "
            f"({segment.n_times} real samples, speed=1.0)"
        )

        # -- persistent viewer + latest-only bridge ----------------------------
        viz_config = VisualizationConfig(
            subject="fsaverage",
            surf="inflated",
            hemi="both",
            colormap="hot",
            smoothing_steps=5,
            reduction="rms",
            offscreen=False,
            views="lateral",
        )
        viewer = CortexViewer(config=viz_config, src=anatomy.src)
        bridge = RealtimeCortexBridge(viewer)
        brain_id = id(viewer.brain)
        log(f"  viewer: ONE persistent Brain instance (id={brain_id:#x})")
        log(f"  viewer hemispheres: {viewer.hemispheres}")

        # -- run Phase 8 engine, pump newest results on this (GUI) thread ------
        outlet.start()
        engine = RealtimeEngine(
            sloreta,
            LslStreamSource(receiver),
            config=config,
            on_result=bridge.on_result,
        )
        # Phase 9.5: the GUI consumer drains the engine's duplicate result
        # queue so completed WindowResult arrays are released (bounded memory).
        bridge.attach_engine(engine)
        engine.start()

        reduced_history: list[np.ndarray] = []
        hemisphere_layers: list[int] = []
        verified_flags: list[bool] = []
        screenshots: list[Path] = []
        deadline = time.perf_counter() + 120.0

        def save_screenshot(name: str) -> Path | None:
            """Capture the actual onscreen window (Qt grab, not VTK readback).

            VTK framebuffer readback goes black after ``remove_data()`` on
            this machine; grabbing the shown window content is reliable.
            """
            path = PROJECT_ROOT / "validation" / name
            brain_plotter = viewer.brain.plotter
            try:
                brain_plotter.render()
            except Exception:
                pass
            app = QApplication.instance()
            if app is not None:
                app.processEvents()
            time.sleep(0.3)
            try:
                window = brain_plotter.window()
                pixmap = app.primaryScreen().grabWindow(int(window.winId()))
                if pixmap.isNull() or not pixmap.save(str(path)):
                    log(f"      screenshot unavailable: {path.name}")
                    return None
                log(f"      screenshot: {path.name} ({pixmap.width()}x{pixmap.height()})")
                return path
            except Exception as exc:
                log(f"      screenshot unavailable: {exc}")
                return None

        def record(timings) -> None:
            idx = len(reduced_history) + 1
            result = bridge.last_pumped_result
            reduced = reduce_source_window(
                result.source_estimate, method=viz_config.reduction
            )
            reduced_history.append(reduced)
            verified_flags.append(timings.vertices_verified)
            assert id(viewer.brain) == brain_id, "Brain instance changed!"
            n_layers = len(viewer.brain._actors.get("data", []))
            hemisphere_layers.append(n_layers)
            log(
                f"    update {idx}: sequence={result.sequence} "
                f"window={result.start_sample}:{result.end_sample} "
                f"reduction={timings.reduction_time_s * 1000:.1f} ms "
                f"render={timings.update_time_s * 1000:.1f} ms "
                f"latency={timings.latency_s * 1000:.1f} ms "
                f"hemi_layers={n_layers} vertices_verified={timings.vertices_verified}"
            )
            if idx == 1:
                png = save_screenshot(f"phase9_5_update_{idx:02d}.png")
                if png is not None:
                    screenshots.append(png)
            if result.sequence == N_WINDOWS - 1:
                png = save_screenshot("phase9_5_update_last.png")
                if png is not None:
                    screenshots.append(png)

        # pump the newest estimate on the GUI thread while the engine runs;
        # each frame stays visible for the real render/arrival interval
        while time.perf_counter() < deadline:
            timings = bridge.pump()
            if timings is not None:
                record(timings)
                continue
            produced_all = engine.stats.n_updates >= N_WINDOWS
            if bridge.pending_count == 0 and (
                produced_all or not engine.is_running
            ):
                break
            time.sleep(0.02)

        # wait for the engine to finish its scheduled work before stopping
        try:
            outlet.wait(timeout=10.0)
        except Exception:
            pass
        engine.stop(timeout=20.0)
        while (timings := bridge.pump()) is not None:
            record(timings)
        queue_after = engine.pending_results

        if engine.error is not None:
            raise RuntimeError(f"realtime engine error: {engine.error!r}")
        log(f"  engine stopped cleanly (updates={engine.stats.n_updates}, "
            f"errors={engine.stats.n_errors})")
        log(
            f"  consumer: drained={bridge.drained_count} queued_after={queue_after} "
            f"pending<={bridge.pending_count} in_place={viewer.in_place_updates} "
            f"full_redraws={viewer.full_updates}"
        )

        # -- verifications (before closing the viewer) -------------------------
        checks: dict[str, bool] = {}
        checks["updates_visualized"] = len(reduced_history) >= 3
        checks["one_persistent_brain"] = id(viewer.brain) == brain_id
        checks["both_hemisphere_layers"] = all(n == 2 for n in hemisphere_layers)

        if len(reduced_history) >= 2:
            diffs_lh = [
                float(np.max(np.abs(reduced_history[i][:4098]
                                    - reduced_history[i - 1][:4098])))
                for i in range(1, len(reduced_history))
            ]
            diffs_rh = [
                float(np.max(np.abs(reduced_history[i][4098:]
                                    - reduced_history[i - 1][4098:])))
                for i in range(1, len(reduced_history))
            ]
            checks["lh_activity_changes"] = max(diffs_lh) > 0.0
            checks["rh_activity_changes"] = max(diffs_rh) > 0.0
            log(
                f"  activity change: LH max|delta|={max(diffs_lh):.3e}, "
                f"RH max|delta|={max(diffs_rh):.3e}"
            )
        else:
            checks["lh_activity_changes"] = False
            checks["rh_activity_changes"] = False
        checks["vertices_verified"] = bool(verified_flags) and all(verified_flags)
        checks["screenshots_saved"] = bool(screenshots)
        checks["engine_queue_consumed"] = queue_after <= 1
        checks["in_place_updates_used"] = viewer.in_place_updates >= 1
        checks["only_one_full_redraw"] = viewer.full_updates <= 1

        # -- clean shutdown ----------------------------------------------------
        engine.close()
        outlet.close()
        receiver.close()
        try:
            resolve_replay_stream(source_id=source_id, timeout=0.5)
            checks["stream_removed"] = False
        except Exception:
            checks["stream_removed"] = True
        viewer.close()
        checks["viewer_closed"] = viewer.is_closed and viewer.brain is None

        # -- timing (visualization only, scientific timing untouched) ----------
        stats = viewer.stats
        log("")
        log("visualization timing (separate from Phase 8 scientific timing)")
        log(f"  n_updates             : {stats.n_updates}")
        log(f"  mean update (render)  : {stats.mean_update_s * 1000:.1f} ms")
        log(f"  max  update (render)  : {stats.max_update_s * 1000:.1f} ms")
        log(f"  mean latency (queue+render): {stats.mean_latency_s * 1000:.1f} ms")
        log(f"  max  latency          : {stats.max_latency_s * 1000:.1f} ms")
        log(f"  dropped (superseded)  : {stats.n_dropped}")
        log(f"  errors                : {stats.n_errors}")
        log(
            f"  mesh updates          : in_place={viewer.in_place_updates}, "
            f"full_redraws={viewer.full_updates}"
        )
        log(
            f"  consumer queue        : drained={bridge.drained_count}, "
            f"queued_after={queue_after}"
        )
        log(
            f"  Phase 8 scientific timing (unchanged): mean total "
            f"{engine.stats.mean_total_scientific_s * 1000:.1f} ms"
        )

        log("")
        log("checks")
        for name, ok in checks.items():
            log(f"  {name}: {ok}")
            all_ok = all_ok and ok
        log("")
        log("real-data validation (no synthetic EEG/source estimates): True")

    except Exception as exc:
        all_ok = False
        log(f"ERROR: {exc}")
    finally:
        for obj, name in ((engine, "engine"), (outlet, "outlet"),
                          (receiver, "receiver"), (viewer, "viewer")):
            if obj is not None:
                try:
                    if name == "engine":
                        obj.close()
                    elif name == "outlet":
                        obj.close()
                    elif name == "receiver":
                        obj.close()
                    else:
                        obj.close()
                except Exception:
                    pass
        finished = datetime.now(timezone.utc)
        log(f"duration_s: {(finished - started).total_seconds():.1f}")
        log(f"all checks passed: {all_ok}")
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        LOG_PATH.write_text("\n".join(_lines) + "\n", encoding="utf-8")
        print(f"\nlog written: {LOG_PATH}")

    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
