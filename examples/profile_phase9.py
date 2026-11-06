"""Phase 9 performance profiling (MEASUREMENT ONLY - no optimization).

Runs the complete real-data path three times and records stage-by-stage
timings:

    real BrainVision recording (eyeblinknishant)
        -> Device Analyzer (standard_1020)
        -> cached fsaverage anatomy / forward / inverse (prepared ONCE)
        -> Phase 7 LSL replay (speed=1.0)
        -> Phase 8 RealtimeEngine (2 s window, 125-sample step)
        -> RealtimeCortexBridge (latest-only)
        -> Phase 9 CortexViewer / MNE Brain (onscreen)

Nothing scientific is altered: no window/step/sfreq/source-space/inverse
changes, no approximations, no rendering changes. All extra instrumentation
lives in this script (temporary in-process wrappers only) and is removed
before the process exits.

Writes a raw per-update log plus aggregates to
``validation/phase9_profiling_log.txt``.

Usage (from ``D:\\3dbrain``)::

    python examples/profile_phase9.py
"""

from __future__ import annotations

import ctypes
import statistics
import sys
import time
import tracemalloc
import uuid
from ctypes import wintypes
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import brain_sloreta.model as model_mod
import brain_sloreta.sloreta as sloreta_mod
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
    resolve_local_subjects_dir,
)

# Locked Phase 8 parameters: window 1000 samples (2 s), step 125 (250 ms).
WINDOW_N = 1000
UPDATE_N = 125
N_WINDOWS = 12          # >= 10 source updates per repetition
N_REPETITIONS = 3
REPLAY_SPEED = 1.0
RECORDING_NAME = "eyeblinknishant"
SEGMENT_START = 500
DEADLINE_S = 240.0

LOG_PATH = PROJECT_ROOT / "validation" / "phase9_profiling_log.txt"

_lines: list[str] = []


def log(message: str = "") -> None:
    print(message)
    _lines.append(message)


# ---------------------------------------------------------------------------
# Measurement-only wrappers (installed for the profiling process only)
# ---------------------------------------------------------------------------

_apply_calls = 0
_apply_samples: list[float] = []
_estimate_samples: list[float] = []
_inverse_prepare_calls = 0

_orig_apply_inverse = sloreta_mod.apply_inverse
_orig_prepare_inverse = model_mod.prepare_inverse


def _counting_apply_inverse(*args, **kwargs):
    global _apply_calls
    t0 = time.perf_counter()
    out = _orig_apply_inverse(*args, **kwargs)
    _apply_samples.append(time.perf_counter() - t0)
    _apply_calls += 1
    return out


def _counting_prepare_inverse(*args, **kwargs):
    global _inverse_prepare_calls
    _inverse_prepare_calls += 1
    return _orig_prepare_inverse(*args, **kwargs)


def install_wrappers() -> None:
    sloreta_mod.apply_inverse = _counting_apply_inverse
    model_mod.prepare_inverse = _counting_prepare_inverse


def restore_wrappers() -> None:
    sloreta_mod.apply_inverse = _orig_apply_inverse
    model_mod.prepare_inverse = _orig_prepare_inverse


def reset_counters() -> None:
    global _apply_calls
    _apply_calls = 0
    _apply_samples.clear()
    _estimate_samples.clear()


@dataclass
class UpdateRecord:
    rep: int
    sequence: int
    start_sample: int
    end_sample: int
    receive_s: float
    buffer_s: float
    preprocess_s: float
    sloreta_s: float
    apply_s: float
    estimate_s: float
    reduction_s: float
    update_s: float
    render_s: float
    total_render_s: float
    latency_s: float
    end_to_end_s: float
    total_scientific_s: float
    vertices_verified: bool
    hemi_layers: int
    pending_after: int
    engine_queue_after: int

    @property
    def validation_s(self) -> float:
        return max(
            0.0, self.total_render_s - self.reduction_s - self.update_s
        )

    @property
    def remove_add_s(self) -> float:
        return max(0.0, self.update_s - self.render_s)

    @property
    def packaging_s(self) -> float:
        return max(0.0, self.estimate_s - self.apply_s)

    @property
    def handoff_wait_s(self) -> float:
        return max(0.0, self.latency_s - self.total_render_s)


@dataclass
class RepStats:
    rep: int
    records: list[UpdateRecord] = field(default_factory=list)
    produced: int = 0
    pumped: int = 0
    dropped_bridge: int = 0
    dropped_engine: int = 0
    max_pending: int = 0
    max_engine_queue: int = 0
    apply_calls: int = 0
    inverse_prepare_calls: int = 0
    in_place_updates: int = 0
    full_updates: int = 0
    drained: int = 0
    wall_s: float = 0.0
    cpu_s: float = 0.0
    ws_start: int = 0
    ws_peak_start: int = 0
    ws_end: int = 0
    ws_peak_end: int = 0
    mem_series: list[int] = field(default_factory=list)
    mem_peak_series: list[int] = field(default_factory=list)
    brain_id: int = 0
    max_actor_layers: int = 0
    max_actor_layers_ok: bool = True


def _sample(values: list[float], index: int) -> float:
    return values[index] if 0 <= index < len(values) else 0.0


def fmt(value: float, scale: float = 1000.0) -> str:
    return f"{value * scale:8.2f}"


def summarize(values: list[float]) -> str:
    if not values:
        return "      -"
    return (
        f"{fmt(statistics.mean(values))} | {fmt(statistics.median(values))} | "
        f"{fmt(min(values))} | {fmt(max(values))} | "
        f"{fmt(statistics.stdev(values)) if len(values) > 1 else '    0.00'}"
    )


def run_repetition(
    rep: int,
    eeg,
    anatomy,
    sloreta,
    config,
    inverse_baseline: int = 0,
    n_windows: int = N_WINDOWS,
    memory_probe: bool = False,
) -> RepStats:
    rep_stats = RepStats(rep=rep)
    reset_counters()
    rep_stats.ws_start, rep_stats.ws_peak_start = _working_set()
    if memory_probe:
        tracemalloc.start()

    n_samples = WINDOW_N + (n_windows - 1) * UPDATE_N
    segment = slice_commoneeg(eeg, SEGMENT_START, n_samples)
    source_id = f"phase9-profile-{uuid.uuid4().hex[:12]}"
    outlet = ReplayOutlet(segment, source_id=source_id, speed=REPLAY_SPEED)
    receiver: LSLReceiver | None = None
    viewer: CortexViewer | None = None
    engine: RealtimeEngine | None = None
    bridge: RealtimeCortexBridge | None = None
    wall0 = time.perf_counter()
    cpu0 = time.process_time()

    try:
        info = resolve_replay_stream(
            source_id=source_id, stream_name=outlet.stream_name, timeout=10.0
        )
        receiver = LSLReceiver(info)
        receiver.connect(timeout=10.0)
        perform_handshake(outlet, receiver, timeout=10.0)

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
        rep_stats.brain_id = id(viewer.brain)

        # Measure the render call itself without touching core code.
        orig_refresh = viewer._refresh_render
        render_samples: list[float] = []

        def timed_refresh() -> None:
            t0 = time.perf_counter()
            orig_refresh()
            render_samples.append(time.perf_counter() - t0)

        viewer._refresh_render = timed_refresh  # type: ignore[method-assign]

        # Time the whole estimate_window (EvokedArray + apply_inverse +
        # SourceWindow packaging). The engine calls this once per window.
        orig_estimate = sloreta.estimate_window

        def timed_estimate(data, t0: float = 0.0):
            t_est = time.perf_counter()
            out = orig_estimate(data, t0=t0)
            _estimate_samples.append(time.perf_counter() - t_est)
            return out

        sloreta.estimate_window = timed_estimate  # type: ignore[method-assign]

        def note_memory() -> None:
            if memory_probe:
                current, peak = tracemalloc.get_traced_memory()
                rep_stats.mem_series.append(int(current))
                rep_stats.mem_peak_series.append(int(peak))

        outlet.start()
        engine = RealtimeEngine(
            sloreta,
            LslStreamSource(receiver),
            config=config,
            on_result=bridge.on_result,
        )
        # Phase 9.5: drain duplicate queued results on every pump.
        bridge.attach_engine(engine)
        engine.start()

        rendered = 0
        deadline = time.perf_counter() + DEADLINE_S
        while time.perf_counter() < deadline:
            timings = bridge.pump()
            rep_stats.max_pending = max(
                rep_stats.max_pending, bridge.pending_count
            )
            rep_stats.max_engine_queue = max(
                rep_stats.max_engine_queue, engine.pending_results
            )
            if timings is None:
                if (
                    engine.stats.n_updates >= n_windows
                    and bridge.pending_count == 0
                ):
                    break
                time.sleep(0.01)
                continue

            result = bridge.last_pumped_result
            render_s = render_samples[-1] if render_samples else 0.0
            rep_stats.records.append(
                UpdateRecord(
                    rep=rep,
                    sequence=result.sequence,
                    start_sample=result.start_sample,
                    end_sample=result.end_sample,
                    receive_s=result.timings.receive_s,
                    buffer_s=result.timings.buffer_s,
                    preprocess_s=result.timings.preprocess_s,
                    sloreta_s=result.timings.sloreta_s,
                    apply_s=_sample(_apply_samples, result.sequence),
                    estimate_s=_sample(_estimate_samples, result.sequence),
                    reduction_s=timings.reduction_time_s,
                    update_s=timings.update_time_s,
                    render_s=render_s,
                    total_render_s=timings.total_render_s,
                    latency_s=timings.latency_s,
                    end_to_end_s=result.timings.end_to_end_s,
                    total_scientific_s=result.timings.total_scientific_s,
                    vertices_verified=timings.vertices_verified,
                    hemi_layers=len(viewer.brain._actors.get("data", [])),
                    pending_after=bridge.pending_count,
                    engine_queue_after=engine.pending_results,
                )
            )
            rendered += 1
            note_memory()
            rep_stats.max_actor_layers = max(
                rep_stats.max_actor_layers, rep_stats.records[-1].hemi_layers
            )
            if rep_stats.records[-1].hemi_layers != 2:
                rep_stats.max_actor_layers_ok = False
            rep_stats.max_pending = max(
                rep_stats.max_pending, bridge.pending_count
            )
            rep_stats.max_engine_queue = max(
                rep_stats.max_engine_queue, engine.pending_results
            )

        try:
            outlet.wait(timeout=10.0)
        except Exception:
            pass
        engine.stop(timeout=30.0)
        while (timings := bridge.pump()) is not None:
            result = bridge.last_pumped_result
            render_s = render_samples[-1] if render_samples else 0.0
            rep_stats.records.append(
                UpdateRecord(
                    rep=rep,
                    sequence=result.sequence,
                    start_sample=result.start_sample,
                    end_sample=result.end_sample,
                    receive_s=result.timings.receive_s,
                    buffer_s=result.timings.buffer_s,
                    preprocess_s=result.timings.preprocess_s,
                    sloreta_s=result.timings.sloreta_s,
                    apply_s=_sample(_apply_samples, result.sequence),
                    estimate_s=_sample(_estimate_samples, result.sequence),
                    reduction_s=timings.reduction_time_s,
                    update_s=timings.update_time_s,
                    render_s=render_s,
                    total_render_s=timings.total_render_s,
                    latency_s=timings.latency_s,
                    end_to_end_s=result.timings.end_to_end_s,
                    total_scientific_s=result.timings.total_scientific_s,
                    vertices_verified=timings.vertices_verified,
                    hemi_layers=len(viewer.brain._actors.get("data", [])),
                    pending_after=bridge.pending_count,
                    engine_queue_after=engine.pending_results,
                )
            )
            rendered += 1
            note_memory()

        if engine.error is not None:
            raise RuntimeError(f"engine error: {engine.error!r}")

        rep_stats.produced = engine.stats.n_updates
        rep_stats.dropped_engine = engine.stats.dropped_results
        rep_stats.pumped = rendered
        rep_stats.dropped_bridge = bridge.dropped_count
        rep_stats.in_place_updates = viewer.in_place_updates
        rep_stats.full_updates = viewer.full_updates
        rep_stats.drained = bridge.drained_count
        rep_stats.apply_calls = _apply_calls
        rep_stats.inverse_prepare_calls = (
            _inverse_prepare_calls - inverse_baseline
        )
        rep_stats.wall_s = time.perf_counter() - wall0
        rep_stats.cpu_s = time.process_time() - cpu0
        rep_stats.ws_end, rep_stats.ws_peak_end = _working_set()

        viewer._refresh_render = orig_refresh  # type: ignore[method-assign]
        sloreta.estimate_window = orig_estimate  # type: ignore[method-assign]
        return rep_stats
    finally:
        for obj in (engine, outlet, receiver, viewer):
            if obj is not None:
                try:
                    obj.close()
                except Exception:
                    pass


class _PMC(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def _working_set() -> tuple[int, int]:
    """(current, peak) working-set bytes (Windows psapi; Unix resource)."""
    try:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(_PMC),
            wintypes.DWORD,
        ]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        counters = _PMC()
        counters.cb = ctypes.sizeof(counters)
        ok = psapi.GetProcessMemoryInfo(
            kernel32.GetCurrentProcess(),
            ctypes.byref(counters),
            counters.cb,
        )
        if ok:
            return int(counters.WorkingSetSize), int(counters.PeakWorkingSetSize)
    except Exception:
        pass
    try:
        import resource

        peak = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        return peak, peak
    except Exception:  # pragma: no cover - platform dependent
        return 0, 0


def main() -> int:
    log("Phase 9 performance profiling (measurement only, no optimization)")
    log(
        f"locked parameters: sfreq=500 Hz, window={WINDOW_N}, "
        f"step={UPDATE_N}, windows/rep={N_WINDOWS}, reps={N_REPETITIONS}"
    )

    subjects_dir = resolve_local_subjects_dir()
    recordings = [
        r for r in discover_recordings() if r.name == RECORDING_NAME
    ]
    if not recordings:
        raise RuntimeError(
            f"reference recording {RECORDING_NAME!r} not found."
        )
    rec = recordings[0]
    log(f"recording: {rec.name} ({rec.vhdr_path})")
    raw = load_recording(rec.vhdr_path)
    eeg = recording_to_commoneeg(raw, source_name=rec.name)
    log(f"  {eeg.n_channels} channels, {eeg.sfreq:g} Hz, {eeg.n_times} samples")

    config = default_config()
    install_wrappers()

    anatomy = prepare_anatomy(config)
    report = analyze_eeg(eeg, config, montage_name="standard_1020")
    if not report.ok:
        raise RuntimeError(f"device validation failed: {report.issues}")
    setup0 = time.perf_counter()
    sloreta, _geometry = prepare_recorded_pipeline(anatomy, report, config)
    setup_s = time.perf_counter() - setup0
    inverse_prepare_calls_setup = _inverse_prepare_calls
    log(
        f"source space: {anatomy.n_sources} sources; "
        f"prepared inverse setup {setup_s * 1000:.0f} ms, "
        f"prepare_inverse calls during setup: {inverse_prepare_calls_setup}"
    )
    log(f"inverse operator identity: {id(sloreta._inverse_operator):#x} (reused)")
    log(f"subjects_dir: {subjects_dir}")

    reps: list[RepStats] = []
    try:
        for rep in range(1, N_REPETITIONS + 1):
            reset_counters()
            log("")
            log(f"--- repetition {rep}/{N_REPETITIONS} ---")
            stats = run_repetition(
                rep,
                eeg,
                anatomy,
                sloreta,
                config,
                inverse_baseline=inverse_prepare_calls_setup,
            )
            reps.append(stats)
            log(
                f"  produced={stats.produced} rendered={stats.pumped} "
                f"dropped_bridge={stats.dropped_bridge} "
                f"dropped_engine={stats.dropped_engine} "
                f"max_pending={stats.max_pending} "
                f"max_engine_queue={stats.max_engine_queue} "
                f"apply_calls={stats.apply_calls} "
                f"inverse_prepare_calls_in_loop={stats.inverse_prepare_calls} "
                f"wall={stats.wall_s:.1f}s "
                f"cpu={stats.cpu_s:.1f}s "
                f"ws_start={stats.ws_start} ws_end={stats.ws_end} "
                f"ws_peak={stats.ws_peak_end} "
                f"brain_id={stats.brain_id:#x} "
                f"layers_ok={stats.max_actor_layers_ok}"
            )
            for r in stats.records:
                log(
                    f"    seq={r.sequence:2d} samples={r.start_sample}:{r.end_sample} "
                    f"recv={r.receive_s * 1000:7.1f} buf={r.buffer_s * 1000:6.1f} "
                    f"pre={r.preprocess_s * 1000:7.1f} slor={r.sloreta_s * 1000:7.1f} "
                    f"apply={r.apply_s * 1000:7.1f} pkg={r.packaging_s * 1000:5.1f} "
                    f"val={r.validation_s * 1000:5.1f} red={r.reduction_s * 1000:5.1f} "
                    f"rmadd={r.remove_add_s * 1000:7.1f} render={r.render_s * 1000:7.1f} "
                    f"totrender={r.total_render_s * 1000:7.1f} "
                    f"handoff={r.handoff_wait_s * 1000:6.1f} "
                    f"lat={r.latency_s * 1000:7.1f} e2e={r.end_to_end_s * 1000:7.1f} "
                    f"layers={r.hemi_layers} verified={r.vertices_verified}"
                )

        records = [r for s in reps for r in s.records]
        log("")
        log(
            "aggregate table (ms). Format: mean | median | min | max | stdev"
        )
        log("-" * 78)

        def row(label: str, attr: str) -> None:
            log(f"{label:<34} {summarize([getattr(r, attr) for r in records])}")

        row("LSL receive", "receive_s")
        row("Buffer + window extraction", "buffer_s")
        row("Preprocessing", "preprocess_s")
        row("sLORETA total (estimate_window)", "sloreta_s")
        row("  - apply_inverse (prepared op)", "apply_s")
        row("  - estimate packaging/Evoked", "packaging_s")
        row("Bridge validate/map/extract", "validation_s")
        row("Bridge normalization/reduction", "reduction_s")
        row("MNE mesh/data apply (legacy remove+add | in-place)", "remove_add_s")
        row("VTK render + Qt processEvents", "render_s")
        row("Total visual update", "total_render_s")
        row("Bridge handoff wait", "handoff_wait_s")
        row("Visualization latency (queue+render)", "latency_s")
        row("Scientific total (pre+sLORETA)", "total_scientific_s")
        row("Wall end-to-end per result", "end_to_end_s")
        log(
            f"{'Approx T7-T0 visualization': <34} "
            f"{summarize([r.end_to_end_s + r.latency_s for r in records])}"
        )
        log("-" * 78)

        produced = sum(s.produced for s in reps)
        rendered = sum(s.pumped for s in reps)
        dropped_bridge = sum(s.dropped_bridge for s in reps)
        dropped_engine = sum(s.dropped_engine for s in reps)
        max_pending = max((s.max_pending for s in reps), default=0)
        max_queue = max((s.max_engine_queue for s in reps), default=0)
        apply_calls = sum(s.apply_calls for s in reps)
        loop_inverse_calls = sum(s.inverse_prepare_calls for s in reps)
        log("")
        log("queue / scheduling")
        log(f"  source results produced      : {produced}")
        log(f"  source results rendered      : {rendered}")
        log(f"  superseded (bridge dropped)  : {dropped_bridge}")
        log(f"  engine queue dropped         : {dropped_engine}")
        log(f"  maximum pending backlog      : {max_pending} (latest-only slot)")
        log(f"  maximum engine result queue  : {max_queue}")
        log(f"  consumer queue drained       : {sum(s.drained for s in reps)}")
        log(f"  mesh updates                 : "
            f"in_place={sum(s.in_place_updates for s in reps)}, "
            f"full_redraws={sum(s.full_updates for s in reps)}")
        log(f"  apply_inverse calls          : {apply_calls}")
        log(f"  prepare_inverse calls in loop: {loop_inverse_calls}")
        log(
            f"  inverse operator reused      : "
            f"{all(s.inverse_prepare_calls == 0 for s in reps)}"
        )
        log("")
        log("memory / cpu (working set in MiB; tracemalloc excluded here)")
        for s in reps:
            log(
                f"  rep {s.rep}: wall={s.wall_s:.2f}s cpu={s.cpu_s:.2f}s "
                f"cpu_util={100.0 * s.cpu_s / s.wall_s:.0f}% "
                f"ws_start={s.ws_start / 2**20:.1f} MiB "
                f"ws_end={s.ws_end / 2**20:.1f} MiB "
                f"ws_delta={(s.ws_end - s.ws_start) / 2**20:+.1f} MiB "
                f"ws_peak={s.ws_peak_end / 2**20:.1f} MiB "
                f"brain_id={s.brain_id:#x} layers_ok={s.max_actor_layers_ok}"
            )
        log(
            f"  distinct brain ids across reps: "
            f"{len({s.brain_id for s in reps})} (one Brain per run)"
        )
        log("")
        log("--- memory probe (tracemalloc ON; excluded from timing table) ---")
        tracemalloc.start()
        snap0 = tracemalloc.take_snapshot()
        probe = run_repetition(
            0,
            eeg,
            anatomy,
            sloreta,
            config,
            inverse_baseline=inverse_prepare_calls_setup,
            n_windows=6,
            memory_probe=True,
        )
        snap1 = tracemalloc.take_snapshot()
        tm_current, tm_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        if probe.mem_series:
            log(
                f"  traced memory per update (MiB): "
                + ", ".join(f"{v / 2**20:.2f}" for v in probe.mem_series)
            )
            log(
                f"  traced current first->last: "
                f"{probe.mem_series[0] / 2**20:.2f} -> "
                f"{probe.mem_series[-1] / 2**20:.2f} MiB "
                f"(delta {(probe.mem_series[-1] - probe.mem_series[0]) / 2**20:+.2f})"
            )
            log(
                f"  traced peak {tm_peak / 2**20:.2f} MiB; "
                f"ws {probe.ws_start / 2**20:.1f} -> "
                f"{probe.ws_end / 2**20:.1f} MiB "
                f"(delta {(probe.ws_end - probe.ws_start) / 2**20:+.1f})"
            )
        for stat in snap1.compare_to(snap0, "lineno")[:5]:
            log(f"  tmalloc top-diff: {stat}")
        log("")
        log("scientific availability (measured)")
        sci = [r.total_scientific_s for r in records]
        wall = [r.end_to_end_s for r in records]
        vis = [r.latency_s for r in records]
        log(f"  scientific mean {statistics.mean(sci) * 1000:.1f} ms "
            f"-> {1.0 / statistics.mean(sci):.2f} updates/s theoretical")
        log(f"  wall result interval mean {statistics.mean(wall) * 1000:.1f} ms "
            f"-> {1.0 / statistics.mean(wall):.2f} updates/s")
        log(f"  visualization latency mean {statistics.mean(vis) * 1000:.1f} ms "
            f"-> {1.0 / statistics.mean(vis):.2f} renders/s")
    finally:
        restore_wrappers()
        tracemalloc.stop()
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        LOG_PATH.write_text("\n".join(_lines) + "\n", encoding="utf-8")
        print(f"\nlog written: {LOG_PATH}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
