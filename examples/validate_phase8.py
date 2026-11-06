"""Phase 8 validation driver: real-time rolling-window engine.

Runs the Phase 8 :class:`~brain_sloreta.realtime.RealtimeEngine` on a
real local recording through the Phase 7 LSL replay path, twice:

1. **realtime cadence** (speed=1.0) — nominal 250 ms update pacing of
   the EEG source while the engine consumes it;
2. **stress** (speed=0) — the source floods the engine, isolating pure
   scientific throughput.

For every run it verifies the rolling-window contract (first result
only after 1000 samples, +125-sample advances, 87.5 % overlap, finite
(8196, 1000) output, no window skips, no errors, clean shutdown) and
records the full timing breakdown (receive / buffer / preprocess /
sLORETA / total scientific / end-to-end) honestly compared against the
250 ms update interval. The scientific algorithm is never modified to
improve timing (master spec).

Usage (from the project root):

    python examples/validate_phase8.py
"""

from __future__ import annotations

import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from brain_sloreta.config import default_config  # noqa: E402
from brain_sloreta.device import analyze_eeg  # noqa: E402
from brain_sloreta.lsl_replay import (  # noqa: E402
    LSLReceiver,
    ReplayOutlet,
    perform_handshake,
    resolve_replay_stream,
)
from brain_sloreta.logging_setup import setup_logging  # noqa: E402
from brain_sloreta.model import prepare_anatomy  # noqa: E402
from brain_sloreta.realtime import (  # noqa: E402
    LslStreamSource,
    RealtimeEngine,
    RealtimeState,
)
from brain_sloreta.recordings import (  # noqa: E402
    discover_recordings,
    load_recording,
    prepare_recorded_pipeline,
    recording_to_commoneeg,
    slice_commoneeg,
)

LOG_DIR = PROJECT_ROOT / "validation"
LOG_PATH = LOG_DIR / "phase8_validation_log.txt"

WINDOW_N = 1000  # 2 s @ 500 Hz
UPDATE_N = 125  # 0.25 s @ 500 Hz
N_SOURCES = 8196
SEGMENT_START = 500
SEGMENT_N = 3000  # 6 s @ 500 Hz → (3000-1000)//125+1 = 17 windows
EXPECTED_WINDOWS = (SEGMENT_N - WINDOW_N) // UPDATE_N + 1
UPDATE_BUDGET_S = 0.25  # locked update interval


def expected_windows(n_samples: int) -> int:
    if n_samples < WINDOW_N:
        return 0
    return (n_samples - WINDOW_N) // UPDATE_N + 1


def run_engine_on_replay(segment, sloreta, speed: float, timeout: float = 120.0):
    """Replay one segment through LSL into the realtime engine.

    Returns ``(results, arrival_times, engine, wall_s)``; everything is
    closed before returning (no orphaned streams).
    """
    source_id = f"validate8-{uuid.uuid4().hex[:12]}"
    outlet = ReplayOutlet(segment, source_id=source_id, speed=speed)
    receiver = None
    engine = None
    results = []
    arrivals = []
    try:
        info = resolve_replay_stream(
            source_id=source_id, stream_name=outlet.stream_name, timeout=10.0
        )
        receiver = LSLReceiver(info)
        receiver.connect(timeout=10.0)
        perform_handshake(outlet, receiver, timeout=10.0)
        outlet.start()
        engine = RealtimeEngine(
            sloreta, LslStreamSource(receiver), config=default_config()
        )
        engine.start()
        t0 = time.perf_counter()
        deadline = t0 + timeout
        while (
            len(results) < EXPECTED_WINDOWS and time.perf_counter() < deadline
        ):
            remaining = deadline - time.perf_counter()
            result = engine.wait_for_result(timeout=max(0.05, remaining))
            if result is not None:
                results.append(result)
                arrivals.append(time.perf_counter() - t0)
        wall = time.perf_counter() - t0
        return results, arrivals, engine, wall
    finally:
        if engine is not None:
            engine.close()
        outlet.close()
        if receiver is not None:
            receiver.close()


def log_timing_summary(log, results, label: str) -> dict:
    """Log per-phase timing (mean/max, ms) and budget comparison."""
    n = len(results)
    if n == 0:
        log(f"  {label}: no results")
        return {}
    fields = (
        "receive_s",
        "buffer_s",
        "preprocess_s",
        "sloreta_s",
        "total_scientific_s",
        "end_to_end_s",
    )
    stats = {}
    log(f"  {label}: {n} updates")
    for name in fields:
        values = [getattr(r.timings, name) for r in results]
        mean = float(np.mean(values))
        maximum = float(np.max(values))
        stats[name] = (mean, maximum)
        log(
            f"    {name:<22} mean={mean * 1e3:8.1f} ms   "
            f"max={maximum * 1e3:8.1f} ms"
        )
    sci_mean, sci_max = stats["total_scientific_s"]
    verdict = "WITHIN" if sci_max <= UPDATE_BUDGET_S else "EXCEEDS"
    log(
        f"    vs {UPDATE_BUDGET_S * 1e3:.0f} ms update budget: scientific "
        f"processing {verdict} (mean {sci_mean * 1e3:.1f} ms, "
        f"max {sci_max * 1e3:.1f} ms)"
    )
    return stats


def main() -> int:
    setup_logging()
    config = default_config()
    lines: list[str] = []

    def log(msg: str = "") -> None:
        lines.append(msg)
        print(msg)

    log("Phase 8 real-time rolling-window engine validation")
    log(f"generated_utc: {datetime.now(timezone.utc).isoformat()}")
    log(
        f"locked parameters: sfreq={config.sampling_rate:g} Hz, "
        f"window={config.window_seconds:g}s ({WINDOW_N} samples), "
        f"update={config.update_seconds:g}s ({UPDATE_N} samples, "
        f"overlap {(WINDOW_N - UPDATE_N) / WINDOW_N:.1%})"
    )
    log()

    recordings = [
        r for r in discover_recordings() if r.name == "eyeblinknishant"
    ]
    if not recordings:
        log("FATAL: reference recording 'eyeblinknishant' not found.")
        return 1
    log(f"recordings used: {len(recordings)}")

    # Shared prepared model (never rebuilt inside the loop; cached)
    anatomy = prepare_anatomy(config)
    rec = recordings[0]
    raw = load_recording(rec.vhdr_path)
    eeg = recording_to_commoneeg(raw, source_name=rec.name)
    report = analyze_eeg(eeg, config, montage_name="standard_1020")
    if not report.ok:
        log(f"FATAL: device validation failed: {report.issues}")
        return 1
    engine_model, geometry = prepare_recorded_pipeline(anatomy, report, config)
    log(
        f"model: {len(geometry.ch_names)} channels -> {engine_model.method} "
        f"engine ready (prepared once, reused by every update)"
    )
    segment = slice_commoneeg(eeg, SEGMENT_START, SEGMENT_N)
    log(
        f"segment: {rec.name}[{SEGMENT_START}:{SEGMENT_START + SEGMENT_N}] "
        f"({SEGMENT_N} samples, {expected_windows(SEGMENT_N)} windows expected)"
    )
    log()

    all_ok = True

    # ------------------------------------------------------------------
    # 1) Realtime cadence (speed=1.0)
    # ------------------------------------------------------------------
    log("== run 1: realtime cadence (speed=1.0) ==")
    results1, arrivals1, eng1, wall1 = run_engine_on_replay(
        segment, engine_model, speed=1.0
    )
    ok1 = len(results1) == EXPECTED_WINDOWS
    all_ok &= ok1
    log(f"  results: {len(results1)}/{EXPECTED_WINDOWS} ok={ok1}")
    if eng1.error is not None:
        log(f"  engine error: {eng1.error!r}")
        all_ok = False
    if results1:
        first = results1[0]
        log(
            f"  first result: sequence={first.sequence}, "
            f"samples[{first.start_sample}:{first.end_sample}] "
            f"(n={first.n_samples}), latency={eng1.stats.first_result_latency_s:.2f} s "
            f"(incl. {WINDOW_N / config.sampling_rate:.1f} s of data buffering)"
        )
        starts = [r.start_sample for r in results1]
        schedule_ok = (
            starts == [i * UPDATE_N for i in range(len(results1))]
            and all(r.n_samples == WINDOW_N for r in results1)
            and all(r.status == "ok" for r in results1)
        )
        finite_ok = all(
            r.source_estimate is not None
            and r.source_estimate.shape == (N_SOURCES, WINDOW_N)
            and bool(np.isfinite(r.source_estimate).all())
            for r in results1
        )
        stats_ok = (
            eng1.stats.windows_skipped == 0
            and eng1.stats.n_errors == 0
            and eng1.state == RealtimeState.DISCONNECTED  # closed cleanly
        )
        all_ok &= schedule_ok and finite_ok and stats_ok
        log(
            f"  schedule +125 exact={schedule_ok}, "
            f"finite (8196,1000)={finite_ok}, "
            f"skips={eng1.stats.windows_skipped}, errors={eng1.stats.n_errors}"
        )
        if len(arrivals1) > 1:
            gaps = np.diff(arrivals1)
            log(
                f"  observed result cadence: mean={gaps.mean() * 1e3:.1f} ms, "
                f"max={gaps.max() * 1e3:.1f} ms "
                f"(nominal update {UPDATE_BUDGET_S * 1e3:.0f} ms)"
            )
        log_timing_summary(log, results1, "timings (speed=1.0)")
    log()

    # ------------------------------------------------------------------
    # 2) Stress (speed=0): flood, isolates scientific throughput
    # ------------------------------------------------------------------
    log("== run 2: stress flood (speed=0) ==")
    results2, _arrivals2, eng2, wall2 = run_engine_on_replay(
        segment, engine_model, speed=0.0
    )
    ok2 = len(results2) == EXPECTED_WINDOWS
    all_ok &= ok2
    log(f"  results: {len(results2)}/{EXPECTED_WINDOWS} ok={ok2}")
    if eng2.error is not None:
        log(f"  engine error: {eng2.error!r}")
        all_ok = False
    if results2:
        starts = [r.start_sample for r in results2]
        schedule_ok = starts == [i * UPDATE_N for i in range(len(results2))]
        stats_ok = eng2.stats.windows_skipped == 0 and eng2.stats.n_errors == 0
        all_ok &= schedule_ok and stats_ok
        log(f"  schedule +125 exact={schedule_ok}, wall={wall2:.2f} s")
        log_timing_summary(log, results2, "timings (speed=0)")
    log()

    # ------------------------------------------------------------------
    # 3) Lifecycle: clean shutdown, no orphaned streams
    # ------------------------------------------------------------------
    log("== lifecycle ==")
    sid = "validate8-orphan-check"
    try:
        probe = slice_commoneeg(eeg, 0, 500)
        outlet = ReplayOutlet(probe, source_id=sid)
        info = resolve_replay_stream(source_id=sid, timeout=5.0)
        receiver = LSLReceiver(info)
        receiver.connect(timeout=5.0)
        perform_handshake(outlet, receiver, timeout=10.0)
        outlet.start()
        eng = RealtimeEngine(
            engine_model, LslStreamSource(receiver), config=default_config()
        )
        eng.start()
        time.sleep(0.5)
        eng.close()  # stop + close source (STOPPING → STOPPED → DISCONNECTED)
        history = eng.state_history
        outlet.close()
        receiver.close()
        try:
            resolve_replay_stream(source_id=sid, timeout=0.5)
            log("  clean close: FAILED (stream still visible)")
            all_ok = False
        except Exception:
            log(
                f"  clean close: ok (states: "
                f"{[s.value for s in history]}, stream removed)"
            )
        stopped_ok = list(history[:2]) == [
            RealtimeState.CONNECTED,
            RealtimeState.BUFFERING,
        ] and list(history[-3:]) == [
            RealtimeState.STOPPING,
            RealtimeState.STOPPED,
            RealtimeState.DISCONNECTED,
        ]
        all_ok &= stopped_ok
        log(f"  state sequence valid={stopped_ok}")
    except Exception as exc:  # noqa: BLE001
        log(f"  lifecycle FAILED: {exc}")
        all_ok = False
    log()

    log("summary")
    log(f"  all checks passed: {all_ok}")
    log(
        "  NOTE: window=2 s / 1000 samples always; updates advance by 125 "
        "samples (87.5% overlap); windows are sample-driven, never "
        "restarted, never shrunk to 250 ms."
    )
    log(
        "  NOTE: preprocessing runs once per window on window + real FIR "
        "filter-length history (continuous context) — never independently "
        "on 250 ms chunks; the validated preprocess_window is unchanged."
    )
    log(
        "  NOTE: no model preparation occurs in the loop (anatomy/forward/"
        "inverse are prepared once above and reused)."
    )
    log(
        "  NOTE: timing values are measurements on this machine; honest "
        "comparison against the 250 ms update budget is printed per run "
        "and no scientific-algorithm change is made to improve them."
    )

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    LOG_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nlog written: {LOG_PATH}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
