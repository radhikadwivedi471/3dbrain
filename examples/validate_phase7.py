"""Phase 7 validation driver: LSL replay transport on the reference recording.

Runs on ``eyeblinknishant`` (the project's single test recording):

    recorded CommonEEG → LSL Replay Outlet → LSL Receiver → CommonEEG
    → numerical round-trip comparison → (same) Device Analyzer inputs
    → preprocessing → sLORETA vs the direct (non-LSL) path

plus one realtime-cadence replay (speed=1.0) and lifecycle checks, and
writes a validation log with measured error rates, timing and scientific
similarity. LSL is a transport only: the log verifies that the validated
Phase 5/6 science sees identical data through the transport.

Usage (from the project root):

    python examples/validate_phase7.py
"""

from __future__ import annotations

import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from brain_sloreta.config import default_config  # noqa: E402
from brain_sloreta.device import analyze_eeg  # noqa: E402
from brain_sloreta.lsl_replay import (  # noqa: E402
    METADATA_CONVENTION,
    LSLError,
    LSLReceiver,
    compare_roundtrip,
    perform_handshake,
    replay_and_receive,
    resolve_replay_stream,
    ReplayOutlet,
)
from brain_sloreta.logging_setup import setup_logging  # noqa: E402
from brain_sloreta.model import prepare_anatomy  # noqa: E402
from brain_sloreta.recordings import (  # noqa: E402
    discover_recordings,
    load_recording,
    prepare_recorded_pipeline,
    recording_to_commoneeg,
    slice_commoneeg,
)
from brain_sloreta.sloreta import preprocess_window  # noqa: E402

LOG_DIR = PROJECT_ROOT / "validation"
LOG_PATH = LOG_DIR / "phase7_validation_log.txt"

SEGMENT_SAMPLES = 2500  # 5 s @ 500 Hz for round-trip checks
WINDOW_SAMPLES = 1000  # 2 s @ 500 Hz (one config window) for sLORETA
CADENCE_SEGMENT = 1000  # 2 s @ 500 Hz for the realtime-cadence replay

#: Measured/measured-then-set bounds (see tests/test_lsl_replay.py).
MAX_ABS_ERROR_BOUND = 1e-7
MIN_COSINE_SIMILARITY = 0.9999


def main() -> int:
    setup_logging()
    config = default_config()
    lines: list[str] = []

    def log(msg: str = "") -> None:
        lines.append(msg)
        print(msg)

    log("Phase 7 LSL replay transport validation")
    log(f"generated_utc: {datetime.now(timezone.utc).isoformat()}")
    log(f"metadata convention: {METADATA_CONVENTION}")
    log(f"bounds: round-trip max|err| < {MAX_ABS_ERROR_BOUND:g} V, "
        f"sLORETA cosine > {MIN_COSINE_SIMILARITY}")
    log()

    # Single-recording scope: every validation driver uses eyeblinknishant.
    recordings = [
        r for r in discover_recordings() if r.name == "eyeblinknishant"
    ]
    if not recordings:
        log("FATAL: reference recording 'eyeblinknishant' not found.")
        return 1
    log(f"recordings used: {len(recordings)}")
    log()

    # Shared model (built once; cached by fingerprint)
    anatomy = prepare_anatomy(config)
    first = recordings[0]
    raw0 = load_recording(first.vhdr_path)
    eeg0 = recording_to_commoneeg(raw0, source_name=first.name)
    report0 = analyze_eeg(eeg0, config, montage_name="standard_1020")
    if not report0.ok:
        log(f"FATAL: device validation failed: {report0.issues}")
        return 1
    engine, geometry = prepare_recorded_pipeline(anatomy, report0, config)
    log(f"model: {len(geometry.ch_names)} channels -> {engine.method} "
        f"engine ready (shared by direct and LSL paths)")
    log()

    all_ok = True

    # ------------------------------------------------------------------
    # 1) Round-trip on every recording (accelerated replay)
    # ------------------------------------------------------------------
    log("== round-trip (speed=0, accelerated) ==")
    errors_max: list[float] = []
    for rec in recordings:
        raw = load_recording(rec.vhdr_path)
        eeg = recording_to_commoneeg(raw, source_name=rec.name)
        seg = slice_commoneeg(eeg, 500, SEGMENT_SAMPLES)
        try:
            recv, replay_stats, recv_stats = replay_and_receive(
                seg, source_id=f"validate7-rt-{rec.name}"
            )
        except LSLError as exc:
            log(f"  [{rec.name}] FAILED: {exc}")
            all_ok = False
            continue
        rep = compare_roundtrip(seg, recv)
        metadata_ok = (
            recv.ch_names == seg.ch_names
            and recv.ch_types == seg.ch_types
            and recv.reference == seg.reference
            and recv.coordinate_frame == seg.coordinate_frame
            and recv.bads == seg.bads
            and dict(recv.device_metadata) == dict(seg.device_metadata)
            and recv.sfreq == seg.sfreq
            and (recv.montage is None) == (seg.montage is None)
        )
        ok = (
            rep.max_abs_error < MAX_ABS_ERROR_BOUND
            and rep.channel_order_equal
            and rep.timestamps_monotonic
            and replay_stats.finished
            and metadata_ok
        )
        all_ok &= ok
        errors_max.append(rep.max_abs_error)
        log(f"  [{rec.name}] ok={ok}")
        log(f"    samples {rep.sample_count_difference:+d}, "
            f"max|err|={rep.max_abs_error:.3e} V, mean|err|={rep.mean_abs_error:.3e}, "
            f"rms={rep.rms_error:.3e}")
        log(f"    effective rate={rep.effective_rate_hz:.2f} Hz "
            f"(nominal {seg.sfreq:g}), timestamps monotonic={rep.timestamps_monotonic}")
        log(f"    metadata preserved={metadata_ok}, "
            f"replay sent={replay_stats.samples_sent}/{replay_stats.samples_total}, "
            f"receive={recv_stats.samples_received} in {recv_stats.duration_seconds:.2f}s")
    if errors_max:
        log(f"  worst max|err| across recordings: {max(errors_max):.3e} V")
    log()

    # ------------------------------------------------------------------
    # 2) Realtime cadence (speed=1.0)
    # ------------------------------------------------------------------
    log("== realtime cadence (speed=1.0) ==")
    rec = next(r for r in recordings if r.name == "eyeblinknishant")
    raw = load_recording(rec.vhdr_path)
    eeg = recording_to_commoneeg(raw, source_name=rec.name)
    seg = slice_commoneeg(eeg, 500, CADENCE_SEGMENT)
    nominal = CADENCE_SEGMENT / seg.sfreq
    t0 = time.perf_counter()
    try:
        recv, replay_stats, recv_stats = replay_and_receive(
            seg, source_id="validate7-cadence", speed=1.0, receive_timeout=30.0
        )
        wall = time.perf_counter() - t0
        rep = compare_roundtrip(seg, recv)
        ok = (
            rep.max_abs_error < MAX_ABS_ERROR_BOUND
            and replay_stats.finished
            and recv_stats.timestamps_monotonic
            and 0.4 * nominal < recv_stats.duration_seconds < 3.0 * nominal
        )
        all_ok &= ok
        log(f"  [{rec.name}] ok={ok}")
        log(f"    nominal duration={nominal:.2f}s, "
            f"receive duration={recv_stats.duration_seconds:.2f}s, "
            f"wall (incl. handshake)={wall:.2f}s")
        log(f"    effective receive rate={recv_stats.effective_rate_hz:.1f} Hz, "
            f"max|err|={rep.max_abs_error:.3e} V")
    except LSLError as exc:
        log(f"  FAILED: {exc}")
        all_ok = False
    log()

    # ------------------------------------------------------------------
    # 3) sLORETA: direct path vs LSL-received data (same engine)
    # ------------------------------------------------------------------
    log("== sLORETA direct vs LSL path (shared engine) ==")
    cosines: list[float] = []
    for rec in recordings:
        raw = load_recording(rec.vhdr_path)
        eeg = recording_to_commoneeg(raw, source_name=rec.name)
        seg = slice_commoneeg(eeg, 500, WINDOW_SAMPLES)
        try:
            recv, _, _ = replay_and_receive(
                seg, source_id=f"validate7-stc-{rec.name}"
            )
        except LSLError as exc:
            log(f"  [{rec.name}] FAILED: {exc}")
            all_ok = False
            continue
        t0 = 500 / seg.sfreq
        direct = engine.estimate_window(
            preprocess_window(seg.data, seg.sfreq, config), t0=t0
        ).data
        via_lsl = engine.estimate_window(
            preprocess_window(recv.data, recv.sfreq, config), t0=t0
        ).data
        n1, n2 = np.linalg.norm(direct), np.linalg.norm(via_lsl)
        cos = float(np.sum(direct * via_lsl) / (n1 * n2)) if n1 > 0 and n2 > 0 else float("nan")
        peak_direct = int(np.argmax(np.abs(direct).mean(axis=0)))
        peak_lsl = int(np.argmax(np.abs(via_lsl).mean(axis=0)))
        ok = (
            np.isfinite(via_lsl).all()
            and cos > MIN_COSINE_SIMILARITY
            and peak_direct == peak_lsl
        )
        all_ok &= ok
        cosines.append(cos)
        log(f"  [{rec.name}] ok={ok}")
        log(f"    stc shape={via_lsl.shape}, finite={bool(np.isfinite(via_lsl).all())}, "
            f"cosine={cos:.12f}")
        log(f"    peak vertex: direct={peak_direct}, lsl={peak_lsl}, "
            f"same={peak_direct == peak_lsl}")
    if cosines:
        log(f"  cosine similarity: min={min(cosines):.12f}, max={max(cosines):.12f}")
    log()

    # ------------------------------------------------------------------
    # 4) Lifecycle: handshake, clean close, no orphaned streams
    # ------------------------------------------------------------------
    log("== lifecycle ==")
    seg_small = slice_commoneeg(eeg, 0, 500)
    sid = "validate7-lifecycle"
    try:
        outlet = ReplayOutlet(seg_small, source_id=sid)
        info = resolve_replay_stream(source_id=sid, timeout=5.0)
        receiver = LSLReceiver(info)
        receiver.connect(timeout=5.0)
        attempts = perform_handshake(outlet, receiver, timeout=10.0)
        outlet.start()
        receiver.receive(seg_small.n_times, timeout=10.0)
        outlet.wait(timeout=10.0)
        receiver.close()
        outlet.close()
        outlet.close()  # idempotent
        try:
            resolve_replay_stream(source_id=sid, timeout=0.5)
            log("  handshake + clean close: FAILED (stream still visible)")
            all_ok = False
        except LSLError:
            log(f"  handshake + clean close: ok ({attempts} warmup attempts, "
                f"stream removed after close)")
    except LSLError as exc:
        log(f"  lifecycle FAILED: {exc}")
        all_ok = False
    log()

    log("summary")
    log(f"  all checks passed: {all_ok}")
    log("  NOTE: round-trip error is float32 LSL transport quantization "
        "(measured, bounded); no data is otherwise altered.")
    log("  NOTE: sLORETA similarity compares the validated pipeline applied "
        "to identical data via two transports; real recordings provide no "
        "cortical ground truth, so no accuracy claims are made.")

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    LOG_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nlog written: {LOG_PATH}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
