"""Publish the reference recording as a live LSL EEG stream.

Standalone publisher — no GUI, no Qt. Run it in one console and the
application in a second console:

    window A:  python examples\\stream_recording.py
    window B:  python -m brain_sloreta.main

Then in the GUI: DISCOVER -> select "BrainVision-EEG-Replay" -> CONNECT
-> START. Ctrl+C in window A tears the stream down cleanly.

What it does (same Phase 7 transport the validation drivers use, nothing
duplicated):

    BrainVision recording (eeg data/eyeblinknishant)
        -> recording_to_commoneeg / slice_commoneeg (read-only)
        -> tiled to --minutes so one long-lived outlet keeps the stream
           alive (the raw recording is only ~37 s; restarting the outlet
           would invalidate the inlet the GUI already opened)
        -> ReplayOutlet (LSL push at --speed x nominal cadence)
        -> publisher-side handshake (perform_handshake) so the first real
           sample is never lost to an unopened data socket
        -> pump until Ctrl+C or the tiled segment ends -> close()

Usage (from the project root ``D:\\3dbrain``)::

    python examples/stream_recording.py
    python examples/stream_recording.py --minutes 30
    python examples/stream_recording.py --minutes 0 --speed 1.0
    python examples/stream_recording.py --start 0 --speed 2.0
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np  # noqa: E402

from brain_sloreta.eeg import CommonEEG  # noqa: E402
from brain_sloreta.lsl_replay import (  # noqa: E402
    DEFAULT_STREAM_NAME,
    LSLReceiver,
    ReplayOutlet,
    perform_handshake,
    resolve_replay_stream,
)
from brain_sloreta.logging_setup import setup_logging  # noqa: E402
from brain_sloreta.recordings import (  # noqa: E402
    discover_recordings,
    load_recording,
    recording_to_commoneeg,
    slice_commoneeg,
)

DEFAULT_RECORDING = "eyeblinknishant"
DEFAULT_START = 1000  # same lead-in the validation drivers use
DEFAULT_MINUTES = 10.0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="stream_recording.py",
        description="Publish the reference recording as a live LSL EEG "
        "stream for the brain-sloreta GUI.",
    )
    parser.add_argument(
        "--recording",
        default=DEFAULT_RECORDING,
        help=f"recording name without extension (default: {DEFAULT_RECORDING}).",
    )
    parser.add_argument(
        "--start",
        type=int,
        default=DEFAULT_START,
        help="first sample of the segment (default: %(default)s).",
    )
    parser.add_argument(
        "--minutes",
        type=float,
        default=DEFAULT_MINUTES,
        help="how long the stream should stay up; the segment is tiled to "
        "reach it. 0 replays the segment exactly once "
        f"(default: {DEFAULT_MINUTES:g}).",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=1.0,
        help="playback rate multiplier; 1.0 = real time, 0 = as fast as "
        "possible (default: 1.0).",
    )
    parser.add_argument(
        "--chunk",
        type=int,
        default=64,
        help="samples per LSL push_chunk (default: %(default)s).",
    )
    parser.add_argument(
        "--source-id",
        default=None,
        help="LSL source_id (default: brainvision-replay:<recording>). "
        "Two publishers must not share one.",
    )
    parser.add_argument(
        "--stream-name",
        default=DEFAULT_STREAM_NAME,
        help=f"LSL stream name (default: {DEFAULT_STREAM_NAME!r}).",
    )
    return parser.parse_args(argv)


def build_segment(
    recording_name: str,
    start_sample: int,
    minutes: float,
) -> tuple[CommonEEG, int]:
    """Load the recording, slice it and tile it to the requested duration.

    Returns the tiled segment and the number of passes used.
    """
    recordings = [r for r in discover_recordings() if r.name == recording_name]
    if not recordings:
        available = ", ".join(sorted(r.name for r in discover_recordings())) or "none"
        raise SystemExit(
            f"recording {recording_name!r} not found in the recordings "
            f"directory. Available: {available}"
        )
    info = recordings[0]
    raw = load_recording(info.vhdr_path)
    whole = recording_to_commoneeg(raw, source_name=info.name)

    if start_sample < 0 or start_sample >= whole.n_times:
        raise SystemExit(
            f"--start {start_sample} is outside the recording "
            f"(0..{whole.n_times - 1})."
        )
    n_samples = whole.n_times - start_sample
    base = slice_commoneeg(whole, start_sample, n_samples)

    base_seconds = base.n_times / base.sfreq
    if minutes > 0:
        passes = max(1, int(math.ceil(minutes * 60.0 / base_seconds)))
    else:
        passes = 1

    if passes == 1:
        return base, 1

    total = base.n_times * passes
    tiled = CommonEEG(
        data=np.tile(np.asarray(base.data, dtype=float), (1, passes)),
        timestamps=np.arange(total, dtype=float) / base.sfreq,
        sfreq=base.sfreq,
        ch_names=base.ch_names,
        ch_types=base.ch_types,
        montage=base.montage,
        coordinate_frame=base.coordinate_frame,
        reference=base.reference,
        bads=base.bads,
        device_metadata=dict(base.device_metadata),
    )
    return tiled, passes


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    setup_logging()

    if args.speed < 0:
        raise SystemExit(f"--speed must be >= 0, got {args.speed}.")
    if args.chunk < 1:
        raise SystemExit(f"--chunk must be >= 1, got {args.chunk}.")

    segment, passes = build_segment(args.recording, args.start, args.minutes)
    source_id = args.source_id or f"brainvision-replay:{args.recording}"

    segment_seconds = segment.n_times / segment.sfreq
    print(
        f"recording   : {args.recording}\n"
        f"segment     : samples {args.start}..{args.start + segment.n_times}, "
        f"{segment.n_channels} ch @ {segment.sfreq:g} Hz\n"
        f"passes      : {passes} ({segment_seconds:.1f} s each, "
        f"{segment.n_times / segment.sfreq:.1f} s total @ speed={args.speed:g})\n"
        f"stream      : name={args.stream_name!r} source_id={source_id!r}",
        flush=True,
    )

    outlet: ReplayOutlet | None = None
    probe: LSLReceiver | None = None
    started = time.perf_counter()
    try:
        outlet = ReplayOutlet(
            segment,
            stream_name=args.stream_name,
            source_id=source_id,
            speed=args.speed,
            chunk_size=args.chunk,
        )
        # The stream exists from construction; prove the data path before
        # timed pushing, otherwise the first samples vanish into an
        # unopened socket (Phase 7 handshake, publisher side).
        print("handshake   : resolving own stream ...", flush=True)
        stream_info = resolve_replay_stream(
            source_id=outlet.source_id,
            stream_name=outlet.stream_name,
            timeout=10.0,
        )
        probe = LSLReceiver(stream_info)
        probe.connect(timeout=10.0)
        attempts = perform_handshake(outlet, probe, timeout=10.0)
        probe.close()
        probe = None

        outlet.start()
        print(
            f"handshake   : ok ({attempts} attempt(s))\n"
            "publishing  : Ctrl+C to stop\n",
            flush=True,
        )

        last_report = 0.0
        while outlet.is_running:
            time.sleep(0.1)
            now = time.perf_counter()
            if now - last_report >= 5.0:
                last_report = now
                stats = outlet.stats
                sent_s = stats.samples_sent / segment.sfreq
                print(
                    f"\r  sent {stats.samples_sent}/{stats.samples_total} samples "
                    f"({sent_s:.1f} s of data, "
                    f"{stats.effective_rate_hz:.1f} Hz effective)   ",
                    end="",
                    flush=True,
                )
        print("\nreplay      : segment finished (stream still registered).", flush=True)
    except KeyboardInterrupt:
        print("\nstopping    : Ctrl+C received ...", flush=True)
    except Exception as exc:  # noqa: BLE001 — surface a clean message, not a trace
        print(f"\nerror       : {exc}", flush=True)
        return 1
    finally:
        if probe is not None:
            probe.close()
        if outlet is not None:
            outlet.close()
            stats = outlet.stats
            print(
                f"closed      : {stats.samples_sent}/{stats.samples_total} samples "
                f"over {time.perf_counter() - started:.1f} s "
                f"(monotonic={stats.timestamps_monotonic})",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
