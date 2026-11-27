"""Publish the reference recording as a live LSL EEG stream.

Standalone publisher — no GUI, no Qt. Run it in one console and the
application in a second console:

    window A:  python examples\\stream_recording.py
    window B:  python examples\\stream_recording.py --cycle   (playlist)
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

With ``--cycle`` every discovered recording is sliced to SECONDS and
joined into ONE playlist segment on ONE continuous LSL stream, looping
until Ctrl+C (recordings must share the same channel layout and
sampling rate — a single stream describes every sample it carries).

Usage (from the project root)::

    python examples/stream_recording.py
    python examples/stream_recording.py --minutes 30
    python examples/stream_recording.py --minutes 0 --speed 1.0
    python examples/stream_recording.py --start 0 --speed 2.0
    python examples/stream_recording.py --cycle            # 30 s each, forever
    python examples/stream_recording.py --cycle 10 --minutes 5
"""

from __future__ import annotations

import argparse
import math
import sys
import time

from _common import REFERENCE_RECORDING  # noqa: E402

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

DEFAULT_RECORDING = REFERENCE_RECORDING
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
        help=f"recording name without extension (default: {DEFAULT_RECORDING}); "
        "ignored with --cycle.",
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
        default=None,
        help="how long the stream should stay up; the segment is tiled to "
        f"reach it. 0 replays the segment exactly once. Default "
        f"{DEFAULT_MINUTES:g} for a single recording, forever with --cycle.",
    )
    parser.add_argument(
        "--cycle",
        type=float,
        nargs="?",
        const=30.0,
        default=None,
        metavar="SECONDS",
        help="playlist mode: publish every discovered recording in turn on "
        "ONE continuous LSL stream (SECONDS each, default 30), repeating "
        "until Ctrl+C; add --minutes to bound the total runtime instead.",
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


def tile_segment(base: CommonEEG, minutes: float) -> tuple[CommonEEG, int]:
    """Tile ``base`` to ``minutes`` of wall-clock data; 1 pass = no copy."""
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
    return tile_segment(base, minutes)


def build_cycle_playlist(
    seconds_per_recording: float,
    start_sample: int,
) -> tuple[CommonEEG, list[tuple[str, int, int]]]:
    """Slice every recording to ``seconds_per_recording`` and join them.

    Returns the concatenated segment (one pass) and
    ``[(name, start, stop)]`` sample boundaries inside that pass, for the
    progress display. All recordings must share channel layout and
    sampling rate: one LSL stream describes every sample it carries.
    """
    recordings = sorted(discover_recordings(), key=lambda r: r.name.lower())
    if not recordings:
        raise SystemExit(
            "no recordings found in the recordings directory "
            "(set BRAIN_SLORETA_RECORDINGS_DIR)."
        )

    blocks: list[np.ndarray] = []
    bounds: list[tuple[str, int, int]] = []
    anchor: CommonEEG | None = None
    cursor = 0
    for info in recordings:
        raw = load_recording(info.vhdr_path)
        whole = recording_to_commoneeg(raw, source_name=info.name)
        if start_sample >= whole.n_times:
            print(
                f"note: skipping {info.name} (--start {start_sample} is outside "
                f"its {whole.n_times} samples)."
            )
            continue
        if anchor is None:
            anchor = whole
        else:
            same_layout = (
                tuple(whole.ch_names) == tuple(anchor.ch_names)
                and tuple(whole.ch_types) == tuple(anchor.ch_types)
                and whole.sfreq == anchor.sfreq
            )
            if not same_layout:
                raise SystemExit(
                    "recordings do not share one channel layout / sampling "
                    "rate; a single LSL stream cannot switch between them:\n"
                    f"  first : {len(anchor.ch_names)} ch @ {anchor.sfreq:g} Hz\n"
                    f"  {info.name}: {len(whole.ch_names)} ch @ "
                    f"{whole.sfreq:g} Hz"
                )
        take = whole.n_times - start_sample
        want = int(round(seconds_per_recording * whole.sfreq))
        if take > want:
            take = want
        else:
            print(
                f"note: {info.name} has only {take / whole.sfreq:.1f} s after "
                f"--start; using its full tail (wanted {seconds_per_recording:g} s)."
            )
        block = np.asarray(slice_commoneeg(whole, start_sample, take).data)
        blocks.append(block)
        bounds.append((info.name, cursor, cursor + take))
        cursor += take

    if not blocks:
        raise SystemExit("no recording produced a block for the playlist.")
    assert anchor is not None
    segment = CommonEEG(
        data=np.concatenate(blocks, axis=1),
        timestamps=np.arange(cursor, dtype=float) / anchor.sfreq,
        sfreq=anchor.sfreq,
        ch_names=anchor.ch_names,
        ch_types=anchor.ch_types,
        montage=anchor.montage,
        coordinate_frame=anchor.coordinate_frame,
        reference=anchor.reference,
        bads=anchor.bads,
        device_metadata=dict(anchor.device_metadata),
    )
    return segment, bounds


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    setup_logging()

    if args.speed < 0:
        raise SystemExit(f"--speed must be >= 0, got {args.speed}.")
    if args.chunk < 1:
        raise SystemExit(f"--chunk must be >= 1, got {args.chunk}.")
    if args.start < 0:
        raise SystemExit(f"--start must be >= 0, got {args.start}.")

    cycle_mode = args.cycle is not None
    if cycle_mode and args.cycle <= 0:
        raise SystemExit(f"--cycle must be > 0 seconds, got {args.cycle}.")
    minutes = args.minutes
    if minutes is None:
        minutes = 0.0 if cycle_mode else DEFAULT_MINUTES
    if minutes < 0:
        raise SystemExit(f"--minutes must be >= 0, got {minutes}.")

    bounds: list[tuple[str, int, int]] = []
    loop_forever = False
    if cycle_mode:
        segment, bounds = build_cycle_playlist(args.cycle, args.start)
        cycle_n = segment.n_times
        loop_forever = minutes == 0
        passes = 1
        if not loop_forever:
            segment, passes = tile_segment(segment, minutes)
        source_id = args.source_id or "brainvision-replay:cycle"
        per_pass = " | ".join(
            f"{name} {(stop - start) / segment.sfreq:g}s"
            for name, start, stop in bounds
        )
        mode = (
            f"looping forever ({len(bounds)} recordings per pass)"
            if loop_forever
            else f"{passes} pass(es) tiled to {minutes:g} min"
        )
        print(
            f"playlist    : {per_pass}\n"
            f"cycle       : {cycle_n / segment.sfreq:.1f} s per pass, {mode}\n"
            f"segment     : {segment.n_channels} ch @ {segment.sfreq:g} Hz, "
            f"start={args.start}\n"
            f"stream      : name={args.stream_name!r} source_id={source_id!r}",
            flush=True,
        )
    else:
        segment, passes = build_segment(args.recording, args.start, minutes)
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
            loop=loop_forever,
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
                if bounds:
                    in_pass = stats.samples_sent % cycle_n
                    pass_no = stats.samples_sent // cycle_n + 1
                    current = next(
                        (nm for nm, a, b in bounds if a <= in_pass < b), "?"
                    )
                    print(
                        f"[pass {pass_no}] now playing {current} | "
                        f"sent {stats.samples_sent} samples "
                        f"({stats.samples_sent / segment.sfreq:.0f} s of data)",
                        flush=True,
                    )
                else:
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
            if loop_forever:
                print(
                    f"closed      : {stats.samples_sent} samples pushed over "
                    f"{time.perf_counter() - started:.1f} s "
                    f"(loop, monotonic={stats.timestamps_monotonic})",
                    flush=True,
                )
            else:
                print(
                    f"closed      : {stats.samples_sent}/{stats.samples_total} samples "
                    f"over {time.perf_counter() - started:.1f} s "
                    f"(monotonic={stats.timestamps_monotonic})",
                    flush=True,
                )
    return 0


if __name__ == "__main__":
    sys.exit(main())
