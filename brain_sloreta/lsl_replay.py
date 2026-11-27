"""Phase 7: LSL replay transport for recorded EEG (transport only).

Architecture (master spec):

    Recorded EEG → BrainVision reader → LSL Replay Outlet
                → LSL Receiver → CommonEEG → scientific pipeline

LSL is a transport mechanism, not part of the scientific sLORETA engine.
This module never performs source-localization calculations; the
:class:`~brain_sloreta.eeg.CommonEEG` boundary remains the interface
between acquisition/transport and scientific processing.

LSL stream metadata convention (``brain_sloreta.lsl/v1``)
----------------------------------------------------------
Standard LSL fields carry: stream ``name``, ``type`` (``"EEG"``),
``source_id``, nominal sampling frequency, channel count, channel
labels/types/units.

Everything LSL cannot express natively is carried as a single JSON
document under ``desc/metadata_json``::

    {
      "convention": "brain_sloreta.lsl/v1",
      "reference": str,             # CommonEEG reference description
      "coordinate_frame": str,      # CommonEEG coordinate frame
      "bads": [str, ...],           # bad channel names
      "device_metadata": {...},     # transport/device metadata (verbatim)
      "montage": null | {           # electrode positions, if known
        "coord_frame": str,
        "ch_pos": {name: [x, y, z]},
        "nasion": [x, y, z], "lpa": [x, y, z], "rpa": [x, y, z]
      }
    }

The convention is simple and deterministic: one JSON document, no plugin
framework. Samples are transported as ``float32`` (the standard LSL
EEG format); any floating-point representation difference is measured
and documented by the round-trip tests, never hidden.

Generic (third-party hardware) LSL streams
------------------------------------------
Streams published by acquisition software other than this project's
replay outlet do not carry ``metadata_json``. They are accepted as
*generic* streams: the missing metadata falls back to safe defaults
(no montage, ``reference="unknown"``, no bads) and electrode geometry
is taken from the configured standard montage at connect time. When
``metadata_json`` **is** present, its convention must match exactly —
a wrong convention or a non-object document is still rejected.
Channel labels are required in either case: geometry is never guessed.
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import pylsl
from numpy.typing import NDArray

from brain_sloreta.device import SFREQ_TOLERANCE
from brain_sloreta.eeg import CommonEEG
from brain_sloreta.logging_setup import get_logger

logger = get_logger("lsl_replay")

#: Metadata convention identifier (see module docstring).
METADATA_CONVENTION: str = "brain_sloreta.lsl/v1"

#: Default LSL stream name for recorded-EEG replay.
DEFAULT_STREAM_NAME: str = "BrainVision-EEG-Replay"

#: Default LSL stream type.
DEFAULT_STREAM_TYPE: str = "EEG"

#: Default source identifier prefix; the recording name is appended.
DEFAULT_SOURCE_PREFIX: str = "brainvision-replay"

#: Outlet buffer size (generous; the receiver pulls concurrently).
MAX_BUFFERED: int = 8192

#: Default number of samples per push_chunk call.
DEFAULT_CHUNK_SIZE: int = 64

#: Timeout for stream discovery / connection (seconds).
DEFAULT_TIMEOUT: float = 10.0


class LSLError(RuntimeError):
    """Raised when LSL transport or its validation fails."""


# ---------------------------------------------------------------------------
# Stream metadata
# ---------------------------------------------------------------------------


def _montage_to_jsonable(montage: Any) -> dict[str, Any] | None:
    """Serialize a dig montage to the metadata convention (or None)."""
    if montage is None:
        return None
    positions = montage.get_positions()
    ch_pos = {
        str(name): [float(v) for v in np.asarray(pos, dtype=float).ravel()]
        for name, pos in positions["ch_pos"].items()
    }

    def _fid(key: str) -> list[float] | None:
        value = positions.get(key)
        return None if value is None else [float(v) for v in np.asarray(value).ravel()]

    return {
        "coord_frame": str(positions["coord_frame"]),
        "ch_pos": ch_pos,
        "nasion": _fid("nasion"),
        "lpa": _fid("lpa"),
        "rpa": _fid("rpa"),
    }


def _montage_from_jsonable(payload: dict[str, Any] | None) -> Any:
    """Rebuild a dig montage from the metadata convention (or None)."""
    if not payload:
        return None
    import mne

    fiducials = {k: payload.get(k) for k in ("nasion", "lpa", "rpa")}
    if any(fiducials.values()) is None or any(v is None for v in fiducials.values()):
        return None
    return mne.channels.make_dig_montage(
        ch_pos={
            str(name): np.asarray(pos, dtype=float)
            for name, pos in payload["ch_pos"].items()
        },
        nasion=np.asarray(fiducials["nasion"], dtype=float),
        lpa=np.asarray(fiducials["lpa"], dtype=float),
        rpa=np.asarray(fiducials["rpa"], dtype=float),
        coord_frame=str(payload.get("coord_frame", "head")),
    )


def build_stream_info(
    eeg: CommonEEG,
    stream_name: str = DEFAULT_STREAM_NAME,
    stream_type: str = DEFAULT_STREAM_TYPE,
    source_id: str | None = None,
) -> pylsl.StreamInfo:
    """Build the LSL StreamInfo for one CommonEEG (metadata convention)."""
    if source_id is None:
        source_name = str(eeg.device_metadata.get("source_name", "recording"))
        source_id = f"{DEFAULT_SOURCE_PREFIX}:{source_name}"

    info = pylsl.StreamInfo(
        name=stream_name,
        type=stream_type,
        channel_count=eeg.n_channels,
        nominal_srate=float(eeg.sfreq),
        channel_format="float32",
        source_id=source_id,
    )
    info.set_channel_labels(list(eeg.ch_names))
    info.set_channel_types(list(eeg.ch_types))
    info.set_channel_units(["V"] * eeg.n_channels)

    metadata = {
        "convention": METADATA_CONVENTION,
        "reference": eeg.reference,
        "coordinate_frame": eeg.coordinate_frame,
        "bads": list(eeg.bads),
        "device_metadata": dict(eeg.device_metadata),
        "montage": _montage_to_jsonable(eeg.montage),
    }
    info.desc().append_child_value("metadata_json", json.dumps(metadata))
    return info


# ---------------------------------------------------------------------------
# Replay outlet
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ReplayStats:
    """Measured behavior of one completed (or stopped) replay."""

    configured_srate: float
    samples_total: int
    samples_sent: int
    duration_seconds: float
    effective_rate_hz: float
    timestamps_monotonic: bool
    finished: bool


class ReplayOutlet:
    """Replays one recorded CommonEEG segment through an LSL outlet.

    Parameters
    ----------
    eeg
        The recorded segment to replay (samples are never altered).
    stream_name / stream_type / source_id
        LSL stream identifiers (configurable).
    speed
        ``1.0`` replays at the nominal recording cadence (realtime-like);
        ``2.0`` at double speed; ``0`` pushes as fast as possible
        (accelerated test mode).
    chunk_size
        Number of samples per ``push_chunk`` call.
    loop
        Repeat the segment forever on one continuous LSL timeline instead
        of finishing after one pass (timestamps stay strictly increasing
        across pass boundaries; the stream is never recreated, so inlet
        connections held by a GUI survive the wrap-around). Stop with
        :meth:`stop`.

    Lifecycle: ``start()`` → running → ``wait()``/``stop()`` →
    ``close()`` (removes the LSL stream; no orphaned streams remain).
    """

    def __init__(
        self,
        eeg: CommonEEG,
        stream_name: str = DEFAULT_STREAM_NAME,
        stream_type: str = DEFAULT_STREAM_TYPE,
        source_id: str | None = None,
        speed: float = 1.0,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        loop: bool = False,
    ) -> None:
        if speed < 0:
            raise LSLError(f"speed must be >= 0, got {speed}.")
        if chunk_size < 1:
            raise LSLError(f"chunk_size must be >= 1, got {chunk_size}.")
        self._eeg = eeg
        self._speed = float(speed)
        self._chunk_size = int(chunk_size)
        self._loop = bool(loop)
        # CommonEEG.data is (n_channels, n_times); LSL is time-major.
        self._data = np.asarray(eeg.data, dtype=np.float64).T
        self._info = build_stream_info(
            eeg, stream_name=stream_name, stream_type=stream_type,
            source_id=source_id,
        )
        self._source_id = str(self._info.source_id())
        self._srate = float(eeg.sfreq)
        self._n = int(eeg.n_times)

        self._outlet: pylsl.StreamOutlet | None = pylsl.StreamOutlet(
            self._info, chunk_size=0, max_buffered=max(MAX_BUFFERED, self._n + 16)
        )
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._samples_sent = 0
        self._timestamps_ok = True
        self._error: BaseException | None = None
        self._warmed_up = False
        self._started_at: float | None = None
        self._finished_at: float | None = None
        self._closed = False

    @property
    def source_id(self) -> str:
        return self._source_id

    @property
    def stream_name(self) -> str:
        return str(self._info.name())

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def is_closed(self) -> bool:
        return self._closed

    def start(self) -> None:
        """Create the pushing thread (stream is visible from construction)."""
        if self._closed:
            raise LSLError("replay outlet is closed.")
        if self._thread is not None:
            raise LSLError("replay already started.")
        if not self._warmed_up:
            raise LSLError(
                "call perform_handshake() before start(): pushing real samples "
                "before the data path is confirmed open loses the first samples."
            )
        self._stop_event.clear()
        self._started_at = time.perf_counter()
        self._thread = threading.Thread(
            target=self._run, name=f"lsl-replay-{self._source_id}", daemon=True
        )
        self._thread.start()
        logger.info(
            "Replay started: %s (%d samples @ %.1f Hz, speed=%g, chunk=%d).",
            self._source_id, self._n, self._srate, self._speed, self._chunk_size,
        )

    def warmup(self) -> None:
        """Push one warmup sample (part of the connect handshake).

        ``open_stream()`` can return before the underlying data socket is
        ready; samples pushed in that window are silently lost (observed as
        0..N missing samples at the receiver). The handshake
        (:func:`perform_handshake`) retries this push until one sample is
        observed on the receiver, proving the data path is open before the
        timed replay starts. Must be called after the receiver connected
        and before ``start()``.
        """
        if self._closed:
            raise LSLError("replay outlet is closed.")
        if self._thread is not None:
            raise LSLError("warmup must happen before start().")
        assert self._outlet is not None
        block = np.ascontiguousarray(self._data[0:1], dtype=np.float32)
        self._outlet.push_chunk(block, timestamp=[pylsl.local_clock()])
        logger.debug("Replay warmup sample pushed: %s", self._source_id)

    def _run(self) -> None:
        try:
            self._run_chunks()
        except BaseException as exc:  # surfaced by wait()/stats consumers
            self._error = exc
            logger.error("Replay thread failed: %s", exc)

    def _run_chunks(self) -> None:
        assert self._outlet is not None
        n = self._n
        cs = self._chunk_size
        srate = self._srate
        t0 = pylsl.local_clock()
        chunk_duration = cs / srate
        deadline = time.perf_counter()
        previous_last_ts = -np.inf
        passes = 0

        running = True
        while running:
            for start in range(0, n, cs):
                if self._stop_event.is_set():
                    running = False
                    break
                stop = min(start + cs, n)
                block = np.ascontiguousarray(self._data[start:stop], dtype=np.float32)
                # Explicit nominal-cadence timestamps: monotonic in every
                # mode. The absolute sample index (pass * n + start) keeps
                # one virtual clock across loop pass boundaries, so wrap-
                # around never moves a timestamp backwards. pylsl accepts a
                # per-sample list via the `timestamp` argument.
                abs_start = passes * n + start
                timestamps = (
                    t0 + np.arange(abs_start, abs_start + (stop - start)) / srate
                ).tolist()
                if timestamps[0] <= previous_last_ts:
                    self._timestamps_ok = False
                previous_last_ts = timestamps[-1]
                self._outlet.push_chunk(block, timestamp=timestamps)
                self._samples_sent = abs_start + (stop - start)

                if self._speed > 0:
                    deadline += chunk_duration / self._speed
                    remaining = deadline - time.perf_counter()
                    if remaining > 0:
                        time.sleep(remaining)

            if running and self._loop:
                passes += 1
                continue
            break

        self._finished_at = time.perf_counter()
        if self._loop:
            logger.info(
                "Replay loop stopped: %d samples sent (%d full pass(es)).",
                self._samples_sent,
                passes,
            )
        elif self._samples_sent == n:
            logger.info("Replay finished: all %d samples sent.", n)
        else:
            logger.warning(
                "Replay stopped early: %d/%d samples sent.",
                self._samples_sent, n,
            )

    def wait(self, timeout: float | None = None) -> bool:
        """Join the pushing thread; True when it ended within timeout."""
        if self._thread is None:
            return True
        self._thread.join(timeout=timeout)
        ended = not self._thread.is_alive()
        if ended and self._error is not None:
            raise LSLError(f"replay thread failed: {self._error}") from self._error
        return ended

    def stop(self) -> None:
        """Request a clean stop of the pushing thread."""
        self._stop_event.set()

    @property
    def stats(self) -> ReplayStats:
        """Measured replay statistics (valid after the thread ends)."""
        duration = 0.0
        if self._started_at is not None:
            end = self._finished_at if self._finished_at is not None else (
                time.perf_counter() if self.is_running else self._started_at
            )
            duration = max(end - self._started_at, 0.0)
        rate = (self._samples_sent / duration) if duration > 0 else 0.0
        return ReplayStats(
            configured_srate=self._srate,
            samples_total=self._n,
            samples_sent=self._samples_sent,
            duration_seconds=duration,
            effective_rate_hz=rate,
            timestamps_monotonic=self._timestamps_ok,
            # A looping outlet never "finishes"; samples_sent then counts
            # across passes while samples_total is the per-pass length.
            finished=not self._loop and self._samples_sent == self._n,
        )

    def close(self) -> None:
        """Stop, join and remove the LSL stream (idempotent)."""
        if self._closed:
            return
        self.stop()
        try:
            self.wait(timeout=DEFAULT_TIMEOUT)
        except LSLError as exc:
            logger.warning("Replay thread error at close: %s", exc)
        self._outlet = None  # dropping the last reference removes the stream
        self._closed = True
        logger.info("Replay closed: %s", self._source_id)

    def __enter__(self) -> "ReplayOutlet":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


# ---------------------------------------------------------------------------
# Discovery + receiver
# ---------------------------------------------------------------------------


def resolve_replay_stream(
    source_id: str | None = None,
    stream_name: str | None = None,
    timeout: float = DEFAULT_TIMEOUT,
) -> pylsl.StreamInfo:
    """Discover one replay stream deterministically.

    Prefers resolution by ``source_id`` (unique per recording); falls back
    to ``stream_name`` when no source_id is given. Raises :class:`LSLError`
    when nothing matching appears within ``timeout`` seconds.
    """
    if source_id is not None:
        prop, value = "source_id", source_id
    elif stream_name is not None:
        prop, value = "name", stream_name
    else:
        raise LSLError("need source_id or stream_name to resolve a stream.")

    deadline = time.perf_counter() + timeout
    while True:
        remaining = deadline - time.perf_counter()
        if remaining <= 0:
            raise LSLError(
                f"no LSL stream with {prop}={value!r} found within {timeout:g}s."
            )
        found = pylsl.resolve_byprop(prop, value, minimum=1, timeout=remaining)
        if not found:
            continue
        info = found[0]
        if source_id is not None and stream_name is not None:
            if str(info.name()) != stream_name:
                continue
        return info


@dataclass(frozen=True)
class ReceiveStats:
    """Measured behavior of one receive session."""

    samples_expected: int
    samples_received: int
    duration_seconds: float
    effective_rate_hz: float
    timestamps_monotonic: bool


class LSLReceiver:
    """Minimal LSL receiver: connect → receive → CommonEEG → cleanup.

    Performs transport validation only (dimensions, finiteness,
    timestamp monotonicity, sampling frequency within tolerance).
    Never performs scientific computation.
    """

    def __init__(self, stream_info: pylsl.StreamInfo, max_buflen: int = 360) -> None:
        # Discovery-time info (with transport contact fields): kept
        # because a StreamInfo fetched from a connected inlet cannot
        # open additional inlets (verified: open_stream times out).
        self._resolved_info = stream_info
        # Post-connect full metadata (channel labels/desc): validation.
        self._info = stream_info
        self._inlet: pylsl.StreamInlet | None = None
        self._max_buflen = max_buflen
        self._samples_received = 0
        self._timestamps_ok = True

    @property
    def stream_info(self) -> pylsl.StreamInfo:
        return self._info

    @property
    def source_id(self) -> str:
        return str(self._info.source_id())

    @property
    def is_connected(self) -> bool:
        return self._inlet is not None

    def connect(self, timeout: float = DEFAULT_TIMEOUT) -> None:
        """Open the stream connection (required before pulling).

        After connecting, the full stream metadata (channel labels/types/
        units and the ``desc`` tree) is fetched from the inlet: the copy
        returned by stream discovery on the network carries an empty
        ``desc`` (verified with pylsl 1.18 on Windows).
        """
        if self._inlet is not None:
            raise LSLError("receiver already connected.")
        inlet = pylsl.StreamInlet(self._info, max_buflen=self._max_buflen)
        try:
            inlet.open_stream(timeout=timeout)
        except Exception as exc:
            raise LSLError(f"failed to open LSL stream: {exc}") from exc
        self._inlet = inlet
        try:
            self._info = inlet.info(timeout=timeout)
        except Exception as exc:
            raise LSLError(
                f"connected but failed to fetch full stream metadata: {exc}"
            ) from exc
        logger.info("Receiver connected: %s", self.source_id)

    def receive_warmup(self, timeout: float = DEFAULT_TIMEOUT) -> None:
        """Pull until one warmup sample arrives (discarded).

        Raises :class:`LSLError` on timeout. Used by
        :func:`perform_handshake` to prove the data path is open.
        """
        if self._inlet is None:
            raise LSLError("receiver is not connected.")
        deadline = time.perf_counter() + timeout
        while time.perf_counter() < deadline:
            chunk, _ = self._inlet.pull_chunk(timeout=0.5, max_samples=8)
            if chunk:
                logger.debug(
                    "Receiver warmup observed (%d samples): %s",
                    len(chunk), self.source_id,
                )
                return
        raise LSLError(
            f"warmup sample not received within {timeout:g}s from "
            f"{self.source_id}."
        )

    def drain(self, quiet_time: float = 0.2) -> int:
        """Pull until the inlet is quiet; returns samples discarded.

        Consumes warmup leftovers (or any other unexpected samples) so the
        next :meth:`receive` starts from a clean buffer.
        """
        if self._inlet is None:
            raise LSLError("receiver is not connected.")
        discarded = 0
        while True:
            chunk, _ = self._inlet.pull_chunk(
                timeout=quiet_time, max_samples=4096
            )
            if not chunk:
                return discarded
            discarded += len(chunk)
            logger.debug("Receiver drained %d unexpected samples.", discarded)

    def receive(self, n_samples: int, timeout: float = DEFAULT_TIMEOUT) -> tuple[
        NDArray[np.float64], NDArray[np.float64]
    ]:
        """Pull exactly ``n_samples`` samples: returns (data, timestamps).

        ``data`` has shape ``(n_samples, n_channels)`` in stream order;
        timestamps are the LSL timestamps of those samples. Raises
        :class:`LSLError` when the stream ends or times out early, or
        when timestamps are not strictly increasing.
        """
        if self._inlet is None:
            raise LSLError("receiver is not connected.")
        if n_samples < 1:
            raise LSLError(f"n_samples must be >= 1, got {n_samples}.")

        n_ch = int(self._info.channel_count())
        samples: list[list[float]] = []
        timestamps: list[float] = []
        deadline = time.perf_counter() + timeout
        last_ts = -np.inf

        while len(samples) < n_samples:
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                break
            want = n_samples - len(samples)
            chunk, ts = self._inlet.pull_chunk(
                timeout=min(remaining, 1.0), max_samples=max(want, 64)
            )
            if not chunk:
                continue
            for value, stamp in zip(chunk, ts):
                if stamp <= last_ts:
                    self._timestamps_ok = False
                last_ts = stamp
                samples.append(value)
                timestamps.append(stamp)
            self._samples_received += len(chunk)

        if len(samples) < n_samples:
            raise LSLError(
                f"timed out after {timeout:g}s: received {len(samples)}/{n_samples} "
                f"samples from {self.source_id}."
            )

        data = np.asarray(samples[:n_samples], dtype=np.float64)
        stamps = np.asarray(timestamps[:n_samples], dtype=np.float64)
        if data.shape != (n_samples, n_ch):
            raise LSLError(
                f"received shape {data.shape}, expected {(n_samples, n_ch)}."
            )
        if not self._timestamps_ok or not np.all(np.diff(stamps) > 0):
            raise LSLError("received timestamps are not strictly increasing.")
        return data, stamps

    def pull_available(
        self, max_samples: int = 4096, timeout: float = 0.0
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Pull up to ``max_samples`` samples that are currently available.

        Unlike :meth:`receive` — which waits for *exactly* ``n_samples``
        and discards any surplus pulled along the way — this method is
        non-lossy: everything pulled within ``timeout`` seconds is
        returned (``0 <= n <= max_samples``), or empty arrays when no
        sample arrives. It exists for incremental streaming consumers
        (the Phase 8 real-time engine), which must append every sample
        to a rolling buffer without gaps.

        Returns
        -------
        (data, timestamps)
            ``data`` shaped ``(n, n_channels)`` in stream order;
            empty arrays when nothing arrived.
        """
        if self._inlet is None:
            raise LSLError("receiver is not connected.")
        if max_samples < 1:
            raise LSLError(f"max_samples must be >= 1, got {max_samples}.")
        n_ch = int(self._info.channel_count())
        chunk, ts = self._inlet.pull_chunk(timeout=timeout, max_samples=max_samples)
        if not chunk:
            return (
                np.empty((0, n_ch), dtype=np.float64),
                np.empty((0,), dtype=np.float64),
            )
        data = np.asarray(chunk, dtype=np.float64)
        stamps = np.asarray(ts, dtype=np.float64)
        if data.shape != (len(chunk), n_ch):
            raise LSLError(
                f"received shape {data.shape}, expected {(len(chunk), n_ch)}."
            )
        if stamps.shape[0] != data.shape[0]:
            raise LSLError(
                f"{data.shape[0]} samples but {stamps.shape[0]} timestamps."
            )
        if not np.all(np.diff(stamps) > 0):
            self._timestamps_ok = False
            raise LSLError("received timestamps are not strictly increasing.")
        self._samples_received += int(data.shape[0])
        return data, stamps

    @property
    def stats(self) -> ReceiveStats:
        """Measured receive statistics for the last ``receive()`` call."""
        return ReceiveStats(
            samples_expected=0,
            samples_received=self._samples_received,
            duration_seconds=0.0,
            effective_rate_hz=0.0,
            timestamps_monotonic=self._timestamps_ok,
        )

    def to_common_eeg(
        self,
        data: NDArray[np.floating],
        timestamps: NDArray[np.floating],
    ) -> CommonEEG:
        """Reconstruct a validated CommonEEG from received samples.

        Validates dimensions, finiteness, timestamp monotonicity and the
        effective sampling frequency against the stream's nominal rate
        (tolerance: :data:`brain_sloreta.device.SFREQ_TOLERANCE`).

        Streams with no ``metadata_json`` (third-party hardware LSL
        outlets) are accepted with generic defaults: no montage, unknown
        reference, empty bads — geometry then comes from the configured
        standard montage in the Device Analyzer. A present ``metadata_json``
        must carry the exact :data:`METADATA_CONVENTION`.
        """
        info = self._info
        n_ch = int(info.channel_count())
        nominal = float(info.nominal_srate())
        data = np.asarray(data, dtype=float)
        timestamps = np.asarray(timestamps, dtype=float).ravel()

        if data.ndim != 2 or data.shape[1] != n_ch:
            raise LSLError(
                f"expected data shaped (n_times, {n_ch}), got {data.shape}."
            )
        if timestamps.shape[0] != data.shape[0]:
            raise LSLError(
                f"{data.shape[0]} samples but {timestamps.shape[0]} timestamps."
            )
        if data.shape[0] < 2:
            raise LSLError("need at least 2 samples to validate timestamps.")
        if not np.isfinite(data).all():
            raise LSLError("received data contains non-finite values.")
        if not np.all(np.diff(timestamps) > 0):
            raise LSLError("received timestamps are not strictly increasing.")
        if not np.isfinite(nominal) or nominal <= 0:
            raise LSLError(f"stream nominal srate invalid: {nominal}.")
        dt = np.diff(timestamps)
        actual_srate = 1.0 / float(np.median(dt))
        rel = abs(actual_srate - nominal) / nominal
        if rel > SFREQ_TOLERANCE:
            raise LSLError(
                f"effective sampling rate {actual_srate:.4g} Hz deviates from "
                f"nominal {nominal:.4g} Hz by {rel:.1%} "
                f"(tolerance {SFREQ_TOLERANCE:.0%})."
            )

        raw_meta = info.desc().child_value("metadata_json")
        metadata: dict[str, Any] = {}
        if raw_meta:
            try:
                parsed = json.loads(raw_meta)
            except json.JSONDecodeError as exc:
                raise LSLError(f"stream metadata_json is invalid: {exc}") from exc
            if not isinstance(parsed, dict):
                raise LSLError(
                    "stream metadata_json must be a JSON object, got "
                    f"{type(parsed).__name__}."
                )
            metadata = parsed
            convention = metadata.get("convention")
            if convention != METADATA_CONVENTION:
                raise LSLError(
                    f"unsupported metadata convention {convention!r} "
                    f"(expected {METADATA_CONVENTION!r})."
                )
        else:
            logger.info(
                "stream %r carries no metadata_json; treating it as a "
                "generic LSL stream (montage from the configured standard "
                "montage, reference unknown).",
                str(info.source_id() or info.name()),
            )

        labels = list(info.get_channel_labels() or [])
        types = list(info.get_channel_types() or [])
        units = list(info.get_channel_units() or [])
        if len(labels) != n_ch:
            raise LSLError(
                f"stream advertises {len(labels)} channel labels for {n_ch} channels."
            )
        if not types:
            types = ["eeg"] * n_ch
        if len(types) != n_ch:
            raise LSLError(
                f"stream advertises {len(types)} channel types for {n_ch} channels."
            )

        eeg = CommonEEG(
            data=data.T,  # (n_channels, n_times), stream channel order
            timestamps=timestamps,
            sfreq=nominal,
            ch_names=tuple(labels),
            ch_types=tuple(types),
            montage=_montage_from_jsonable(metadata.get("montage")),
            coordinate_frame=str(metadata.get("coordinate_frame", "unknown")),
            reference=str(metadata.get("reference", "unknown")),
            bads=tuple(metadata.get("bads", ())),
            device_metadata=dict(metadata.get("device_metadata", {})),
        )
        if units and units[0] not in ("V", ""):
            logger.warning(
                "stream units are %r; CommonEEG expects volts (MNE convention).",
                units[0],
            )
        return eeg

    def open_display_inlet(self, timeout: float = DEFAULT_TIMEOUT) -> DisplayInlet:
        """Open a second, GUI-owned inlet on this stream (display path).

        LSL duplicates samples per inlet, so the display can pull at the
        GUI tick cadence without ever stealing samples from the science
        inlet the engine worker owns. Requires a connected receiver
        (full metadata). The returned inlet must be pulled and closed
        from the GUI thread only — pylsl inlets are not thread-safe.
        """
        if self._inlet is None:
            raise LSLError("receiver is not connected.")
        inlet = DisplayInlet(
            self._resolved_info, self, max_buflen=self._max_buflen
        )
        inlet.open(timeout=timeout)
        return inlet

    def close(self) -> None:
        """Drop the inlet connection (idempotent)."""
        self._inlet = None
        logger.info("Receiver closed: %s", self.source_id)

    def __enter__(self) -> "LSLReceiver":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class DisplayInlet:
    """Display-only second consumer of an LSL stream (GUI thread).

    LSL gives every inlet its own copy of the samples, so the GUI can
    pull at its own smooth cadence (~30 ms ticks) without stealing data
    from the science inlet owned by the engine worker — which under
    sLORETA load only completes pulls every few hundred milliseconds.
    Created, pulled and closed exclusively on the GUI thread; pylsl
    inlets must never be shared across threads.
    """

    def __init__(
        self,
        info: pylsl.StreamInfo,
        receiver: LSLReceiver,
        max_buflen: int = 360,
    ) -> None:
        # ``info`` must be the discovery-time StreamInfo (transport
        # contact fields); the receiver supplies the full metadata for
        # validation (``to_common_eeg``).
        self._receiver = receiver
        self._inlet = pylsl.StreamInlet(info, max_buflen=max_buflen)
        self._pend_data: list[NDArray[np.float64]] = []
        self._pend_stamps: list[NDArray[np.float64]] = []
        self._closed = False

    @property
    def closed(self) -> bool:
        return self._closed

    def open(self, timeout: float = DEFAULT_TIMEOUT) -> None:
        """Open the stream connection (required before pulling)."""
        if self._closed:
            raise LSLError("display inlet is closed.")
        try:
            self._inlet.open_stream(timeout=timeout)
        except Exception as exc:
            raise LSLError(f"failed to open display LSL stream: {exc}") from exc

    def pull(self, timeout: float = 0.0) -> CommonEEG | None:
        """Pull available samples as a validated CommonEEG (None if empty).

        Display-grade: chunks shorter than 2 samples are accumulated
        until a CommonEEG can be formed, and a validation failure drops
        the chunk (logged, never raised) so transport noise cannot
        crash the GUI tick.
        """
        if self._closed:
            return None
        try:
            chunk, ts = self._inlet.pull_chunk(timeout=timeout, max_samples=4096)
        except Exception as exc:  # noqa: BLE001 - display path never raises
            logger.warning("Display inlet pull failed: %s", exc)
            return None
        if chunk:
            self._pend_data.append(np.asarray(chunk, dtype=np.float64))
            self._pend_stamps.append(np.asarray(ts, dtype=np.float64))
        if sum(a.shape[0] for a in self._pend_data) < 2:
            return None
        data = np.concatenate(self._pend_data, axis=0)
        stamps = np.concatenate(self._pend_stamps, axis=0)
        self._pend_data.clear()
        self._pend_stamps.clear()
        try:
            return self._receiver.to_common_eeg(data, stamps)
        except LSLError as exc:
            logger.debug("Display chunk dropped (validation): %s", exc)
            return None

    def close(self) -> None:
        """Close the inlet and drop pending samples (idempotent)."""
        if self._closed:
            return
        self._closed = True
        self._pend_data.clear()
        self._pend_stamps.clear()
        try:
            self._inlet.close_stream()
        except Exception:  # noqa: BLE001 - best effort
            pass


def perform_handshake(
    outlet: "ReplayOutlet",
    receiver: LSLReceiver,
    timeout: float = DEFAULT_TIMEOUT,
    attempt_interval: float = 0.25,
) -> int:
    """Confirm the outlet→inlet data path before the timed replay.

    ``StreamInlet.open_stream()`` can return before the underlying data
    socket is ready; samples pushed in that window are silently lost by
    liblsl (observed on Windows: 0..N missing samples depending on timing).
    The handshake therefore *retries* a one-sample warmup push until the
    receiver observes it, then drains any warmup leftovers so the real
    replay starts from a clean buffer. Returns the number of warmup
    attempts used. Marks the outlet as ready for ``start()``.
    """
    if outlet.is_closed:
        raise LSLError("replay outlet is closed.")
    if receiver.stream_info.source_id() != outlet.source_id:
        raise LSLError(
            f"receiver connected to {receiver.source_id!r} but outlet is "
            f"{outlet.source_id!r}."
        )
    deadline = time.perf_counter() + timeout
    attempts = 0
    while time.perf_counter() < deadline:
        attempts += 1
        outlet.warmup()
        try:
            receiver.receive_warmup(timeout=attempt_interval)
        except LSLError:
            continue
        receiver.drain(quiet_time=attempt_interval)
        outlet._warmed_up = True
        logger.info(
            "Handshake complete: %s (%d warmup attempts).",
            outlet.source_id, attempts,
        )
        return attempts
    raise LSLError(
        f"handshake failed for {outlet.source_id}: no warmup sample observed "
        f"within {timeout:g}s."
    )


# ---------------------------------------------------------------------------
# Round-trip comparison
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RoundTripReport:
    """Numerical comparison of original vs LSL-received CommonEEG."""

    max_abs_error: float
    mean_abs_error: float
    rms_error: float
    sample_count_difference: int
    channel_order_equal: bool
    timestamps_monotonic: bool
    effective_rate_hz: float

    @property
    def exact(self) -> bool:
        """True when every transported sample is bit-identical."""
        return self.max_abs_error == 0.0


def compare_roundtrip(
    original: CommonEEG,
    received: CommonEEG,
) -> RoundTripReport:
    """Compare the original recording segment against the LSL round trip."""
    if original.data.shape != received.data.shape:
        raise LSLError(
            f"shape mismatch: original {original.data.shape} vs "
            f"received {received.data.shape}."
        )
    diff = np.abs(original.data - received.data)
    dt = np.diff(received.timestamps)
    rate = 1.0 / float(np.median(dt)) if dt.size else 0.0
    return RoundTripReport(
        max_abs_error=float(diff.max()),
        mean_abs_error=float(diff.mean()),
        rms_error=float(np.sqrt(np.mean(diff**2))),
        sample_count_difference=received.n_times - original.n_times,
        channel_order_equal=original.ch_names == received.ch_names,
        timestamps_monotonic=bool(np.all(dt > 0)),
        effective_rate_hz=rate,
    )


def replay_and_receive(
    eeg: CommonEEG,
    stream_name: str = DEFAULT_STREAM_NAME,
    source_id: str | None = None,
    speed: float = 0.0,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    connect_timeout: float = DEFAULT_TIMEOUT,
    receive_timeout: float = DEFAULT_TIMEOUT,
) -> tuple[CommonEEG, ReplayStats, ReceiveStats]:
    """Convenience: replay one segment and receive it back (test helper).

    Creates the outlet, resolves and connects the receiver, replays at
    ``speed`` (0 = accelerated), receives exactly ``eeg.n_times`` samples,
    and closes everything (no orphaned streams).
    """
    outlet = ReplayOutlet(
        eeg,
        stream_name=stream_name,
        source_id=source_id,
        speed=speed,
        chunk_size=chunk_size,
    )
    try:
        info = resolve_replay_stream(
            source_id=outlet.source_id, stream_name=outlet.stream_name,
            timeout=connect_timeout,
        )
        receiver = LSLReceiver(info)
        receiver.connect(timeout=connect_timeout)
        try:
            # Deterministic handshake: prove the data path before the timed
            # replay (open_stream can return before the socket is ready).
            perform_handshake(outlet, receiver, timeout=connect_timeout)
            outlet.start()
            t_recv = time.perf_counter()
            data, stamps = receiver.receive(
                eeg.n_times, timeout=receive_timeout
            )
            recv_wall = time.perf_counter() - t_recv
            received = receiver.to_common_eeg(data, stamps)
            outlet.wait(timeout=receive_timeout)
            replay_stats = outlet.stats
            receive_stats = ReceiveStats(
                samples_expected=eeg.n_times,
                samples_received=int(data.shape[0]),
                duration_seconds=recv_wall,
                effective_rate_hz=(data.shape[0] / recv_wall) if recv_wall > 0 else 0.0,
                timestamps_monotonic=bool(np.all(np.diff(stamps) > 0)),
            )
        finally:
            receiver.close()
    finally:
        outlet.close()
    return received, replay_stats, receive_stats
