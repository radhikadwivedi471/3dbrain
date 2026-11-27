"""Phase 8: real-time rolling-window EEG source-localization engine.

Architecture (master spec):

    LSL stream → SampleSource → RollingBuffer (continuous EEG)
        → latest 2 s window (+ streaming filter context)
        → preprocess_window (validated Phase 5 function, unchanged)
        → SloretaEngine.estimate_window (prepared inverse, unchanged)
        → WindowResult (queue / callback)

Design rules
------------
* **Rolling window**: the scientific window is always the latest
  ``window_samples`` (1000 = 2 s @ 500 Hz). Successive windows advance
  by ``update_samples`` (125 = 250 ms → 87.5 % overlap)::

      window 1: samples   0– 999
      window 2: samples 125–1124
      window 3: samples 250–1249  …

  The schedule is **sample-driven**: a new window runs once at least
  125 new samples have arrived after the previous window's start.
  Windows are never restarted and the window is never shrunk to 250 ms.
* **Continuous context**: preprocessing never runs on an isolated
  250 ms chunk. Each window is filtered together with up to
  ``context_samples`` of *real* history before it (the FIR filter
  length of the configured 1–40 Hz bandpass; 1651 samples at the
  default config), and only then is the 1000-sample analysis slice
  taken. The validated :func:`brain_sloreta.sloreta.preprocess_window`
  is reused unchanged — this module only chooses a longer input
  segment so zero-phase filtering sees continuous temporal context
  instead of artificial 250 ms boundaries.
* **No model preparation in the loop**: the engine only *uses* a
  prepared :class:`~brain_sloreta.sloreta.SloretaEngine`. Anatomy, BEM,
  source space, forward model and inverse operator are built before
  ``start()`` and never touched by the loop.
* **Bounded memory**: samples live in a fixed-size ring buffer
  (``buffer_capacity``, default 16384 samples ≈ 32.8 s @ 500 Hz).
  Nothing grows without bound and no full-history copy happens per
  iteration — extraction copies only the needed window/segment.
* **Lifecycle**: ``DISCONNECTED → CONNECTED → BUFFERING → READY →
  PROCESSING → READY → … → STOPPING → STOPPED`` (see
  :class:`RealtimeState`). ``start()``/``stop()`` are repeatable;
  every start resets buffer, schedule, results and stats so no stale
  state leaks between runs; ``stop()`` joins the worker thread (no
  orphan threads).

Timing (per :class:`TimingBreakdown`): ``receive_s`` (source pulls
since the previous result), ``buffer_s`` (append + window extraction),
``preprocess_s``, ``sloreta_s``, ``total_scientific_s``
(preprocess + sLORETA) and ``end_to_end_s`` (wall time since the
previous result, or since ``start()`` for the first one). Consumers
compare these honestly against the 250 ms update interval (see
``validation/phase8_validation_log.txt``); the scientific algorithm is
never altered to improve timing.
"""

from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass, replace
from enum import Enum
from typing import Any, Callable, Protocol

import mne
import numpy as np
from numpy.typing import NDArray

from brain_sloreta.config import ScientificConfig, default_config
from brain_sloreta.device import SFREQ_TOLERANCE
from brain_sloreta.eeg import CommonEEG
from brain_sloreta.logging_setup import get_logger
from brain_sloreta.sloreta import (
    SloretaEngine,
    SloretaError,
    preprocess_window,
    summarize_sources,
)

logger = get_logger("realtime")

#: Default ring-buffer capacity in samples (≈ 32.8 s @ 500 Hz).
DEFAULT_BUFFER_CAPACITY: int = 16384

#: Default source-poll timeout in seconds (loop responsiveness).
DEFAULT_POLL_TIMEOUT: float = 0.05

#: Default capacity of the result queue (results are dropped oldest-first
#: if a consumer falls further behind than this). Each result can be a full
#: ``(8196, 1000)`` float64 source estimate (~65 MB); 4 slots bound the
#: worst-case backlog to ~260 MB on low-RAM machines.
DEFAULT_RESULT_QUEUE_SIZE: int = 4

#: Seconds without any forward progress (no incoming sample and no computed
#: window) before a running session is considered stalled (publisher
#: finished, the LSL stream ended, or the device went silent). Previously
#: the engine polled forever and the GUI just froze. Computed windows count
#: as progress so a backlog flood (e.g. a speed=0 stress run) is not
#: mistaken for a stall while it is being processed.
STREAM_STALL_SECONDS: float = 10.0


class RealtimeError(RuntimeError):
    """Raised for real-time engine lifecycle or stream-contract violations."""


class RealtimeState(str, Enum):
    """Lifecycle states of :class:`RealtimeEngine` (master spec order)."""

    DISCONNECTED = "disconnected"
    CONNECTED = "connected"
    BUFFERING = "buffering"
    READY = "ready"
    PROCESSING = "processing"
    STOPPING = "stopping"
    STOPPED = "stopped"


# ---------------------------------------------------------------------------
# Results / timing / stats
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TimingBreakdown:
    """Measured durations for one update (seconds).

    Attributes
    ----------
    receive_s
        Time spent pulling from the sample source since the previous
        result (includes waiting for new EEG to arrive).
    buffer_s
        Ring-buffer append + window extraction time.
    preprocess_s
        Streaming preprocessing of the window (+ context segment).
    sloreta_s
        sLORETA inverse application.
    total_scientific_s
        ``preprocess_s + sloreta_s`` — the scientific compute cost.
    end_to_end_s
        Wall time since the previous result (since ``start()`` for the
        first result): acquisition + scheduling + scientific compute.
    """

    receive_s: float
    buffer_s: float
    preprocess_s: float
    sloreta_s: float
    total_scientific_s: float
    end_to_end_s: float


@dataclass(frozen=True)
class WindowResult:
    """One source estimate produced by one rolling-window update.

    ``start_sample``/``end_sample`` are absolute sample indices in the
    stream received since ``start()`` (``end_sample`` exclusive), so
    successive results advance by exactly ``update_samples``.

    ``vertices`` carries the per-hemisphere source-space vertices that
    produced the estimate (verbatim from ``apply_inverse``), for exact
    vertex correspondence in later visualization phases.
    """

    sequence: int
    start_sample: int
    end_sample: int
    window_start_time: float
    window_end_time: float
    n_samples: int
    source_estimate: NDArray[np.floating] | None
    times: NDArray[np.floating] | None
    summary: dict[str, float] | None
    source_rr: NDArray[np.floating] | None
    timings: TimingBreakdown
    status: str = "ok"
    error: str | None = None
    vertices: tuple[NDArray[np.integer], ...] | None = None


@dataclass
class RealtimeStats:
    """Aggregate counters/timings across one engine run (read after stop)."""

    n_updates: int = 0
    n_errors: int = 0
    samples_received: int = 0
    windows_skipped: int = 0
    dropped_results: int = 0
    first_result_latency_s: float | None = None
    sum_total_scientific_s: float = 0.0
    max_total_scientific_s: float = 0.0

    @property
    def mean_total_scientific_s(self) -> float:
        return (
            self.sum_total_scientific_s / self.n_updates if self.n_updates else 0.0
        )

    def snapshot(self) -> "RealtimeStats":
        """Immutable copy of the current counters (safe to read cross-thread)."""
        return replace(self)


# ---------------------------------------------------------------------------
# Sample source protocol (+ LSL implementation)
# ---------------------------------------------------------------------------


class SampleSource(Protocol):
    """What the engine needs from an EEG sample provider.

    ``open``/``close`` are idempotent; ``pull`` blocks up to ``timeout``
    seconds and returns the next :class:`CommonEEG` chunk or ``None``
    when nothing arrived in time.
    """

    def open(self) -> None: ...

    def pull(self, timeout: float) -> CommonEEG | None: ...

    def close(self) -> None: ...


class LslStreamSource:
    """Adapts a connected :class:`~brain_sloreta.lsl_replay.LSLReceiver`
    to the :class:`SampleSource` protocol (Phase 7 transport, unchanged).

    Uses the non-lossy ``pull_available`` streaming pull and the
    receiver's validated :meth:`~brain_sloreta.lsl_replay.LSLReceiver.
    to_common_eeg` boundary, so every chunk carries the full
    ``brain_sloreta.lsl/v1`` metadata and passes the same transport
    validation as Phase 7. Chunks shorter than 2 samples are accumulated
    until a CommonEEG can be formed (``to_common_eeg`` needs ≥ 2
    timestamps to validate the rate).
    """

    def __init__(self, receiver: Any, max_chunk: int = 4096) -> None:
        self._receiver = receiver
        self._max_chunk = int(max_chunk)
        self._pend_data: list[NDArray[np.float64]] = []
        self._pend_stamps: list[NDArray[np.float64]] = []

    @property
    def receiver(self) -> Any:
        return self._receiver

    def open(self) -> None:
        if not self._receiver.is_connected:
            self._receiver.connect()

    def pull(self, timeout: float) -> CommonEEG | None:
        data, stamps = self._receiver.pull_available(
            max_samples=self._max_chunk, timeout=timeout
        )
        if data.shape[0] > 0:
            self._pend_data.append(data)
            self._pend_stamps.append(stamps)
        n_pending = sum(a.shape[0] for a in self._pend_data)
        if n_pending < 2:
            return None
        cat_data = np.concatenate(self._pend_data, axis=0)
        cat_stamps = np.concatenate(self._pend_stamps, axis=0)
        self._pend_data.clear()
        self._pend_stamps.clear()
        return self._receiver.to_common_eeg(cat_data, cat_stamps)

    def close(self) -> None:
        self._pend_data.clear()
        self._pend_stamps.clear()
        self._receiver.close()


# ---------------------------------------------------------------------------
# Rolling buffer
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StreamMetadata:
    """Frozen snapshot of the stream identity carried by the buffer."""

    ch_names: tuple[str, ...]
    ch_types: tuple[str, ...]
    sfreq: float
    reference: str
    coordinate_frame: str
    bads: tuple[str, ...]
    device_metadata: dict[str, Any]
    montage: Any | None


class RollingBuffer:
    """Bounded ring buffer of continuous multichannel EEG.

    Stores samples channel-major ``(n_channels, capacity)`` plus a
    parallel timestamp ring. The first appended :class:`CommonEEG` seeds
    the metadata (channel names/order, types, sampling rate, reference,
    coordinate frame, bads, device metadata, montage); later chunks must
    match that identity or :class:`RealtimeError` is raised. When the
    ring is full the oldest samples are overwritten (oldest retrievable
    index = ``oldest_index``). ``extract`` copies only the requested
    range — never the full history.
    """

    def __init__(self, capacity: int = DEFAULT_BUFFER_CAPACITY) -> None:
        if capacity < 1:
            raise RealtimeError(f"capacity must be >= 1, got {capacity}.")
        self._capacity = int(capacity)
        self._data: NDArray[np.float64] | None = None
        self._stamps: NDArray[np.float64] | None = None
        self._n_ch = 0
        self._total = 0
        self._seed: StreamMetadata | None = None

    @property
    def capacity(self) -> int:
        return self._capacity

    @property
    def total_samples(self) -> int:
        """Total samples appended since the last ``reset()``."""
        return self._total

    @property
    def oldest_index(self) -> int:
        """Absolute index of the oldest sample still retained."""
        return max(0, self._total - self._capacity)

    @property
    def metadata(self) -> StreamMetadata | None:
        return self._seed

    @property
    def n_channels(self) -> int:
        return self._n_ch

    def reset(self) -> None:
        """Drop all samples and metadata (fresh run)."""
        self._data = None
        self._stamps = None
        self._n_ch = 0
        self._total = 0
        self._seed = None

    def append(self, eeg: CommonEEG) -> None:
        """Append one validated CommonEEG chunk (channel order preserved)."""
        n = int(eeg.n_times)
        if n < 1:
            raise RealtimeError("cannot append an empty CommonEEG chunk.")
        if self._seed is None:
            self._seed = StreamMetadata(
                ch_names=tuple(eeg.ch_names),
                ch_types=tuple(eeg.ch_types),
                sfreq=float(eeg.sfreq),
                reference=str(eeg.reference),
                coordinate_frame=str(eeg.coordinate_frame),
                bads=tuple(eeg.bads),
                device_metadata=dict(eeg.device_metadata),
                montage=eeg.montage,
            )
            self._n_ch = int(eeg.n_channels)
            self._data = np.empty((self._n_ch, self._capacity), dtype=np.float64)
            self._stamps = np.empty(self._capacity, dtype=np.float64)
        else:
            if eeg.ch_names != self._seed.ch_names:
                raise RealtimeError(
                    "channel names/order changed mid-stream: "
                    f"{self._seed.ch_names} -> {eeg.ch_names}."
                )
            if eeg.ch_types != self._seed.ch_types:
                raise RealtimeError(
                    f"channel types changed mid-stream: {eeg.ch_types}."
                )
            rel = abs(float(eeg.sfreq) - self._seed.sfreq) / self._seed.sfreq
            if rel > 1e-6:
                raise RealtimeError(
                    f"sampling rate changed mid-stream: "
                    f"{self._seed.sfreq} -> {eeg.sfreq} Hz."
                )
        if self._total > 0:
            assert self._stamps is not None
            last = float(self._stamps[(self._total - 1) % self._capacity])
            first_new = float(eeg.timestamps[0])
            if not first_new > last:
                raise RealtimeError(
                    f"timestamp discontinuity: new chunk starts at {first_new} "
                    f"<= previous sample {last}."
                )

        assert self._data is not None and self._stamps is not None
        src = np.asarray(eeg.data, dtype=np.float64)
        ts = np.asarray(eeg.timestamps, dtype=np.float64)
        # Stream index (total + k) is always stored at ring position
        # (total + k) % capacity so extract() can address by absolute index.
        pos = self._total % self._capacity
        if n >= self._capacity:
            keep = self._capacity
            src_start = n - keep
        else:
            keep = n
            src_start = 0
        first = min(keep, self._capacity - pos)
        self._data[:, pos : pos + first] = src[:, src_start : src_start + first]
        self._stamps[pos : pos + first] = ts[src_start : src_start + first]
        rest = keep - first
        if rest:
            self._data[:, :rest] = src[
                :, src_start + first : src_start + first + rest
            ]
            self._stamps[:rest] = ts[src_start + first : src_start + first + rest]
        self._total += n

    def extract(
        self, start: int, n: int
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Copy ``n`` samples starting at absolute index ``start``.

        Returns ``(data (n_channels, n), timestamps (n,))``. Raises
        :class:`RealtimeError` when the range is not fully retained.
        """
        if n < 1:
            raise RealtimeError(f"extract length must be >= 1, got {n}.")
        if start < self.oldest_index:
            raise RealtimeError(
                f"extract start {start} before oldest retained "
                f"{self.oldest_index} (buffer overrun)."
            )
        if start + n > self._total:
            raise RealtimeError(
                f"extract [{start}:{start + n}] exceeds buffered "
                f"{self._total} samples."
            )
        assert self._data is not None and self._stamps is not None
        out = np.empty((self._n_ch, n), dtype=np.float64)
        stamps = np.empty(n, dtype=np.float64)
        pos = start % self._capacity
        first = min(n, self._capacity - pos)
        out[:, :first] = self._data[:, pos : pos + first]
        stamps[:first] = self._stamps[pos : pos + first]
        rest = n - first
        if rest:
            out[:, first:] = self._data[:, :rest]
            stamps[first:] = self._stamps[:rest]
        return out, stamps


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------


class RealtimeEngine:
    """Consumes a continuous EEG source and produces rolling sLORETA
    estimates on the latest 2 s window, updated every 125 new samples.

    Parameters
    ----------
    sloreta
        A *prepared* :class:`~brain_sloreta.sloreta.SloretaEngine`.
        Never rebuilt inside the loop.
    source
        Sample provider (:class:`SampleSource`): ``LslStreamSource``
        over a Phase 7 receiver for live/replayed LSL, or any test
        source exposing ``open``/``pull``/``close``.
    config
        Scientific configuration (window/update/sfreq/band corners).
    on_result
        Optional callback invoked (in the worker thread) per result.
    on_state_change
        Optional callback invoked (outside internal locks) per state
        transition. Must not call :meth:`stop` (would join the caller).
    buffer_capacity
        Ring-buffer size in samples (bounded memory).
    context_samples
        Real-history samples prepended to each window before
        preprocessing. ``None`` selects the FIR filter length of the
        configured bandpass (computed once at construction).
    poll_timeout
        Source-pull timeout in seconds (worker-loop responsiveness).
    source_rr
        Optional ``(n_sources, 3)`` vertex positions matching the
        prepared inverse's source order (for vertex correspondence in
        later phases).
    """

    def __init__(
        self,
        sloreta: SloretaEngine,
        source: SampleSource,
        config: ScientificConfig | None = None,
        *,
        on_result: Callable[[WindowResult], None] | None = None,
        on_state_change: Callable[[RealtimeState], None] | None = None,
        buffer_capacity: int = DEFAULT_BUFFER_CAPACITY,
        context_samples: int | None = None,
        poll_timeout: float = DEFAULT_POLL_TIMEOUT,
        source_rr: NDArray[np.floating] | None = None,
    ) -> None:
        config = config or default_config()
        if config.window_samples < 2:
            raise RealtimeError(
                f"window_samples must be >= 2, got {config.window_samples}."
            )
        if config.update_samples < 1:
            raise RealtimeError(
                f"update_samples must be >= 1, got {config.update_samples}."
            )
        if context_samples is not None and context_samples < 0:
            raise RealtimeError(
                f"context_samples must be >= 0, got {context_samples}."
            )
        self._sloreta = sloreta
        self._source = source
        self._config = config
        self._window_n = int(config.window_samples)      # 1000 = 2 s @ 500 Hz
        self._update_n = int(config.update_samples)      # 125 = 250 ms @ 500 Hz
        self._poll_timeout = float(poll_timeout)
        self._on_result = on_result
        self._on_state_change = on_state_change
        self._source_rr = (
            None if source_rr is None else np.asarray(source_rr, dtype=float)
        )

        if context_samples is None:
            probe = mne.filter.create_filter(
                np.zeros((1, 8)),
                config.sampling_rate,
                l_freq=config.l_freq,
                h_freq=config.h_freq,
                method="fir",
                fir_design="firwin",
                verbose="error",
            )
            self._context_n = int(probe.size)  # FIR length (1651 @ 1–40 Hz, 500 Hz)
        else:
            self._context_n = int(context_samples)

        capacity = max(int(buffer_capacity), self._window_n + self._context_n + 1)
        self._buffer = RollingBuffer(capacity)

        self._results: queue.Queue[WindowResult] = queue.Queue(
            maxsize=DEFAULT_RESULT_QUEUE_SIZE
        )
        self._lock = threading.RLock()
        self._state = RealtimeState.DISCONNECTED
        self._state_history: list[RealtimeState] = []
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._error: BaseException | None = None
        self._stats = RealtimeStats()

        self._next_start = 0
        self._seq = 0
        self._acc_receive = 0.0
        self._acc_buffer = 0.0
        self._started_perf: float | None = None
        self._last_result_perf: float | None = None

    # -- read-only properties ---------------------------------------------

    @property
    def state(self) -> RealtimeState:
        with self._lock:
            return self._state

    @property
    def state_history(self) -> tuple[RealtimeState, ...]:
        """Every transition since construction or the last ``start()``."""
        with self._lock:
            return tuple(self._state_history)

    @property
    def is_running(self) -> bool:
        with self._lock:
            thread = self._thread
        return thread is not None and thread.is_alive()

    @property
    def stats(self) -> RealtimeStats:
        """Point-in-time snapshot of the run counters.

        The worker mutates the live counters under ``_lock``; readers get
        a copy so a GUI-thread poll can never observe a torn update.
        """
        with self._lock:
            return self._stats.snapshot()

    @property
    def error(self) -> BaseException | None:
        """Fatal worker-loop error, if any."""
        with self._lock:
            return self._error

    @property
    def config(self) -> ScientificConfig:
        return self._config

    @property
    def sloreta(self) -> SloretaEngine:
        """The prepared scientific engine (identity never changes)."""
        return self._sloreta

    @property
    def source(self) -> SampleSource:
        return self._source

    @property
    def window_samples(self) -> int:
        return self._window_n

    @property
    def update_samples(self) -> int:
        return self._update_n

    @property
    def context_samples(self) -> int:
        """Real-history samples filtered together with each window."""
        return self._context_n

    @property
    def buffered_samples(self) -> int:
        return self._buffer.total_samples

    @property
    def stream_metadata(self) -> StreamMetadata | None:
        """Stream identity seeded from the first received chunk."""
        return self._buffer.metadata

    @property
    def pending_results(self) -> int:
        return self._results.qsize()

    # -- lifecycle ---------------------------------------------------------

    def start(self) -> None:
        """Open the source, reset all per-run state and start the loop.

        Raises :class:`RealtimeError` when already running.
        """
        with self._lock:
            state = self._state
            thread = self._thread
        if (thread is not None and thread.is_alive()) or state in (
            RealtimeState.CONNECTED,
            RealtimeState.BUFFERING,
            RealtimeState.READY,
            RealtimeState.PROCESSING,
        ):
            raise RealtimeError(
                f"engine already running (state={state.value})."
            )

        # Fresh run: no stale buffer, schedule, results or stats.
        self._buffer.reset()
        with self._lock:
            self._state_history.clear()
        self._next_start = 0
        self._seq = 0
        self._acc_receive = 0.0
        self._acc_buffer = 0.0
        self._stats = RealtimeStats()
        self._error = None
        self._drain_results()
        self._stop_event.clear()

        self._source.open()  # may raise (e.g. LSL connect failure)
        self._set_state(RealtimeState.CONNECTED)
        now = time.perf_counter()
        self._started_perf = now
        self._last_result_perf = now
        worker = threading.Thread(
            target=self._run, name="sloreta-realtime", daemon=True
        )
        with self._lock:
            self._thread = worker
        worker.start()
        logger.info(
            "Realtime engine started (window=%d, update=%d, context=%d, "
            "capacity=%d).",
            self._window_n, self._update_n, self._context_n,
            self._buffer.capacity,
        )

    def stop(self, timeout: float = 10.0) -> None:
        """Stop the worker thread cleanly (idempotent).

        Raises :class:`RealtimeError` if the thread fails to join within
        ``timeout`` seconds (would be an orphan thread).
        """
        with self._lock:
            state = self._state
            thread = self._thread
        if state in (RealtimeState.STOPPED, RealtimeState.DISCONNECTED) and (
            thread is None or not thread.is_alive()
        ):
            return
        self._set_state(RealtimeState.STOPPING)
        self._stop_event.set()
        if thread is not None:
            thread.join(timeout=timeout)
            if thread.is_alive():
                raise RealtimeError(
                    f"realtime thread did not stop within {timeout:g}s."
                )
        with self._lock:
            self._thread = None
        self._set_state(RealtimeState.STOPPED)
        logger.info(
            "Realtime engine stopped (%d updates, %d samples received).",
            self._stats.n_updates, self._stats.samples_received,
        )

    def close(self) -> None:
        """Stop the loop and close the source (returns to DISCONNECTED)."""
        self.stop()
        try:
            self._source.close()
        finally:
            self._set_state(RealtimeState.DISCONNECTED)

    def __enter__(self) -> "RealtimeEngine":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- results -----------------------------------------------------------

    def wait_for_result(self, timeout: float | None = None) -> WindowResult | None:
        """Block up to ``timeout`` seconds for the next result (or None)."""
        try:
            return self._results.get(timeout=timeout)
        except queue.Empty:
            return None

    def drain_results(self) -> list[WindowResult]:
        """Return and remove every currently queued result."""
        return self._drain_results()

    def _drain_results(self) -> list[WindowResult]:
        out: list[WindowResult] = []
        while True:
            try:
                out.append(self._results.get_nowait())
            except queue.Empty:
                return out

    # -- worker loop -------------------------------------------------------

    def _set_state(self, new: RealtimeState) -> None:
        with self._lock:
            if new == self._state:
                return
            if self._stop_event.is_set() and new in (
                RealtimeState.CONNECTED,
                RealtimeState.BUFFERING,
                RealtimeState.READY,
                RealtimeState.PROCESSING,
            ):
                # Stopping: ignore late running-state transitions from the
                # worker so the history ends …STOPPING → STOPPED.
                return
            self._state = new
            self._state_history.append(new)
            callback = self._on_state_change
        if callback is not None:
            try:
                callback(new)
            except Exception:  # noqa: BLE001 - user callback must not kill loop
                logger.exception("on_state_change callback failed")

    def _run(self) -> None:
        last_progress_at = time.perf_counter()
        try:
            self._set_state(RealtimeState.BUFFERING)
            while not self._stop_event.is_set():
                t0 = time.perf_counter()
                chunk = self._source.pull(self._poll_timeout)
                self._acc_receive += time.perf_counter() - t0
                if chunk is not None:
                    if self._buffer.total_samples == 0:
                        self._validate_stream_sfreq(chunk)
                    t1 = time.perf_counter()
                    self._buffer.append(chunk)
                    self._acc_buffer += time.perf_counter() - t1
                    with self._lock:
                        self._stats.samples_received += int(chunk.n_times)
                updates_before = self._stats.n_updates
                self._process_due()
                if chunk is not None or (
                    self._stats.n_updates != updates_before
                ):
                    last_progress_at = time.perf_counter()
                elif time.perf_counter() - last_progress_at > STREAM_STALL_SECONDS:
                    raise RealtimeError(
                        f"stream stalled: no samples and no windows for "
                        f"{STREAM_STALL_SECONDS:g} s (publisher stopped, the "
                        "LSL stream ended, or the device went silent)."
                    )
        except BaseException as exc:  # noqa: BLE001 - surfaced via .error
            with self._lock:
                self._error = exc
            logger.error("Realtime loop failed: %s", exc, exc_info=True)
        finally:
            if not self._stop_event.is_set():
                # Unexpected death (error path): reflect it in the state.
                self._set_state(RealtimeState.STOPPED)

    def _validate_stream_sfreq(self, chunk: CommonEEG) -> None:
        nominal = self._config.sampling_rate
        rel = abs(float(chunk.sfreq) - nominal) / nominal
        if rel > SFREQ_TOLERANCE:
            raise RealtimeError(
                f"stream sampling rate {chunk.sfreq:g} Hz deviates from "
                f"config {nominal:g} Hz by {rel:.1%} "
                f"(tolerance {SFREQ_TOLERANCE:.0%})."
            )

    def _process_due(self) -> None:
        """Run every window whose 125-sample advance is fully buffered."""
        while not self._stop_event.is_set():
            total = self._buffer.total_samples
            if total < self._next_start + self._window_n:
                return
            oldest = self._buffer.oldest_index
            if self._next_start < oldest:
                # Ring overrun (only if the loop fell far behind): skip
                # forward, keeping update alignment; never pretend data
                # exists that was already overwritten.
                new_start = (
                    (oldest + self._update_n - 1) // self._update_n
                ) * self._update_n
                skipped = (new_start - self._next_start) // self._update_n
                with self._lock:
                    self._stats.windows_skipped += int(skipped)
                logger.warning(
                    "Buffer overrun: skipping %d window(s) to sample %d.",
                    skipped, new_start,
                )
                self._next_start = new_start
                continue
            # A complete window exists: BUFFERING→READY (first) then
            # PROCESSING→READY around the computation (master spec).
            self._set_state(RealtimeState.READY)
            self._set_state(RealtimeState.PROCESSING)
            result = self._compute_one()
            self._set_state(RealtimeState.READY)
            self._emit(result)

    def _compute_one(self) -> WindowResult:
        start = self._next_start
        end = start + self._window_n
        seq = self._seq
        meta = self._buffer.metadata
        assert meta is not None  # window exists ⇒ buffer seeded

        # Window extraction with real filter history (continuous context).
        seg_start = max(self._buffer.oldest_index, start - self._context_n)
        t_b0 = time.perf_counter()
        seg_data, seg_stamps = self._buffer.extract(seg_start, end - seg_start)
        t_b1 = time.perf_counter()
        window_start_time = float(seg_stamps[-self._window_n])
        window_end_time = float(seg_stamps[-1])

        status = "ok"
        error: str | None = None
        estimate: NDArray[np.floating] | None = None
        times: NDArray[np.floating] | None = None
        summary: dict[str, float] | None = None
        vertices: tuple[NDArray[np.integer], ...] | None = None
        preprocess_s = 0.0
        sloreta_s = 0.0
        try:
            t_p0 = time.perf_counter()
            filtered = preprocess_window(seg_data, meta.sfreq, self._config)
            # Zero-phase: filtered length == input length; the analysis
            # window is exactly the last window_n samples of the segment.
            window_data = np.asarray(filtered[:, -self._window_n :], dtype=float)
            t_p1 = time.perf_counter()
            preprocess_s = t_p1 - t_p0

            t_s0 = time.perf_counter()
            sw = self._sloreta.estimate_window(window_data, t0=window_start_time)
            t_s1 = time.perf_counter()
            sloreta_s = t_s1 - t_s0
            estimate = np.asarray(sw.data, dtype=float)
            times = np.asarray(sw.times, dtype=float)
            summary = summarize_sources(sw)
            if sw.vertices is not None:
                vertices = tuple(
                    np.asarray(v, dtype=np.int64) for v in sw.vertices
                )
        except SloretaError as exc:
            status = "error"
            error = str(exc)
            with self._lock:
                self._stats.n_errors += 1
            logger.error(
                "Window %d (samples %d:%d) failed: %s", seq, start, end, exc
            )

        now = time.perf_counter()
        receive_s = self._acc_receive
        buffer_s = self._acc_buffer + (t_b1 - t_b0)
        self._acc_receive = 0.0
        self._acc_buffer = 0.0
        end_to_end_s = now - (
            self._last_result_perf
            if self._last_result_perf is not None
            else now
        )
        self._last_result_perf = now
        timings = TimingBreakdown(
            receive_s=receive_s,
            buffer_s=buffer_s,
            preprocess_s=preprocess_s,
            sloreta_s=sloreta_s,
            total_scientific_s=preprocess_s + sloreta_s,
            end_to_end_s=end_to_end_s,
        )

        with self._lock:
            st = self._stats
            st.n_updates += 1
            st.sum_total_scientific_s += timings.total_scientific_s
            st.max_total_scientific_s = max(
                st.max_total_scientific_s, timings.total_scientific_s
            )
            if seq == 0 and self._started_perf is not None:
                st.first_result_latency_s = now - self._started_perf

        self._seq += 1
        self._next_start += self._update_n
        return WindowResult(
            sequence=seq,
            start_sample=start,
            end_sample=end,
            window_start_time=window_start_time,
            window_end_time=window_end_time,
            n_samples=self._window_n,
            source_estimate=estimate,
            times=times,
            summary=summary,
            source_rr=self._source_rr,
            timings=timings,
            status=status,
            error=error,
            vertices=vertices,
        )

    def _emit(self, result: WindowResult) -> None:
        try:
            self._results.put_nowait(result)
        except queue.Full:
            try:
                self._results.get_nowait()  # drop oldest, keep newest
                with self._lock:
                    self._stats.dropped_results += 1
            except queue.Empty:
                pass
            try:
                self._results.put_nowait(result)
            except queue.Full:
                with self._lock:
                    self._stats.dropped_results += 1
        if self._on_result is not None:
            try:
                self._on_result(result)
            except Exception:  # noqa: BLE001 - callback must not kill loop
                logger.exception("on_result callback failed")
