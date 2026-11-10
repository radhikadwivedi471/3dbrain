"""Phase 10 background workers (Qt threads) for the GUI shell.

Everything here is *orchestration only*: LSL discovery, connection, device
analysis and model preparation are delegated to the existing Phase 6/7/8
APIs (``pylsl`` via ``brain_sloreta.lsl_replay``, ``analyze_eeg``,
``prepare_anatomy``, ``prepare_recorded_pipeline``). No scientific
computation, LSL parsing or device-analysis logic is duplicated.

Threading contract
------------------
* :class:`DiscoveryWorker` and :class:`ConnectWorker` are ``QThread``
  subclasses; their work runs off the GUI thread and their signals are
  delivered on the GUI thread (queued connections).
* :class:`ConnectWorker` emits stage signals (``connecting`` →
  ``analyzing`` → ``preparing``) so the state machine reflects *actual*
  progress; failures are always reported via ``failed(str)`` — never
  swallowed.
* The receiver created by :class:`ConnectWorker` is handed to the
  engine only after the worker finished, so the LSL inlet is never
  pulled from two threads at once.
* :class:`TappedSampleSource` wraps the engine's sample source purely
  for *presentation*: it forwards the same validated ``CommonEEG``
  objects to a latest-only slot (GUI reads them without modifying them);
  the scientific path is byte-for-byte unchanged.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any

from PySide6.QtCore import QThread, Signal

from brain_sloreta.config import ScientificConfig, default_config
from brain_sloreta.device import DeviceReport, analyze_eeg
from brain_sloreta.eeg import CommonEEG
from brain_sloreta.gui.state import AppState
from brain_sloreta.logging_setup import get_logger
from brain_sloreta.lsl_replay import LSLReceiver, resolve_replay_stream

logger = get_logger("gui.workers")

#: Samples pulled during connection solely to build a CommonEEG for the
#: Device Analyzer (transport validation only; not a scientific choice).
CONNECT_PROBE_SAMPLES: int = 8

#: Discovery wait for LSL streams (seconds; bounded so shutdown is quick).
DISCOVERY_WAIT_S: float = 1.5

#: Connection + metadata fetch timeout (seconds).
CONNECT_TIMEOUT_S: float = 10.0


class ConnectError(RuntimeError):
    """Raised when connecting/analyzing/preparing fails (→ GUI ERROR)."""


@dataclass(frozen=True)
class StreamEntry:
    """Display snapshot of one discovered LSL stream."""

    name: str
    stream_type: str
    channel_count: int
    srate: float
    source_id: str
    #: The raw pylsl StreamInfo (used to connect; not displayed).
    info: Any = field(repr=False, compare=False)

    @property
    def is_eeg(self) -> bool:
        return self.stream_type == "EEG"


@dataclass
class ConnectResult:
    """Everything the GUI needs after a successful connection."""

    entry: StreamEntry
    receiver: LSLReceiver
    probe_eeg: CommonEEG
    report: DeviceReport
    sloreta: Any
    anatomy: Any


# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------


class DiscoveryWorker(QThread):
    """Resolve visible LSL streams in the background (bounded wait)."""

    found = Signal(list)  # list[StreamEntry]
    failed = Signal(str)

    def __init__(self, parent: Any | None = None) -> None:
        super().__init__(parent)

    def run(self) -> None:  # noqa: D102 - QThread entry point
        try:
            import pylsl

            infos = pylsl.resolve_streams(wait_time=DISCOVERY_WAIT_S)
            entries = [
                StreamEntry(
                    name=str(info.name()),
                    stream_type=str(info.type()),
                    channel_count=int(info.channel_count()),
                    srate=float(info.nominal_srate()),
                    source_id=str(info.source_id()),
                    info=info,
                )
                for info in infos
            ]
            logger.info("Discovered %d LSL stream(s).", len(entries))
            self.found.emit(entries)
        except Exception as exc:  # noqa: BLE001 - surfaced as ERROR state
            logger.exception("LSL discovery failed")
            self.failed.emit(str(exc))


# ---------------------------------------------------------------------------
# Connect + analyze + prepare
# ---------------------------------------------------------------------------


class ConnectWorker(QThread):
    """Connect to one selected stream and prepare the scientific pipeline.

    Stages (emitted as :class:`AppState` members so the MainWindow's state
    machine tracks *actual* progress):

    ``CONNECTING``
        Resolve + open the LSL stream (existing ``LSLReceiver`` API).
    ``ANALYZING_DEVICE``
        Pull a few transport samples, build ``CommonEEG`` via the
        receiver's validated boundary, run the existing Device Analyzer.
    ``PREPARING``
        ``prepare_anatomy`` (cached) + ``prepare_recorded_pipeline``
        (forward/inverse/sLORETA, fingerprint-cached).

    Success emits :meth:`finished_with`; any failure emits :meth:`failed`
    with a human-readable message (never a silent fallback).
    """

    stage = Signal(object)  # AppState
    finished_with = Signal(object)  # ConnectResult
    failed = Signal(str)

    def __init__(
        self,
        entry: StreamEntry,
        config: ScientificConfig | None = None,
        montage_name: str = "standard_1020",
        parent: Any | None = None,
    ) -> None:
        super().__init__(parent)
        self._entry = entry
        self._config = config or default_config()
        self._montage_name = montage_name

    def run(self) -> None:  # noqa: D102 - QThread entry point
        receiver: LSLReceiver | None = None
        try:
            info = self._resolve()
            self.stage.emit(AppState.CONNECTING)
            receiver = LSLReceiver(info)
            receiver.connect(timeout=CONNECT_TIMEOUT_S)

            self.stage.emit(AppState.ANALYZING_DEVICE)
            data, stamps = receiver.receive(
                CONNECT_PROBE_SAMPLES, timeout=CONNECT_TIMEOUT_S
            )
            probe = receiver.to_common_eeg(data, stamps)
            report = analyze_eeg(
                probe, self._config, montage_name=self._montage_name
            )
            if not report.ok:
                raise ConnectError(
                    "Device analysis failed: " + "; ".join(report.issues)
                )

            self.stage.emit(AppState.PREPARING)
            import dataclasses

            from brain_sloreta.model import prepare_anatomy
            from brain_sloreta.recordings import prepare_recorded_pipeline

            anatomy = prepare_anatomy(self._config)
            sloreta, _geometry = prepare_recorded_pipeline(
                anatomy, report, self._config
            )
            # The BEM solution was only needed to compute the forward model
            # (now fingerprint-cached); release it so the session does not
            # hold ~200 MB idle. The next connect reloads anatomy — and the
            # BEM with it — from the cache.
            if getattr(anatomy, "bem", None) is not None:
                anatomy = dataclasses.replace(anatomy, bem=None)

            result = ConnectResult(
                entry=self._entry,
                receiver=receiver,
                probe_eeg=probe,
                report=report,
                sloreta=sloreta,
                anatomy=anatomy,
            )
            logger.info(
                "Connected and prepared: %s (%d ch @ %g Hz).",
                self._entry.source_id or self._entry.name,
                report.n_channels,
                report.sfreq,
            )
            self.finished_with.emit(result)
        except Exception as exc:  # noqa: BLE001 - reported as ERROR state
            logger.exception("Connect pipeline failed")
            if receiver is not None:
                try:
                    receiver.close()
                except Exception:  # noqa: BLE001 - best-effort cleanup
                    pass
            self.failed.emit(str(exc))

    def _resolve(self) -> Any:
        source_id = self._entry.source_id or None
        stream_name = self._entry.name or None
        try:
            return resolve_replay_stream(
                source_id=source_id,
                stream_name=stream_name,
                timeout=CONNECT_TIMEOUT_S,
            )
        except Exception as exc:  # noqa: BLE001 - re-raised with context
            raise ConnectError(
                f"stream {self._entry.name!r} disappeared before connect: {exc}"
            ) from exc


# ---------------------------------------------------------------------------
# Presentation-only EEG tap (latest-only, no scientific effect)
# ---------------------------------------------------------------------------


class LatestEegSlot:
    """Thread-safe latest-only holder for one ``CommonEEG`` chunk.

    Same philosophy as the visualization bridge: the producer (engine
    worker thread) overwrites, the consumer (GUI timer) reads the newest
    chunk — nothing ever queues up and no reference is retained beyond
    the newest chunk.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._chunk: CommonEEG | None = None
        self._n_offered = 0

    @property
    def n_offered(self) -> int:
        with self._lock:
            return self._n_offered

    def offer(self, chunk: CommonEEG) -> None:
        with self._lock:
            self._chunk = chunk
            self._n_offered += 1

    def take(self) -> CommonEEG | None:
        with self._lock:
            chunk = self._chunk
            self._chunk = None
            return chunk

    def clear(self) -> None:
        with self._lock:
            self._chunk = None


class TappedSampleSource:
    """``SampleSource`` decorator: forward pulled chunks to an EEG plot slot.

    Behaves exactly like the wrapped source (``open``/``pull``/``close``);
    after a successful ``pull`` the very same validated ``CommonEEG``
    object is offered to :class:`LatestEegSlot` for display. The object is
    shared read-only: the engine copies what it needs into the ring buffer
    and the plot never mutates samples, channel order or timestamps.
    """

    def __init__(self, inner: Any, slot: LatestEegSlot) -> None:
        self._inner = inner
        self._slot = slot

    @property
    def inner(self) -> Any:
        return self._inner

    @property
    def slot(self) -> LatestEegSlot:
        return self._slot

    def open(self) -> None:
        self._inner.open()

    def pull(self, timeout: float) -> CommonEEG | None:
        chunk = self._inner.pull(timeout)
        if chunk is not None:
            self._slot.offer(chunk)
        return chunk

    def close(self) -> None:
        self._inner.close()


def wait_qthread(
    thread: QThread | None, ms: int = 15000, *, pump: bool = False
) -> bool:
    """Join a worker thread without deadlocking the GUI event loop.

    Returns True when the thread finished in time; a thread that outlives
    ``ms`` is logged as an error and left running (never silently
    abandoned without a log line).

    With ``pump=True`` the Qt event loop is serviced in short slices while
    waiting, so a long join cannot freeze the window. Only use it where
    every signal handler is already re-entrancy-safe (``shutdown()``
    guards all of them with ``_shutting_down``).
    """
    if thread is None:
        return True
    if not thread.isRunning():
        return True
    if not pump:
        finished = thread.wait(ms)
        if not finished:
            logger.error(
                "Worker thread %s did not finish within %d ms.", thread, ms
            )
        return bool(finished)

    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    deadline = time.perf_counter() + ms / 1000.0
    slice_ms = 50
    while True:
        if thread.wait(slice_ms):
            return True
        if time.perf_counter() >= deadline:
            logger.error(
                "Worker thread %s did not finish within %d ms.", thread, ms
            )
            return False
        if app is not None:
            app.processEvents()


__all__ = [
    "CONNECT_PROBE_SAMPLES",
    "CONNECT_TIMEOUT_S",
    "DISCOVERY_WAIT_S",
    "ConnectError",
    "ConnectResult",
    "ConnectWorker",
    "DiscoveryWorker",
    "LatestEegSlot",
    "StreamEntry",
    "TappedSampleSource",
    "wait_qthread",
]
