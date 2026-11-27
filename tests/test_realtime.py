"""Phase 8: real-time rolling-window engine tests.

Requirement → test mapping (master spec Phase 8 testing list):

  1  buffer starts empty                  → TestRollingBuffer::test_buffer_starts_empty
  2  buffer accumulates samples           → TestRollingBuffer::test_buffer_accumulates_samples
  3  no result before 1000 samples        → TestRollingSchedule::test_no_result_before_1000_samples
  4  first result uses exactly 1000       → TestRollingSchedule::test_first_result_uses_exactly_1000_samples
  5  next result advances by 125          → TestRollingSchedule::test_second_result_advances_by_125
  6  windows overlap correctly            → TestRollingSchedule::test_rolling_windows_overlap_875
  7  channel order preserved              → TestPreservation::test_channel_order_preserved
  8  timestamps remain correct            → TestPreservation::test_timestamps_remain_correct
  9  metadata remains preserved           → TestPreservation::test_metadata_preserved
 10  repeated updates work                → TestRollingSchedule::test_repeated_updates_sequential
 11  stop terminates cleanly              → TestLifecycle::test_stop_terminates_cleanly
 12  restart starts with clean state      → TestLifecycle::test_restart_starts_with_clean_state
 13  no stale samples between runs        → TestLifecycle::test_no_stale_samples_between_runs
 14  no per-250ms independent filtering   → TestPreprocessing::test_preprocess_not_per_250ms_chunk
 15  prepared model reused, not rebuilt   → TestModelReuse::test_prepared_model_reused_not_rebuilt
 16  source output finite                 → TestOutput::test_source_estimate_finite
 17  output shape (8196, 1000)            → TestOutput::test_source_shape_matches_sloreta
 18  deterministic repeatable results     → TestOutput::test_deterministic_repeated_results
                                              + TestLslIntegration::test_lsl_deterministic_two_runs

Unit tests drive a deterministic :class:`FakeSource`; integration tests
use the project's local BrainVision recordings through the Phase 7 LSL
replay path (``ReplayOutlet`` → ``LSLReceiver`` → ``LslStreamSource``).
The scientific engine is always the real prepared ``SloretaEngine``
(no stubbed science, no model preparation in the loop).
"""

from __future__ import annotations

import inspect
import time
import uuid

import numpy as np
import pytest

from brain_sloreta.config import ScientificConfig, default_config
from brain_sloreta.device import analyze_eeg
from brain_sloreta.eeg import CommonEEG
from brain_sloreta.realtime import (
    LslStreamSource,
    RealtimeEngine,
    RealtimeError,
    RealtimeState,
    RollingBuffer,
)
from brain_sloreta.sloreta import SloretaEngine, preprocess_window
from recording_helpers import REFERENCE_RECORDING, load_segment

WINDOW_N = 1000  # 2 s @ 500 Hz (config.window_samples)
UPDATE_N = 125  # 0.25 s @ 500 Hz (config.update_samples)
SFREQ = 500.0
N_SOURCES = 8196  # fsaverage oct6 (Phases 5-7)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class FakeSource:
    """Deterministic SampleSource: test-offered CommonEEG chunks."""

    def __init__(self) -> None:
        import queue as _queue

        self._q: "_queue.Queue[CommonEEG]" = _queue.Queue()
        self.is_open = False
        self.open_calls = 0
        self.close_calls = 0

    def open(self) -> None:
        self.is_open = True
        self.open_calls += 1

    def close(self) -> None:
        self.is_open = False
        self.close_calls += 1

    def offer(self, eeg: CommonEEG) -> None:
        self._q.put(eeg)

    def pull(self, timeout: float) -> CommonEEG | None:
        import queue as _queue

        try:
            return self._q.get(timeout=timeout)
        except _queue.Empty:
            return None


def sub_eeg(template: CommonEEG, start: int, n: int) -> CommonEEG:
    """Slice ``[start, start+n)`` out of a template CommonEEG."""
    stop = start + n
    return CommonEEG(
        data=np.asarray(template.data[:, start:stop], dtype=float),
        timestamps=np.asarray(template.timestamps[start:stop], dtype=float),
        sfreq=template.sfreq,
        ch_names=template.ch_names,
        ch_types=template.ch_types,
        montage=template.montage,
        coordinate_frame=template.coordinate_frame,
        reference=template.reference,
        bads=template.bads,
        device_metadata=dict(template.device_metadata),
    )


def collect_results(
    engine: RealtimeEngine, n: int, timeout: float = 60.0
) -> list:
    """Block until ``n`` results arrive (or timeout; partial returned)."""
    out = []
    deadline = time.perf_counter() + timeout
    while len(out) < n:
        remaining = deadline - time.perf_counter()
        if remaining <= 0:
            break
        result = engine.wait_for_result(timeout=remaining)
        if result is not None:
            out.append(result)
    return out


def wait_state(
    engine: RealtimeEngine, target: RealtimeState, timeout: float = 5.0
) -> bool:
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        if engine.state == target:
            return True
        time.sleep(0.01)
    return engine.state == target


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def config() -> ScientificConfig:
    return default_config()


@pytest.fixture(scope="module")
def full_18(standard_geometry, config) -> CommonEEG:
    """2000-sample synthetic 18-channel CommonEEG (session geometry)."""
    rng = np.random.default_rng(20261102)
    n = 2000
    return CommonEEG(
        data=rng.standard_normal((len(standard_geometry.ch_names), n)) * 1e-6,
        timestamps=np.arange(n) / SFREQ,
        sfreq=SFREQ,
        ch_names=standard_geometry.ch_names,
        ch_types=tuple("eeg" for _ in standard_geometry.ch_names),
        montage=standard_geometry.montage,
        coordinate_frame=standard_geometry.coordinate_frame,
        reference=standard_geometry.reference,
        bads=(),
        device_metadata={"source_name": "synthetic-unit", "serial": "TEST-P8"},
    )


@pytest.fixture(scope="module")
def unit_engine(forward_result, forward_cache_config, config) -> SloretaEngine:
    """Prepared sLORETA engine for the 18-channel session geometry."""
    from brain_sloreta.model import prepare_inverse

    inverse = prepare_inverse(
        forward_result, forward_cache_config, bads=(), use_cache=True
    )
    return SloretaEngine(inverse, config)


def make_engine(sloreta: SloretaEngine, source: FakeSource, **kwargs) -> RealtimeEngine:
    return RealtimeEngine(sloreta, source, config=default_config(), **kwargs)


# ---------------------------------------------------------------------------
# 1–2, 9: rolling buffer
# ---------------------------------------------------------------------------


class TestRollingBuffer:
    def test_buffer_starts_empty(self, unit_engine, full_18) -> None:
        """#1 The buffer (and a fresh engine) start with zero samples."""
        buf = RollingBuffer(4096)
        assert buf.total_samples == 0
        assert buf.oldest_index == 0
        assert buf.metadata is None
        assert buf.n_channels == 0

        source = FakeSource()
        engine = make_engine(unit_engine, source)
        try:
            engine.start()
            assert wait_state(engine, RealtimeState.BUFFERING)
            assert engine.buffered_samples == 0
            assert engine.stream_metadata is None
        finally:
            engine.close()

    def test_buffer_accumulates_samples(self, full_18) -> None:
        """#2 Successive chunks accumulate; extraction equals the source."""
        buf = RollingBuffer(4096)
        for start, n in ((0, 300), (300, 200), (500, 100)):
            buf.append(sub_eeg(full_18, start, n))
        assert buf.total_samples == 600
        assert buf.oldest_index == 0
        data, stamps = buf.extract(0, 600)
        assert np.array_equal(data, full_18.data[:, :600])
        assert np.array_equal(stamps, full_18.timestamps[:600])
        # partial extraction from an offset
        data2, stamps2 = buf.extract(250, 100)
        assert np.array_equal(data2, full_18.data[:, 250:350])
        assert np.array_equal(stamps2, full_18.timestamps[250:350])

    def test_buffer_ring_wrap_preserves_samples(self, full_18) -> None:
        """Ring overwrite keeps absolute indexing correct (bounded memory)."""
        buf = RollingBuffer(1200)
        for start, n in ((0, 500), (500, 500), (1000, 375)):
            buf.append(sub_eeg(full_18, start, n))
        assert buf.total_samples == 1375
        assert buf.oldest_index == 175
        data, stamps = buf.extract(175, 1200)  # spans the ring wrap
        assert np.array_equal(data, full_18.data[:, 175:1375])
        assert np.array_equal(stamps, full_18.timestamps[175:1375])
        with pytest.raises(RealtimeError, match="before oldest retained"):
            buf.extract(0, 100)

    def test_buffer_rejects_channel_reorder_and_time_regression(
        self, full_18
    ) -> None:
        """Preservation is enforced: reordered channels / bad timestamps."""
        buf = RollingBuffer(4096)
        buf.append(sub_eeg(full_18, 0, 100))
        swapped = list(full_18.ch_names)
        swapped[0], swapped[1] = swapped[1], swapped[0]
        bad = CommonEEG(
            data=full_18.data[:, 100:200],
            timestamps=full_18.timestamps[100:200],
            sfreq=full_18.sfreq,
            ch_names=tuple(swapped),
            ch_types=full_18.ch_types,
        )
        with pytest.raises(RealtimeError, match="channel names/order changed"):
            buf.append(bad)
        # timestamps that do not advance past the previous sample
        stale = CommonEEG(
            data=full_18.data[:, 100:200],
            timestamps=full_18.timestamps[:100],
            sfreq=full_18.sfreq,
            ch_names=full_18.ch_names,
            ch_types=full_18.ch_types,
        )
        with pytest.raises(RealtimeError, match="timestamp discontinuity"):
            buf.append(stale)


# ---------------------------------------------------------------------------
# 3–6, 10: rolling schedule
# ---------------------------------------------------------------------------


class TestRollingSchedule:
    def test_no_result_before_1000_samples(self, unit_engine, full_18) -> None:
        """#3 BUFFERING yields no result until the 1000th sample arrives."""
        source = FakeSource()
        engine = make_engine(unit_engine, source)
        try:
            engine.start()
            assert wait_state(engine, RealtimeState.BUFFERING)
            source.offer(sub_eeg(full_18, 0, 999))
            deadline = time.perf_counter() + 5.0
            while engine.buffered_samples < 999 and time.perf_counter() < deadline:
                time.sleep(0.01)
            assert engine.buffered_samples == 999
            assert engine.state == RealtimeState.BUFFERING
            assert engine.wait_for_result(timeout=0.4) is None
            source.offer(sub_eeg(full_18, 999, 1))
            results = collect_results(engine, 1, timeout=30.0)
            assert len(results) == 1
        finally:
            engine.close()

    def test_first_result_uses_exactly_1000_samples(
        self, unit_engine, full_18
    ) -> None:
        """#4 First window is exactly samples 0–999 (2 s), start_sample 0."""
        source = FakeSource()
        engine = make_engine(unit_engine, source)
        try:
            source.offer(sub_eeg(full_18, 0, WINDOW_N))
            engine.start()
            results = collect_results(engine, 1, timeout=30.0)
            assert len(results) == 1
            first = results[0]
            assert first.sequence == 0
            assert first.n_samples == WINDOW_N
            assert first.start_sample == 0
            assert first.end_sample == WINDOW_N
        finally:
            engine.close()

    def test_second_result_advances_by_125(self, unit_engine, full_18) -> None:
        """#5 The next window starts exactly 125 samples later."""
        source = FakeSource()
        engine = make_engine(unit_engine, source)
        try:
            source.offer(sub_eeg(full_18, 0, WINDOW_N + UPDATE_N))
            engine.start()
            results = collect_results(engine, 2, timeout=30.0)
            assert len(results) == 2
            first, second = results
            assert first.start_sample == 0
            assert second.start_sample == UPDATE_N
            assert second.end_sample == UPDATE_N + WINDOW_N
            assert second.sequence == 1
        finally:
            engine.close()

    def test_rolling_windows_overlap_875(self, unit_engine, full_18) -> None:
        """#6 Consecutive 1000-sample windows advance 125 → 87.5% overlap."""
        source = FakeSource()
        engine = make_engine(unit_engine, source)
        n_windows = 4
        try:
            source.offer(sub_eeg(full_18, 0, WINDOW_N + (n_windows - 1) * UPDATE_N))
            engine.start()
            results = collect_results(engine, n_windows, timeout=60.0)
            assert len(results) == n_windows
            for i in range(1, n_windows):
                prev, cur = results[i - 1], results[i]
                assert cur.start_sample - prev.start_sample == UPDATE_N
                overlap = prev.end_sample - cur.start_sample
                assert overlap == WINDOW_N - UPDATE_N  # 875 samples
                assert overlap == 875
        finally:
            engine.close()

    def test_repeated_updates_sequential(self, unit_engine, full_18) -> None:
        """#10 Many updates: sequences 0..4, starts 0,125,…,500, all 1000."""
        source = FakeSource()
        engine = make_engine(unit_engine, source)
        n_windows = 5
        try:
            source.offer(sub_eeg(full_18, 0, WINDOW_N + (n_windows - 1) * UPDATE_N))
            engine.start()
            results = collect_results(engine, n_windows, timeout=60.0)
            assert len(results) == n_windows
            assert [r.sequence for r in results] == list(range(n_windows))
            assert [r.start_sample for r in results] == [
                i * UPDATE_N for i in range(n_windows)
            ]
            assert all(r.n_samples == WINDOW_N for r in results)
            assert all(r.status == "ok" for r in results)
            assert engine.stats.n_updates == n_windows
        finally:
            engine.close()


# ---------------------------------------------------------------------------
# 7–9: preservation
# ---------------------------------------------------------------------------


class TestPreservation:
    def test_channel_order_preserved(self, unit_engine, full_18) -> None:
        """#7 Channel names/order survive ingestion and the ring buffer."""
        source = FakeSource()
        engine = make_engine(unit_engine, source)
        try:
            source.offer(sub_eeg(full_18, 0, WINDOW_N))
            engine.start()
            results = collect_results(engine, 1, timeout=30.0)
            assert len(results) == 1
            meta = engine.stream_metadata
            assert meta is not None
            assert meta.ch_names == full_18.ch_names
            # buffer rows are in stream order (extract equals source rows)
            # (verified directly on RollingBuffer as well)
            buf = RollingBuffer(4096)
            buf.append(sub_eeg(full_18, 0, 50))
            data, _ = buf.extract(0, 50)
            assert np.array_equal(data, full_18.data[:, :50])
        finally:
            engine.close()

    def test_timestamps_remain_correct(self, unit_engine, full_18) -> None:
        """#8 Window start/end timestamps match the source sample stamps."""
        source = FakeSource()
        engine = make_engine(unit_engine, source)
        try:
            source.offer(sub_eeg(full_18, 0, WINDOW_N + UPDATE_N))
            engine.start()
            results = collect_results(engine, 2, timeout=30.0)
            assert len(results) == 2
            for r in results:
                expected_start = full_18.timestamps[r.start_sample]
                expected_end = full_18.timestamps[r.end_sample - 1]
                assert r.window_start_time == pytest.approx(expected_start, abs=1e-12)
                assert r.window_end_time == pytest.approx(expected_end, abs=1e-12)
                span = r.window_end_time - r.window_start_time
                assert span == pytest.approx((WINDOW_N - 1) / SFREQ, abs=1e-9)
            gap = results[1].window_start_time - results[0].window_start_time
            assert gap == pytest.approx(UPDATE_N / SFREQ, abs=1e-9)
        finally:
            engine.close()

    def test_metadata_preserved(self, unit_engine, full_18) -> None:
        """#9 Reference/frame/bads/device metadata/sfreq/types preserved."""
        source = FakeSource()
        engine = make_engine(unit_engine, source)
        try:
            source.offer(sub_eeg(full_18, 0, WINDOW_N))
            engine.start()
            results = collect_results(engine, 1, timeout=30.0)
            assert len(results) == 1
            meta = engine.stream_metadata
            assert meta is not None
            assert meta.ch_types == full_18.ch_types
            assert meta.sfreq == full_18.sfreq
            assert meta.reference == full_18.reference
            assert meta.coordinate_frame == full_18.coordinate_frame
            assert meta.bads == full_18.bads
            assert dict(meta.device_metadata) == dict(full_18.device_metadata)
        finally:
            engine.close()


# ---------------------------------------------------------------------------
# 11–13: lifecycle
# ---------------------------------------------------------------------------


class TestLifecycle:
    def test_stop_terminates_cleanly(self, unit_engine) -> None:
        """#11 stop() joins the worker, reaches STOPPED, is idempotent."""
        source = FakeSource()
        engine = make_engine(unit_engine, source)
        assert engine.state == RealtimeState.DISCONNECTED
        try:
            engine.start()
            assert wait_state(engine, RealtimeState.BUFFERING)
            engine.stop()
            assert engine.state == RealtimeState.STOPPED
            assert not engine.is_running
            history = engine.state_history
            assert history[0] == RealtimeState.CONNECTED
            assert history[1] == RealtimeState.BUFFERING
            assert history[-2:] == (RealtimeState.STOPPING, RealtimeState.STOPPED)
            engine.stop()  # idempotent, must not raise
            assert engine.state == RealtimeState.STOPPED
        finally:
            engine.close()
        assert engine.state == RealtimeState.DISCONNECTED

    def test_restart_starts_with_clean_state(self, unit_engine, full_18) -> None:
        """#12 A restart resets buffer, schedule, results and history."""
        source = FakeSource()
        engine = make_engine(unit_engine, source)
        try:
            source.offer(sub_eeg(full_18, 0, WINDOW_N + UPDATE_N))
            engine.start()
            first_run = collect_results(engine, 2, timeout=30.0)
            assert len(first_run) == 2
            engine.stop()

            engine.start()  # restart: everything per-run is reset
            assert wait_state(engine, RealtimeState.BUFFERING)
            assert engine.buffered_samples == 0
            assert engine.pending_results == 0
            assert engine.error is None
            history = engine.state_history
            assert history[0] == RealtimeState.CONNECTED
            assert history[1] == RealtimeState.BUFFERING
        finally:
            engine.close()

    def test_no_stale_samples_between_runs(self, unit_engine, full_18) -> None:
        """#13 After restart, 999 samples still give no result; the stream
        schedule starts again at sample 0 (sequence 0)."""
        source = FakeSource()
        engine = make_engine(unit_engine, source)
        try:
            source.offer(sub_eeg(full_18, 0, WINDOW_N + UPDATE_N))
            engine.start()
            assert len(collect_results(engine, 2, timeout=30.0)) == 2
            engine.stop()

            engine.start()
            assert wait_state(engine, RealtimeState.BUFFERING)
            source.offer(sub_eeg(full_18, 0, 999))
            deadline = time.perf_counter() + 5.0
            while engine.buffered_samples < 999 and time.perf_counter() < deadline:
                time.sleep(0.01)
            assert engine.buffered_samples == 999  # run-2 buffer only
            assert engine.wait_for_result(timeout=0.4) is None
            source.offer(sub_eeg(full_18, 999, 1))
            results = collect_results(engine, 1, timeout=30.0)
            assert len(results) == 1
            assert results[0].sequence == 0
            assert results[0].start_sample == 0
        finally:
            engine.close()

    def test_state_machine_sequence(self, unit_engine, full_18) -> None:
        """DISCONNECTED → CONNECTED → BUFFERING → READY → PROCESSING →
        READY → STOPPING → STOPPED, in that order."""
        source = FakeSource()
        engine = make_engine(unit_engine, source)
        assert engine.state == RealtimeState.DISCONNECTED
        try:
            source.offer(sub_eeg(full_18, 0, WINDOW_N))
            engine.start()
            results = collect_results(engine, 1, timeout=30.0)
            assert len(results) == 1
            wait_state(engine, RealtimeState.READY, timeout=5.0)
            engine.stop()
            assert engine.state == RealtimeState.STOPPED
            history = engine.state_history  # capture before close()
        finally:
            engine.close()
        assert engine.state == RealtimeState.DISCONNECTED
        assert history[0] == RealtimeState.CONNECTED
        assert history[1] == RealtimeState.BUFFERING
        assert RealtimeState.READY in history
        assert RealtimeState.PROCESSING in history
        assert history.index(RealtimeState.READY) < history.index(
            RealtimeState.PROCESSING
        ) or history.count(RealtimeState.READY) >= 2
        assert history[-2:] == (RealtimeState.STOPPING, RealtimeState.STOPPED)


# ---------------------------------------------------------------------------
# Stream stall watchdog (a silent source must fail loudly, not freeze)
# ---------------------------------------------------------------------------


class TestStallWatchdog:
    def test_silent_source_surfaces_stall_error(
        self, unit_engine, monkeypatch
    ) -> None:
        import brain_sloreta.realtime as realtime_mod

        monkeypatch.setattr(realtime_mod, "STREAM_STALL_SECONDS", 0.5)
        source = FakeSource()
        engine = make_engine(unit_engine, source)
        try:
            engine.start()
            assert wait_state(engine, RealtimeState.BUFFERING)
            deadline = time.perf_counter() + 5.0
            while engine.error is None and time.perf_counter() < deadline:
                time.sleep(0.02)
            assert engine.error is not None, "expected a stall error"
            assert "stalled" in str(engine.error)
            # The worker must wind down to STOPPED (error path), not hang:
            # the error lands first, the state transition right after.
            assert wait_state(engine, RealtimeState.STOPPED, timeout=5.0)
            deadline = time.perf_counter() + 5.0
            while engine.is_running and time.perf_counter() < deadline:
                time.sleep(0.02)
            assert not engine.is_running
        finally:
            engine.stop()
            engine.close()

    def test_data_keeps_session_alive(
        self, unit_engine, full_18, monkeypatch
    ) -> None:
        """Chunks arriving inside the threshold never trip the watchdog."""
        import brain_sloreta.realtime as realtime_mod

        monkeypatch.setattr(realtime_mod, "STREAM_STALL_SECONDS", 0.5)
        source = FakeSource()
        engine = make_engine(unit_engine, source)
        try:
            engine.start()
            # Feed steadily for 3x the threshold: any single quiet moment
            # stays well inside it as long as data keeps flowing. Chunks
            # must be timestamp-sequential, so advance through the buffer.
            end = time.perf_counter() + 1.5
            offset = 0
            while time.perf_counter() < end and engine.error is None:
                source.offer(sub_eeg(full_18, offset, 50))
                offset += 50
                time.sleep(0.1)
            assert engine.error is None
            assert engine.stats.samples_received > 0
        finally:
            engine.stop()
            engine.close()


# ---------------------------------------------------------------------------
# 14: preprocessing strategy (continuous context, never per-250ms chunks)
# ---------------------------------------------------------------------------


class TestPreprocessing:
    def test_preprocess_not_per_250ms_chunk(
        self, unit_engine, full_18, monkeypatch
    ) -> None:
        """#14 Preprocessing runs once per window on window+history, never
        on isolated 125-sample (250 ms) chunks."""
        import brain_sloreta.realtime as rt_mod

        calls: list[int] = []
        original = rt_mod.preprocess_window

        def spy(data, sfreq, config=None):
            calls.append(int(np.asarray(data).shape[1]))
            return original(data, sfreq, config)

        monkeypatch.setattr(rt_mod, "preprocess_window", spy)

        source = FakeSource()
        engine = make_engine(unit_engine, source)
        n_windows = 4
        try:
            source.offer(sub_eeg(full_18, 0, WINDOW_N + (n_windows - 1) * UPDATE_N))
            engine.start()
            results = collect_results(engine, n_windows, timeout=60.0)
            assert len(results) == n_windows
        finally:
            engine.close()

        # One preprocess call per result (not per incoming chunk).
        assert len(calls) == n_windows
        # First window has no history yet → exactly one window long; every
        # later window is filtered together with its real history
        # (start_i = 125*i, context = 1651 > 375 → width = 1000 + 125*i).
        ctx = engine.context_samples
        assert ctx >= 1000
        expected = [
            WINDOW_N + min(i * UPDATE_N, ctx) for i in range(n_windows)
        ]
        assert calls == expected
        assert calls[0] == WINDOW_N
        assert all(w > WINDOW_N for w in calls[1:])
        # Never the raw 250 ms update chunk, never shorter than a window.
        assert UPDATE_N not in calls
        assert all(w >= WINDOW_N for w in calls)

    def test_first_window_matches_offline_path(
        self, recorded_engine, recorded_segment_1000, config
    ) -> None:
        """Science continuity: the first streaming window (no history yet)
        is bit-for-bit the validated offline preprocess + sLORETA path."""
        seg = recorded_segment_1000
        expected = recorded_engine.estimate_window(
            preprocess_window(seg.data, seg.sfreq, config),
            t0=float(seg.timestamps[0]),
        ).data

        source = FakeSource()
        engine = RealtimeEngine(recorded_engine, source, config=config)
        try:
            source.offer(sub_eeg(seg, 0, WINDOW_N))
            engine.start()
            results = collect_results(engine, 1, timeout=60.0)
            assert len(results) == 1
            got = results[0].source_estimate
            assert got is not None
            assert np.allclose(got, expected, rtol=1e-9, atol=1e-12)
        finally:
            engine.close()


# ---------------------------------------------------------------------------
# 15: model reuse
# ---------------------------------------------------------------------------


class TestModelReuse:
    def test_prepared_model_reused_not_rebuilt(
        self, unit_engine, full_18, monkeypatch
    ) -> None:
        """#15 The real-time loop never prepares anatomy/forward/inverse;
        it only reuses the prepared SloretaEngine (identity unchanged)."""
        import brain_sloreta.model as model_mod
        import brain_sloreta.realtime as rt_mod

        # Static: the engine module has no model-preparation dependency.
        source_code = inspect.getsource(rt_mod)
        assert "brain_sloreta.model" not in source_code
        assert "prepare_anatomy" not in source_code
        assert "prepare_forward" not in source_code
        assert "prepare_inverse" not in source_code

        # Behavioral: any attempt to rebuild would blow up immediately.
        def boom(*_args, **_kwargs):
            raise AssertionError("model preparation inside the real-time loop")

        monkeypatch.setattr(model_mod, "prepare_anatomy", boom)
        monkeypatch.setattr(model_mod, "prepare_forward", boom)
        monkeypatch.setattr(model_mod, "prepare_inverse", boom)

        source = FakeSource()
        engine = make_engine(unit_engine, source)
        try:
            source.offer(sub_eeg(full_18, 0, WINDOW_N))
            engine.start()
            results = collect_results(engine, 1, timeout=30.0)
            assert len(results) == 1
            assert results[0].status == "ok"
            assert engine.sloreta is unit_engine
        finally:
            engine.close()


# ---------------------------------------------------------------------------
# 16–18, output contract
# ---------------------------------------------------------------------------


class TestOutput:
    def test_source_estimate_finite(self, unit_engine, full_18) -> None:
        """#16 Every produced source estimate is finite."""
        source = FakeSource()
        engine = make_engine(unit_engine, source)
        try:
            source.offer(sub_eeg(full_18, 0, WINDOW_N + UPDATE_N))
            engine.start()
            results = collect_results(engine, 2, timeout=30.0)
            assert len(results) == 2
            for r in results:
                assert r.source_estimate is not None
                assert np.isfinite(r.source_estimate).all()
        finally:
            engine.close()

    def test_source_shape_matches_sloreta(self, unit_engine, full_18) -> None:
        """#17 Output stays (8196, 1000) — compatible with Phases 5–7."""
        source = FakeSource()
        engine = make_engine(unit_engine, source)
        try:
            source.offer(sub_eeg(full_18, 0, WINDOW_N))
            engine.start()
            results = collect_results(engine, 1, timeout=30.0)
            assert len(results) == 1
            estimate = results[0].source_estimate
            assert estimate is not None
            assert estimate.shape == (N_SOURCES, WINDOW_N)
            assert results[0].times is not None
            assert results[0].times.shape == (WINDOW_N,)
        finally:
            engine.close()

    def test_result_fields_and_timings_complete(
        self, unit_engine, full_18
    ) -> None:
        """Structured output: identity, source summary, timing breakdown."""
        source = FakeSource()
        engine = make_engine(unit_engine, source)
        try:
            source.offer(sub_eeg(full_18, 0, WINDOW_N + UPDATE_N))
            engine.start()
            results = collect_results(engine, 2, timeout=30.0)
            assert len(results) == 2
            for r in results:
                assert r.status == "ok"
                assert r.error is None
                assert r.summary is not None
                assert {"max", "mean", "argmax_source"} <= set(r.summary)
                assert 0 <= r.summary["argmax_source"] < N_SOURCES
                t = r.timings
                for value in (
                    t.receive_s,
                    t.buffer_s,
                    t.preprocess_s,
                    t.sloreta_s,
                    t.total_scientific_s,
                    t.end_to_end_s,
                ):
                    assert value >= 0.0
                assert t.total_scientific_s == pytest.approx(
                    t.preprocess_s + t.sloreta_s, abs=1e-12
                )
            stats = engine.stats
            assert stats.n_updates == 2
            assert stats.n_errors == 0
            assert stats.first_result_latency_s is not None
            assert stats.first_result_latency_s > 0.0
            assert stats.mean_total_scientific_s > 0.0
        finally:
            engine.close()

    def test_deterministic_repeated_results(self, unit_engine, full_18) -> None:
        """#18 Same samples in → scientifically identical estimates out."""
        runs = []
        for _ in range(2):
            source = FakeSource()
            engine = make_engine(unit_engine, source)
            try:
                source.offer(sub_eeg(full_18, 0, WINDOW_N + UPDATE_N))
                engine.start()
                results = collect_results(engine, 2, timeout=30.0)
                assert len(results) == 2
                runs.append(results)
            finally:
                engine.close()
        for a, b in zip(runs[0], runs[1]):
            assert a.start_sample == b.start_sample
            assert np.allclose(
                a.source_estimate, b.source_estimate, rtol=1e-9, atol=1e-12
            )


# ---------------------------------------------------------------------------
# LSL integration: real local recordings through the Phase 7 replay path
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def recorded_engine():
    """Prepared 32-channel sLORETA engine for the local recordings."""
    from brain_sloreta.model import prepare_anatomy
    from brain_sloreta.recordings import prepare_recorded_pipeline

    config = default_config()
    anatomy = prepare_anatomy(config)
    probe = load_segment(REFERENCE_RECORDING, 0, WINDOW_N)
    report = analyze_eeg(probe, config, montage_name="standard_1020")
    assert report.ok, report.issues
    engine, _geometry = prepare_recorded_pipeline(anatomy, report, config)
    return engine


@pytest.fixture(scope="module")
def recorded_segment_1000() -> CommonEEG:
    return load_segment(REFERENCE_RECORDING, 0, WINDOW_N)


def collect_lsl_results(
    segment: CommonEEG,
    sloreta: SloretaEngine,
    expected: int,
    timeout: float = 90.0,
) -> tuple[list, object]:
    """Replay ``segment`` through LSL and run the realtime engine on it.

    Returns ``(results, engine)``; everything (outlet, receiver, engine)
    is closed before returning — no orphaned LSL streams.
    """
    from brain_sloreta.lsl_replay import (
        LSLReceiver,
        ReplayOutlet,
        perform_handshake,
        resolve_replay_stream,
    )

    source_id = f"test-realtime8-{uuid.uuid4().hex[:12]}"
    outlet = ReplayOutlet(segment, source_id=source_id, speed=0.0)
    receiver = None
    engine = None
    results: list = []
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
        deadline = time.perf_counter() + timeout
        while len(results) < expected and time.perf_counter() < deadline:
            remaining = deadline - time.perf_counter()
            result = engine.wait_for_result(timeout=max(0.05, remaining))
            if result is not None:
                results.append(result)
        return results, engine
    finally:
        if engine is not None:
            engine.close()
        outlet.close()
        if receiver is not None:
            receiver.close()


def expected_windows(n_samples: int) -> int:
    if n_samples < WINDOW_N:
        return 0
    return (n_samples - WINDOW_N) // UPDATE_N + 1


class TestLslIntegration:
    """Real recordings → Phase 7 LSL replay → realtime engine."""

    def test_lsl_first_result_and_schedule(self, recorded_engine) -> None:
        """Through real LSL: first result at 1000 samples, then +125."""
        n = WINDOW_N + 2 * UPDATE_N  # 1250 → 3 windows
        segment = load_segment("eyeblinknishant", 500, n)
        results, engine = collect_lsl_results(segment, recorded_engine, 3)
        try:
            assert len(results) == 3, (
                f"expected 3 results, got {len(results)} "
                f"(error={engine.error!r})"
            )
            assert engine.error is None
            assert [r.sequence for r in results] == [0, 1, 2]
            assert [r.start_sample for r in results] == [0, 125, 250]
            for r in results:
                assert r.n_samples == WINDOW_N
                assert r.status == "ok"
                assert r.source_estimate is not None
                assert r.source_estimate.shape == (N_SOURCES, WINDOW_N)
                assert np.isfinite(r.source_estimate).all()
            assert engine.stats.windows_skipped == 0
            assert engine.stats.n_errors == 0
        finally:
            pass  # cleanup is handled inside collect_lsl_results

    def test_lsl_channel_order_and_metadata(self, recorded_engine) -> None:
        """Through real LSL: channel order and stream metadata preserved."""
        segment = load_segment("eyeblinknishant", 500, WINDOW_N)
        results, engine = collect_lsl_results(segment, recorded_engine, 1)
        assert len(results) == 1
        meta = engine.stream_metadata
        assert meta is not None
        assert meta.ch_names == segment.ch_names  # exact GLACS-32 order
        assert len(meta.ch_names) == 32
        assert meta.ch_types == segment.ch_types
        assert meta.sfreq == segment.sfreq
        assert meta.reference == segment.reference
        assert meta.coordinate_frame == segment.coordinate_frame
        assert dict(meta.device_metadata) == dict(segment.device_metadata)

    def test_lsl_timestamps_monotonic(self, recorded_engine) -> None:
        """Through real LSL: window stamps are monotonic with 250 ms steps."""
        n = WINDOW_N + 2 * UPDATE_N
        segment = load_segment("eyeblinknishant", 500, n)
        results, _engine = collect_lsl_results(segment, recorded_engine, 3)
        assert len(results) == 3
        for r in results:
            assert r.window_start_time < r.window_end_time
            span = r.window_end_time - r.window_start_time
            assert span == pytest.approx((WINDOW_N - 1) / SFREQ, abs=1e-3)
        for prev, cur in zip(results, results[1:]):
            step = cur.window_start_time - prev.window_start_time
            assert step == pytest.approx(UPDATE_N / SFREQ, abs=1e-3)

    def test_lsl_deterministic_two_runs(self, recorded_engine) -> None:
        """#18 Two LSL replays of the same segment → repeatable estimates."""
        n = WINDOW_N + UPDATE_N  # 1125 → 2 windows
        segment = load_segment("eyeblinknishant", 500, n)
        runs = []
        for _ in range(2):
            results, engine = collect_lsl_results(segment, recorded_engine, 2)
            assert len(results) == 2, f"error={engine.error!r}"
            runs.append(results)
        for a, b in zip(runs[0], runs[1]):
            assert a.start_sample == b.start_sample
            assert np.allclose(
                a.source_estimate, b.source_estimate, rtol=1e-9, atol=1e-12
            )


# ---------------------------------------------------------------------------
# Memory: bounded result queue (low-RAM machines)
# ---------------------------------------------------------------------------


class TestResultQueueBounds:
    def test_default_and_engine_queue_hold_at_most_four(
        self, unit_engine, full_18
    ) -> None:
        """Each queued result is ~65 MB (8196x1000 float64): cap at 4."""
        from brain_sloreta.realtime import DEFAULT_RESULT_QUEUE_SIZE

        assert DEFAULT_RESULT_QUEUE_SIZE == 4
        engine = make_engine(unit_engine, FakeSource())
        try:
            assert engine._results.maxsize == DEFAULT_RESULT_QUEUE_SIZE  # noqa: SLF001
        finally:
            engine.close()
