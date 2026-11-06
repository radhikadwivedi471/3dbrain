"""Phase 9.5 tests: consumer queue draining and in-place cortex updates.

Covers the two performance-only changes:

* ``RealtimeCortexBridge`` drains the engine result queue it does not need
  (the callback already carries the newest estimate), so completed
  ``WindowResult`` objects are released instead of retained.
* ``CortexViewer`` updates the existing MNE mesh overlay scalars in place
  after the first frame instead of rebuilding the data layers with
  ``remove_data`` + ``add_data`` every frame.

Scientific behaviour is unchanged: the same reduced 1D source vector is
consumed, the same 8196-source vertex mapping is verified, and both
hemispheres still receive the same smoothed values.
"""

from __future__ import annotations

import gc
import threading
import weakref

import numpy as np
import pytest

from brain_sloreta.realtime import TimingBreakdown, WindowResult
from brain_sloreta.visualization import (
    HEMI_SOURCES,
    TOTAL_SOURCES,
    CortexViewer,
    RealtimeCortexBridge,
    VisualizationConfig,
    VisualizationError,
    VisualizationTimings,
)


# ---------------------------------------------------------------------------
# Lightweight stubs (queue tests do not need MNE/VTK)
# ---------------------------------------------------------------------------


class _FakeViewer:
    """Minimal viewer used by the bridge tests (no VTK work)."""

    def __init__(self) -> None:
        self.updates: list[np.ndarray] = []
        self.dropped = 0
        self.latency = 0.0
        self.closed = False

    def update(self, source_data) -> VisualizationTimings:
        arr = getattr(source_data, "source_estimate", source_data)
        self.updates.append(np.array(arr, copy=True))
        return VisualizationTimings(
            received_perf=0.0,
            reduction_time_s=0.0,
            update_time_s=0.0,
            total_render_s=0.0,
        )

    def note_dropped(self, count: int = 1) -> None:
        self.dropped += int(count)

    def note_latency(self, latency_s: float) -> None:
        self.latency += float(latency_s)

    def close(self) -> None:
        self.closed = True


class _FakeEngine:
    """Minimal engine exposing the queue API the bridge consumes."""

    def __init__(self) -> None:
        self.queued: list[WindowResult] = []
        self.drain_calls = 0

    def drain_results(self) -> list[WindowResult]:
        self.drain_calls += 1
        out = self.queued
        self.queued = []
        return out


def _breakdown() -> TimingBreakdown:
    return TimingBreakdown(
        receive_s=0.0,
        buffer_s=0.0,
        preprocess_s=0.0,
        sloreta_s=0.0,
        total_scientific_s=0.0,
        end_to_end_s=0.0,
    )


def _result(value: float, sequence: int = 0, size: int = 64) -> WindowResult:
    estimate = np.full((size, 8), float(value), dtype=float)
    return WindowResult(
        sequence=sequence,
        start_sample=sequence * 125,
        end_sample=sequence * 125 + 1000,
        window_start_time=float(sequence) * 0.25,
        window_end_time=float(sequence) * 0.25 + 2.0,
        n_samples=1000,
        source_estimate=estimate,
        times=np.arange(8.0),
        summary={"max": float(estimate.max())},
        source_rr=None,
        timings=_breakdown(),
        vertices=None,
    )


def _produce(engine: _FakeEngine, bridge: RealtimeCortexBridge, result) -> None:
    """Mimic RealtimeEngine._emit: queue then callback (in that order)."""
    engine.queued.append(result)
    bridge.on_result(result)


# ---------------------------------------------------------------------------
# 1. Consumer queue draining / bounded memory
# ---------------------------------------------------------------------------


class TestResultConsumption:
    def test_pump_drains_queue_and_releases_processed_results(self):
        engine = _FakeEngine()
        sink = _FakeViewer()
        bridge = RealtimeCortexBridge(sink, engine=engine)

        refs: list[weakref.ref] = []
        for i in range(25):
            result = _result(float(i), sequence=i)
            refs.append(weakref.ref(result))
            _produce(engine, bridge, result)

        assert engine.queued, "precondition: results are queued"
        assert bridge.pending_count == 1

        timings = bridge.pump()
        assert timings is not None
        assert engine.queued == []
        assert engine.drain_calls >= 1
        assert bridge.drained_count == 25
        assert bridge.pending_count == 0
        # Latest-only: only the newest estimate was rendered.
        assert len(sink.updates) == 1
        assert np.all(sink.updates[0] == 24.0)

        del result
        gc.collect()
        alive = [ref for ref in refs if ref() is not None]
        # Only the most recently pumped result may be retained (bounded).
        assert len(alive) == 1

    def test_continuous_production_and_consumption_is_bounded(self):
        engine = _FakeEngine()
        sink = _FakeViewer()
        bridge = RealtimeCortexBridge(sink, engine=engine)

        refs: list[weakref.ref] = []
        for i in range(100):
            result = _result(float(i), sequence=i)
            refs.append(weakref.ref(result))
            _produce(engine, bridge, result)
            bridge.pump()
            # The consumer must never let the queue accumulate.
            assert engine.queued == []
            assert bridge.pending_count == 0

        assert len(sink.updates) == 100
        del result
        gc.collect()
        # At most the last rendered result remains referenced by the bridge.
        assert len([ref for ref in refs if ref() is not None]) <= 1
        assert bridge.drained_count == 100

    def test_latest_only_survives_engine_attach(self):
        engine = _FakeEngine()
        sink = _FakeViewer()
        bridge = RealtimeCortexBridge(sink)
        bridge.attach_engine(engine)

        for i in range(3):
            _produce(engine, bridge, _result(float(i), sequence=i))
        assert bridge.dropped_count == 2
        assert sink.dropped == 2

        bridge.pump()
        assert len(sink.updates) == 1
        assert np.all(sink.updates[0] == 2.0)
        assert engine.queued == []
        assert bridge.drained_count == 3

    def test_stop_releases_pending_and_queued_results(self):
        engine = _FakeEngine()
        sink = _FakeViewer()
        bridge = RealtimeCortexBridge(sink, engine=engine)
        refs: list[weakref.ref] = []
        for i in range(5):
            result = _result(float(i), sequence=i)
            refs.append(weakref.ref(result))
            _produce(engine, bridge, result)

        bridge.stop()
        assert bridge.pending_count == 0
        assert engine.queued == []
        assert sink.updates == []
        del result
        gc.collect()
        assert [ref for ref in refs if ref() is not None] == []

    def test_detached_consumer_does_not_drain(self):
        engine = _FakeEngine()
        sink = _FakeViewer()
        bridge = RealtimeCortexBridge(sink)
        _produce(engine, bridge, _result(1.0))
        bridge.pump()
        # No engine attached: queue ownership stays with the engine caller.
        assert len(engine.queued) == 1
        assert bridge.drained_count == 0


# ---------------------------------------------------------------------------
# 2. In-place mesh updates (real MNE Brain, offscreen)
# ---------------------------------------------------------------------------


def _window_result_viewer(viewer: CortexViewer, values: np.ndarray, sequence: int):
    lh_vertno, rh_vertno = viewer.hemisphere_vertices
    return WindowResult(
        sequence=sequence,
        start_sample=sequence * 125,
        end_sample=sequence * 125 + 1000,
        window_start_time=float(sequence) * 0.25,
        window_end_time=float(sequence) * 0.25 + 2.0,
        n_samples=1000,
        source_estimate=np.asarray(values, dtype=float),
        times=np.linspace(0.0, 2.0, 1),
        summary=None,
        source_rr=None,
        timings=_breakdown(),
        vertices=(lh_vertno.copy(), rh_vertno.copy()),
    )


@pytest.fixture
def offscreen_config() -> VisualizationConfig:
    return VisualizationConfig(
        subject="fsaverage",
        surf="inflated",
        hemi="both",
        colormap="viridis",
        smoothing_steps=3,
        reduction="rms",
        offscreen=True,
    )


@pytest.fixture
def viewer(anatomy, offscreen_config):
    v = CortexViewer(config=offscreen_config, src=anatomy.src)
    try:
        yield v
    finally:
        v.close()


class TestInPlaceMeshUpdate:
    def test_first_update_full_then_in_place(self, viewer):
        brain = viewer.brain
        assert brain is not None

        viewer.update(np.full(TOTAL_SOURCES, 0.5))
        assert viewer.full_updates == 1
        assert viewer.in_place_updates == 0
        assert viewer.using_in_place

        viewer.update(np.full(TOTAL_SOURCES, 1.5))
        viewer.update(np.full(TOTAL_SOURCES, 2.5))
        assert viewer.full_updates == 1
        assert viewer.in_place_updates == 2
        assert viewer.brain is brain
        assert len(brain._actors.get("data", [])) == 2

    def test_in_place_does_not_remove_or_add_data(self, viewer, monkeypatch):
        brain = viewer.brain
        assert brain is not None
        viewer.update(np.random.default_rng(11).uniform(1.0, 2.0, TOTAL_SOURCES))

        def _forbidden(*args, **kwargs):  # pragma: no cover - must not run
            raise AssertionError("legacy remove_data/add_data used")

        monkeypatch.setattr(brain, "remove_data", _forbidden)
        monkeypatch.setattr(brain, "add_data", _forbidden)
        before_lh = brain._data["lh"]["array"].copy()
        viewer.update(np.random.default_rng(12).uniform(3.0, 4.0, TOTAL_SOURCES))
        viewer.update(np.random.default_rng(13).uniform(5.0, 6.0, TOTAL_SOURCES))

        assert viewer.in_place_updates == 2
        assert len(brain._actors.get("data", [])) == 2
        assert not np.array_equal(before_lh, brain._data["lh"]["array"])

    def test_in_place_preserves_vertices_layers_and_finite_values(self, viewer):
        brain = viewer.brain
        assert brain is not None
        lh_vertno, rh_vertno = viewer.hemisphere_vertices
        rng = np.random.default_rng(21)

        values_a = rng.uniform(0.0, 1.0, TOTAL_SOURCES)
        values_b = rng.uniform(2.0, 3.0, TOTAL_SOURCES)
        first = viewer.update(_window_result_viewer(viewer, values_a, 0))
        second = viewer.update(_window_result_viewer(viewer, values_b, 1))

        assert first.vertices_verified and second.vertices_verified
        assert viewer.in_place_updates == 1
        assert np.array_equal(brain._data["lh"]["vertices"], lh_vertno)
        assert np.array_equal(brain._data["rh"]["vertices"], rh_vertno)
        assert len(brain._actors.get("data", [])) == 2

        lh_scalars = brain._layered_meshes["lh"]._overlays["data"]._scalars
        rh_scalars = brain._layered_meshes["rh"]._overlays["data"]._scalars
        assert lh_scalars.shape == rh_scalars.shape
        assert np.isfinite(lh_scalars).all() and np.isfinite(rh_scalars).all()
        # Both hemispheres actually changed between the two frames.
        assert not np.array_equal(
            brain._data["lh"]["array"], brain._data["rh"]["array"]
        )

    def test_in_place_matches_legacy_mesh_values(self, anatomy, offscreen_config):
        rng = np.random.default_rng(31)
        frame_a = rng.uniform(0.1, 1.0, TOTAL_SOURCES)
        frame_b = rng.uniform(2.0, 5.0, TOTAL_SOURCES)

        legacy = CortexViewer(config=offscreen_config, src=anatomy.src)
        try:
            legacy.update(frame_a)
            legacy.update(frame_b)  # full remove/add path on purpose
            legacy_brain = legacy.brain
            assert legacy_brain is not None
            legacy_lims = (
                legacy_brain._data["fmin"],
                legacy_brain._data["fmid"],
                legacy_brain._data["fmax"],
            )
            legacy_ctable = np.array(legacy_brain._data["ctable"])
            legacy_scalars = {
                hemi: np.array(
                    legacy_brain._layered_meshes[hemi]._overlays["data"]._scalars
                )
                for hemi in ("lh", "rh")
            }
        finally:
            legacy.close()

        optimized = CortexViewer(config=offscreen_config, src=anatomy.src)
        try:
            optimized.update(frame_a)
            optimized.update(frame_b)  # in-place path
            assert optimized.in_place_updates == 1
            optimized_brain = optimized.brain
            assert optimized_brain is not None
            optimized_lims = (
                optimized_brain._data["fmin"],
                optimized_brain._data["fmid"],
                optimized_brain._data["fmax"],
            )
            assert optimized_lims == legacy_lims
            assert np.array_equal(
                np.array(optimized_brain._data["ctable"]), legacy_ctable
            )
            for hemi in ("lh", "rh"):
                np.testing.assert_array_equal(
                    optimized_brain._layered_meshes[hemi]
                    ._overlays["data"]
                    ._scalars,
                    legacy_scalars[hemi],
                )
        finally:
            optimized.close()

    def test_in_place_update_rejected_off_render_thread(self, viewer):
        viewer.update(np.ones(TOTAL_SOURCES))
        errors: list[BaseException] = []

        def _worker() -> None:
            try:
                viewer.update(np.ones(TOTAL_SOURCES) * 2.0)
            except BaseException as exc:  # pragma: no cover - defensive
                errors.append(exc)

        thread = threading.Thread(target=_worker)
        thread.start()
        thread.join(timeout=10.0)
        assert len(errors) == 1
        assert isinstance(errors[0], VisualizationError)
        assert "GUI/rendering thread" in str(errors[0])
        # The persistent viewer is still usable on the render thread.
        viewer.update(np.ones(TOTAL_SOURCES) * 3.0)
        assert viewer.in_place_updates == 1

    def test_in_place_close_is_clean(self, viewer):
        viewer.update(np.ones(TOTAL_SOURCES))
        viewer.update(np.ones(TOTAL_SOURCES) * 2.0)
        brain = viewer.brain
        viewer.close()
        assert viewer.is_closed
        assert viewer.brain is None
        assert not viewer.using_in_place
        assert len(brain._actors.get("data", [])) == 2  # original Brain released
