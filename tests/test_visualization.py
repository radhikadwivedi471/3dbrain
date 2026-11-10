"""Phase 9 tests: 3D cortex visualization on the local fsaverage surface.

Coverage map (Phase 9 requirements):

1.  Viewer initializes from the local fsaverage data ............ init tests
2.  Both hemispheres present ................................... init tests
3.  Existing 8196-source output accepted ........................ mapping tests
4.  Source-vector dimensionality validated ...................... mapping tests
5.  Source-to-vertex mapping correct ............................ mapping tests
6.  Invalid source-vector sizes fail clearly .................... mapping tests
7.  Finite source estimates displayed ........................... mapping tests
8.  Repeated updates reuse ONE Brain (no accumulation) .......... persistence tests
9.  Viewer closes cleanly ....................................... lifecycle tests
10. Visualization does not run model prep/sLORETA/EEG ........... isolation tests
11. Latest-result scheduling (no unlimited backlog) ............. bridge tests
12. Renderer state recovers after invalid input ................. state tests
13. Callback/thread safety (VTK only on the creating thread) .... bridge tests

Vertex correspondence is verified against the *actual* ``stc.vertices``
returned by ``apply_inverse`` (see ``test_real_estimate_vertices_*``), not
against an assumed row order.
"""

from __future__ import annotations

import ast
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from brain_sloreta.realtime import TimingBreakdown, WindowResult
from brain_sloreta.sloreta import SourceWindow
from brain_sloreta.visualization import (
    CLIM_REFRESH_FRAMES,
    HEMI_SOURCES,
    TOTAL_SOURCES,
    ClimSpec,
    CortexViewer,
    RealtimeCortexBridge,
    ViewerState,
    VisualizationConfig,
    VisualizationError,
    VisualizationTimings,
    _percentile_limits,
    parse_clim,
    reduce_source_window,
    resolve_local_subjects_dir,
    resolve_source_spaces,
)


# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------


def _timestamp_breakdown() -> TimingBreakdown:
    return TimingBreakdown(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


def _window_result(
    estimate: np.ndarray,
    vertices=None,
    *,
    sequence: int = 0,
    status: str = "ok",
    error: str | None = None,
) -> WindowResult:
    estimate = np.asarray(estimate, dtype=float)
    n_times = estimate.shape[1] if estimate.ndim == 2 else 1
    return WindowResult(
        sequence=sequence,
        start_sample=sequence * 125,
        end_sample=sequence * 125 + 1000,
        window_start_time=float(sequence) * 0.25,
        window_end_time=float(sequence) * 0.25 + 2.0,
        n_samples=1000,
        source_estimate=estimate,
        times=np.linspace(0.0, 2.0, n_times),
        summary={"max": float(np.max(estimate))},
        source_rr=None,
        timings=_timestamp_breakdown(),
        status=status,
        error=error,
        vertices=vertices,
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
    """Offscreen viewer; closed after each test."""
    v = CortexViewer(config=offscreen_config, src=anatomy.src)
    try:
        yield v
    finally:
        v.close()


@pytest.fixture(scope="module")
def real_estimate(forward_result, forward_cache_config):
    """One real sLORETA estimate (18-ch pipeline) with actual vertices."""
    from brain_sloreta.model import prepare_inverse
    from brain_sloreta.sloreta import SloretaEngine

    inverse = prepare_inverse(
        forward_result, forward_cache_config, use_cache=True
    )
    engine = SloretaEngine(inverse, forward_cache_config)
    rng = np.random.default_rng(2026)
    data = rng.normal(0.0, 1e-5, size=(len(engine.ch_names), 1000))
    return engine.estimate_window(data), inverse


# ---------------------------------------------------------------------------
# 1-2. Initialization
# ---------------------------------------------------------------------------


class TestInitialization:
    def test_local_subjects_dir_used(self):
        resolved = resolve_local_subjects_dir()
        assert resolved.is_dir()
        assert (resolved / "fsaverage" / "surf" / "lh.inflated").is_file()
        assert (resolved / "fsaverage" / "surf" / "rh.inflated").is_file()

    def test_invalid_explicit_subjects_dir_raises(self, tmp_path):
        with pytest.raises(VisualizationError, match="does not contain 'fsaverage'"):
            resolve_local_subjects_dir(tmp_path)

    def test_viewer_initializes_offscreen(self, viewer):
        assert viewer.state == ViewerState.READY
        assert not viewer.is_closed
        assert viewer.brain is not None
        assert viewer.subjects_dir.is_dir()

    def test_both_hemispheres_configured(self, viewer):
        assert viewer.hemispheres == ("lh", "rh")
        assert viewer.brain.hemis == ("lh", "rh")

    def test_both_hemispheres_receive_data(self, viewer):
        viewer.update(np.linspace(0.0, 2.0, TOTAL_SOURCES))
        data_actors = viewer.brain._actors.get("data", [])
        assert len(data_actors) == 2, "expected one data layer per hemisphere"
        assert set(viewer.brain.data) >= {"lh", "rh"}


# ---------------------------------------------------------------------------
# 3-7. Mapping, dimensions, finiteness
# ---------------------------------------------------------------------------


class TestMappingAndValidation:
    def test_accepts_8196_scalar_vector(self, viewer):
        timings = viewer.update(np.linspace(0.0, 1.0, TOTAL_SOURCES))
        assert isinstance(timings, VisualizationTimings)
        assert timings.update_time_s > 0.0
        assert viewer.stats.n_updates == 1

    def test_accepts_8196_by_1000_window(self, viewer):
        data = np.random.default_rng(0).uniform(0.1, 1.0, (TOTAL_SOURCES, 1000))
        timings = viewer.update(data)
        assert isinstance(timings, VisualizationTimings)
        assert timings.vertices_verified is False  # raw arrays have no metadata
        assert viewer.stats.n_updates == 1

    def test_hemisphere_vertices_are_source_space_vertno(self, viewer, anatomy):
        lh, rh = viewer.hemisphere_vertices
        np.testing.assert_array_equal(lh, anatomy.src[0]["vertno"])
        np.testing.assert_array_equal(rh, anatomy.src[1]["vertno"])
        assert lh.shape == (HEMI_SOURCES,)
        assert rh.shape == (HEMI_SOURCES,)
        # oct6 sampling uses the same vertex numbering on both hemispheres,
        # so the numeric arrays coincide; the hemi assignment (not the
        # numbers) is what separates them — the viewer always passes
        # hemi="lh"/"rh" with the matching per-hemisphere array.
        assert np.all(np.diff(lh) > 0) and np.all(np.diff(rh) > 0)
        assert lh.min() >= 0 and rh.max() < 163842

    def test_source_rows_match_anatomical_positions(self, anatomy, forward_result):
        """Row i of the estimate belongs to the same anatomical location
        as ``src[hemi]['rr'][vertno][i]`` (positions from the forward)."""
        src = anatomy.src
        rr = forward_result.lead_field.source_rr
        lh_pos = np.asarray(src[0]["rr"][src[0]["vertno"]], dtype=float)
        rh_pos = np.asarray(src[1]["rr"][src[1]["vertno"]], dtype=float)
        np.testing.assert_allclose(lh_pos, rr[:HEMI_SOURCES], atol=1e-12)
        np.testing.assert_allclose(rh_pos, rr[HEMI_SOURCES:], atol=1e-12)

    def test_real_estimate_vertices_match_source_space(self, real_estimate, anatomy):
        source_window, _inverse = real_estimate
        assert source_window.vertices is not None
        lh, rh = source_window.vertices
        np.testing.assert_array_equal(lh, anatomy.src[0]["vertno"])
        np.testing.assert_array_equal(rh, anatomy.src[1]["vertno"])

    def test_real_estimate_accepted_with_verified_vertices(
        self, viewer, real_estimate
    ):
        source_window, _inverse = real_estimate
        timings = viewer.update(source_window)
        assert timings.vertices_verified is True
        assert viewer.stats.n_updates == 1

    def test_window_result_with_verified_vertices_accepted(
        self, viewer, real_estimate
    ):
        source_window, _inverse = real_estimate
        result = _window_result(source_window.data, source_window.vertices)
        timings = viewer.update(result)
        assert timings.vertices_verified is True
        assert viewer.stats.n_updates == 1

    def test_mismatched_vertices_rejected(self, viewer, real_estimate):
        source_window, _inverse = real_estimate
        lh, rh = source_window.vertices
        bad = (lh[::-1].copy(), rh.copy())  # reversed left-hemisphere order
        result = _window_result(source_window.data, bad)
        with pytest.raises(VisualizationError, match="do not match"):
            viewer.update(result)
        assert viewer.state == ViewerState.READY
        assert viewer.stats.n_errors == 1

    def test_permuted_vertices_rejected(self, viewer, real_estimate):
        source_window, _inverse = real_estimate
        lh, rh = source_window.vertices
        permuted = (lh[np.random.default_rng(7).permutation(lh.size)], rh)
        result = _window_result(source_window.data, permuted)
        with pytest.raises(VisualizationError, match="do not match"):
            viewer.update(result)

    def test_wrong_vertex_shape_rejected(self, viewer, real_estimate):
        source_window, _inverse = real_estimate
        lh, rh = source_window.vertices
        result = _window_result(source_window.data, (lh[:-1], rh))
        with pytest.raises(VisualizationError, match="shape"):
            viewer.update(result)

    def test_rejects_wrong_row_count(self, viewer):
        with pytest.raises(VisualizationError, match="Expected array with 8196 rows"):
            viewer.update(np.ones((100, 1000)))
        assert viewer.state == ViewerState.READY

    def test_rejects_wrong_1d_size(self, viewer):
        with pytest.raises(VisualizationError, match="Expected 1D vector of length 8196"):
            viewer.update(np.ones(5000))
        assert viewer.state == ViewerState.READY

    def test_rejects_3d_array(self, viewer):
        with pytest.raises(VisualizationError, match="Expected 1D or 2D"):
            viewer.update(np.ones((TOTAL_SOURCES, 10, 2)))
        assert viewer.state == ViewerState.READY

    def test_rejects_non_finite(self, viewer):
        data = np.ones(TOTAL_SOURCES)
        data[42] = np.nan
        with pytest.raises(VisualizationError, match="non-finite"):
            viewer.update(data)
        assert viewer.state == ViewerState.READY

        data[42] = np.inf
        with pytest.raises(VisualizationError, match="non-finite"):
            viewer.update(data)
        assert viewer.state == ViewerState.READY
        assert viewer.stats.n_errors == 2

    def test_window_result_without_estimate_rejected(self, viewer):
        result = _window_result(np.ones(TOTAL_SOURCES))
        result = WindowResult(
            sequence=result.sequence,
            start_sample=result.start_sample,
            end_sample=result.end_sample,
            window_start_time=result.window_start_time,
            window_end_time=result.window_end_time,
            n_samples=result.n_samples,
            source_estimate=None,
            times=None,
            summary=None,
            source_rr=None,
            timings=result.timings,
            status="error",
            error="sLORETA failed",
            vertices=None,
        )
        with pytest.raises(VisualizationError, match="no source estimate"):
            viewer.update(result)
        assert viewer.state == ViewerState.READY

    def test_recovers_after_invalid_input(self, viewer):
        with pytest.raises(VisualizationError):
            viewer.update(np.ones(10))
        assert viewer.state == ViewerState.READY
        viewer.update(np.ones(TOTAL_SOURCES))
        assert viewer.state == ViewerState.READY
        assert viewer.stats.n_updates == 1


class TestReduction:
    def test_rms(self):
        data = np.zeros((TOTAL_SOURCES, 2))
        data[:, 0] = 3.0
        data[:, 1] = 4.0
        np.testing.assert_allclose(
            reduce_source_window(data, "rms"), np.sqrt(12.5)
        )

    def test_mean(self):
        data = np.zeros((TOTAL_SOURCES, 2))
        data[:, 0] = 2.0
        data[:, 1] = 4.0
        np.testing.assert_allclose(reduce_source_window(data, "mean"), 3.0)

    def test_peak(self):
        data = np.zeros((TOTAL_SOURCES, 3))
        data[:, 0], data[:, 1], data[:, 2] = 1.0, 5.0, 2.0
        np.testing.assert_allclose(reduce_source_window(data, "peak"), 5.0)

    def test_latest(self):
        data = np.zeros((TOTAL_SOURCES, 3))
        data[:, 0], data[:, 1], data[:, 2] = 1.0, 2.0, 9.0
        np.testing.assert_allclose(reduce_source_window(data, "latest"), 9.0)

    def test_unknown_raises(self):
        with pytest.raises(VisualizationError, match="Unsupported reduction"):
            reduce_source_window(np.ones((TOTAL_SOURCES, 5)), "nope")

    def test_scalar_identity(self):
        vec = np.linspace(0.0, 1.0, TOTAL_SOURCES)
        np.testing.assert_array_equal(reduce_source_window(vec), vec)


# ---------------------------------------------------------------------------
# 8. One persistent Brain, no accumulation
# ---------------------------------------------------------------------------


class TestPersistentViewer:
    def test_same_brain_reused(self, viewer):
        initial = viewer.brain
        for _ in range(5):
            viewer.update(np.random.default_rng(1).uniform(0.1, 1.0, TOTAL_SOURCES))
            assert viewer.brain is initial
        assert viewer.stats.n_updates == 5

    def test_no_actor_accumulation(self, viewer):
        for _ in range(3):
            viewer.update(np.random.default_rng(2).uniform(0.1, 1.0, TOTAL_SOURCES))
        stable = len(viewer.brain._actors.get("data", []))
        for _ in range(7):
            viewer.update(np.random.default_rng(3).uniform(0.1, 1.0, TOTAL_SOURCES))
        final = len(viewer.brain._actors.get("data", []))
        assert stable == final == 2

    def test_no_new_brain_instances(self, viewer, monkeypatch):
        created: list[int] = []
        original_init = type(viewer).__init__

        def _boom(self, *args, **kwargs):
            created.append(1)
            return original_init(self, *args, **kwargs)

        monkeypatch.setattr(type(viewer), "__init__", _boom)
        for _ in range(3):
            viewer.update(np.ones(TOTAL_SOURCES))
        assert created == []


# ---------------------------------------------------------------------------
# 9. Lifecycle
# ---------------------------------------------------------------------------


class TestLifecycle:
    def test_clean_close(self, viewer):
        viewer.close()
        assert viewer.is_closed
        assert viewer.state == ViewerState.CLOSED
        assert viewer.brain is None

    def test_repeated_close(self, viewer):
        viewer.close()
        viewer.close()
        assert viewer.is_closed

    def test_update_after_close_rejected(self, viewer):
        viewer.close()
        with pytest.raises(VisualizationError, match="Cannot update closed"):
            viewer.update(np.ones(TOTAL_SOURCES))

    def test_context_manager(self, offscreen_config, anatomy):
        with CortexViewer(config=offscreen_config, src=anatomy.src) as v:
            assert v.state == ViewerState.READY
            v.update(np.ones(TOTAL_SOURCES))
        assert v.is_closed

    def test_visualization_timing_isolated(self, viewer):
        timings = viewer.update(np.ones(TOTAL_SOURCES))
        assert timings.total_render_s >= timings.update_time_s
        assert timings.reduction_time_s >= 0.0
        assert viewer.stats.mean_update_s > 0.0
        # Visualization timings are their own objects; the engine's
        # TimingBreakdown never appears here.
        assert not hasattr(timings, "total_scientific_s")


# ---------------------------------------------------------------------------
# 10. Strict isolation from science/acquisition
# ---------------------------------------------------------------------------


class TestIsolation:
    def test_does_not_run_sloreta(self, viewer, monkeypatch):
        calls: list[int] = []
        monkeypatch.setattr(
            "brain_sloreta.sloreta.SloretaEngine.estimate_window",
            lambda *a, **k: calls.append(1),
        )
        monkeypatch.setattr(
            "brain_sloreta.sloreta.preprocess_window",
            lambda *a, **k: calls.append(1),
        )
        viewer.update(np.ones(TOTAL_SOURCES))
        assert calls == []

    def test_does_not_prepare_models(self, viewer, monkeypatch):
        from brain_sloreta import model

        calls: list[str] = []
        for name in (
            "prepare_anatomy",
            "prepare_forward",
            "prepare_inverse",
            "build_forward",
            "build_inverse",
        ):
            monkeypatch.setattr(model, name, lambda *a, _n=name, **k: calls.append(_n))
        monkeypatch.setattr(
            "brain_sloreta.model.fetch_fsaverage_subjects_dir",
            lambda *a, **k: calls.append("fetch"),
        )
        viewer.update(np.ones(TOTAL_SOURCES))
        assert calls == []

    def test_does_not_receive_eeg(self, viewer):
        """Viewer has no EEG/acquisition surface; only estimates are accepted."""
        from brain_sloreta import visualization

        source = Path(visualization.__file__).read_text(encoding="utf-8")
        tree = ast.parse(source)
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module)
            elif isinstance(node, ast.Import):
                imported.update(alias.name for alias in node.names)
        for forbidden in (
            "brain_sloreta.lsl_replay",
            "brain_sloreta.recordings",
            "brain_sloreta.eeg",
            "brain_sloreta.device",
        ):
            assert forbidden not in imported, (
                f"visualization.py must not import {forbidden}"
            )
        # And the viewer exposes no EEG entry point.
        assert not hasattr(viewer, "push_eeg")
        assert not hasattr(viewer, "receive")


# ---------------------------------------------------------------------------
# 11-13. Bridge: latest-only, callback/thread safety, latency
# ---------------------------------------------------------------------------


class TestRealtimeBridge:
    def test_latest_result_replaces_pending(self, viewer):
        bridge = RealtimeCortexBridge(viewer)
        bridge.on_result(np.ones(TOTAL_SOURCES) * 1.0)
        assert bridge.pending_count == 1
        bridge.on_result(np.ones(TOTAL_SOURCES) * 2.0)
        assert bridge.pending_count == 1
        assert bridge.dropped_count == 1
        assert viewer.stats.n_dropped == 1
        bridge.on_result(np.ones(TOTAL_SOURCES) * 3.0)
        assert bridge.dropped_count == 2

        timings = bridge.pump()
        assert timings is not None
        assert viewer.stats.n_updates == 1
        assert bridge.n_pumped == 1
        assert bridge.pending_count == 0
        assert bridge.pump() is None

    def test_pump_renders_newest_only(self, viewer):
        bridge = RealtimeCortexBridge(viewer)
        for value in (1.0, 2.0, 3.0, 4.0):
            bridge.on_result(np.ones(TOTAL_SOURCES) * value)
        bridge.pump()
        assert viewer.stats.n_updates == 1
        assert bridge.dropped_count == 3

    def test_callback_from_worker_thread_does_not_render(self, viewer):
        bridge = RealtimeCortexBridge(viewer)
        errors: list[BaseException] = []

        def _worker() -> None:
            try:
                bridge.on_result(np.ones(TOTAL_SOURCES))
            except BaseException as exc:  # pragma: no cover - defensive
                errors.append(exc)

        thread = threading.Thread(target=_worker)
        thread.start()
        thread.join(timeout=10.0)
        assert not errors
        assert viewer.stats.n_updates == 0  # no VTK work off the GUI thread
        assert bridge.pending_count == 1

        bridge.pump()  # main (rendering) thread
        assert viewer.stats.n_updates == 1

    def test_update_from_foreign_thread_rejected(self, viewer):
        errors: list[BaseException] = []

        def _worker() -> None:
            try:
                viewer.update(np.ones(TOTAL_SOURCES))
            except BaseException as exc:
                errors.append(exc)

        thread = threading.Thread(target=_worker)
        thread.start()
        thread.join(timeout=10.0)
        assert len(errors) == 1
        assert isinstance(errors[0], VisualizationError)
        assert "GUI/rendering thread" in str(errors[0])
        assert viewer.state == ViewerState.READY

    def test_ignores_error_results(self, viewer):
        bridge = RealtimeCortexBridge(viewer)
        bridge.on_result(
            _window_result(
                np.ones(TOTAL_SOURCES),
                status="error",
                error="sLORETA failed",
            )
        )
        assert bridge.pending_count == 0
        assert bridge.pump() is None

    def test_pump_latency_recorded(self, viewer):
        bridge = RealtimeCortexBridge(viewer)
        bridge.on_result(np.ones(TOTAL_SOURCES))
        time.sleep(0.01)
        timings = bridge.pump()
        assert timings is not None
        assert timings.latency_s >= 0.01
        assert bridge.last_timings is timings
        assert viewer.stats.mean_latency_s > 0.0

    def test_bridge_close_closes_viewer(self, viewer):
        bridge = RealtimeCortexBridge(viewer)
        bridge.on_result(np.ones(TOTAL_SOURCES))
        bridge.close()
        assert bridge.pending_count == 0
        assert viewer.is_closed


# ---------------------------------------------------------------------------
# Colour contract: adaptive percentile limits, transparency, colourbar
# ---------------------------------------------------------------------------


def _percentile_viewer_config(**overrides) -> VisualizationConfig:
    options = dict(
        subject="fsaverage",
        surf="pial",
        hemi="both",
        colormap="hot",
        smoothing_steps=3,
        reduction="rms",
        offscreen=True,
        views="dorsal",
        colorbar=True,
        transparent=True,
        clim={"kind": "percentile", "percentiles": [10.0, 60.0, 99.5]},
    )
    options.update(overrides)
    return VisualizationConfig(**options)


class TestClimContract:
    def test_parse_clim_value(self):
        assert parse_clim({"kind": "value", "lims": [0.0, 1.0, 2.0]}) == ClimSpec(
            kind="value", values=(0.0, 1.0, 2.0)
        )

    def test_parse_clim_percentile(self):
        assert parse_clim(
            {"kind": "percentile", "percentiles": [10, 60, 99.5]}
        ) == ClimSpec(kind="percentile", values=(10.0, 60.0, 99.5))

    def test_parse_clim_unset(self):
        assert parse_clim(None) is None

    @pytest.mark.parametrize(
        "clim",
        [
            {"kind": "percentile"},
            {"kind": "value", "lims": [1.0, 2.0]},
            {"kind": "peak", "lims": [0.0, 1.0, 2.0]},
            {"kind": "value", "lims": [2.0, 1.0, 0.0]},
            {"kind": "percentile", "percentiles": [10.0, 10.0, 99.5]},
            {"kind": "percentile", "percentiles": [110.0, 120.0, 130.0]},
            {"kind": "value", "lims": [0.0, 1.0, float("inf")]},
            {"kind": "value", "lims": [0.0, 1.0, "x"]},
            "percentile",
            42,
        ],
    )
    def test_parse_clim_rejects_malformed(self, clim):
        with pytest.raises(VisualizationError):
            parse_clim(clim)

    def test_config_validates_views(self):
        with pytest.raises(VisualizationError, match="camera view"):
            VisualizationConfig(views="sideways")
        assert VisualizationConfig(views="dorsal").views == "dorsal"
        assert tuple(VisualizationConfig(views=["dorsal", "lateral"]).views) == (
            "dorsal",
            "lateral",
        )

    def test_config_rejects_malformed_clim(self):
        with pytest.raises(VisualizationError, match="clim kind"):
            VisualizationConfig(clim={"kind": "peak"})

    def test_percentile_limits_widen_a_flat_window(self):
        lo, mid, hi = _percentile_limits(
            np.zeros(TOTAL_SOURCES), (10.0, 60.0, 99.5)
        )
        assert lo < mid < hi
        assert np.isfinite([lo, mid, hi]).all()


class TestPercentileClim:
    def test_limits_set_on_the_first_frame(self, anatomy):
        viewer = CortexViewer(
            config=_percentile_viewer_config(), src=anatomy.src
        )
        try:
            assert viewer.latched_clim is None

            first = np.random.default_rng(7).uniform(0.0, 1.0, TOTAL_SOURCES)
            viewer.update(first)
            active = viewer.latched_clim
            assert active is not None
            assert active[0] < active[1] < active[2]

            expected = tuple(
                float(v) for v in np.percentile(first, [10.0, 60.0, 99.5])
            )
            assert active == expected
            brain_data = viewer.brain._data
            assert brain_data["fmin"] == active[0]
            assert brain_data["fmid"] == active[1]
            assert brain_data["fmax"] == active[2]
        finally:
            viewer.close()

    def test_limits_hold_between_refreshes(self, anatomy):
        """Ordinary frames reuse the active scale (no per-frame flicker)."""
        viewer = CortexViewer(
            config=_percentile_viewer_config(), src=anatomy.src
        )
        try:
            viewer.update(np.random.default_rng(7).uniform(0.0, 1.0, TOTAL_SOURCES))
            held = viewer.latched_clim
            assert held is not None

            for _ in range(CLIM_REFRESH_FRAMES - 1):
                viewer.update(
                    np.random.default_rng(8).uniform(0.0, 1.0, TOTAL_SOURCES)
                )
                assert viewer.latched_clim == held
                assert viewer.brain._data["fmin"] == held[0]
                assert viewer.brain._data["fmax"] == held[2]
        finally:
            viewer.close()

    def test_limits_refresh_after_interval(self, anatomy):
        """After CLIM_REFRESH_FRAMES the scale may re-derive from new data."""
        viewer = CortexViewer(
            config=_percentile_viewer_config(), src=anatomy.src
        )
        try:
            viewer.update(np.random.default_rng(7).uniform(0.0, 1.0, TOTAL_SOURCES))
            first = viewer.latched_clim
            assert first is not None

            # Different magnitude distribution so percentiles must move.
            for _ in range(CLIM_REFRESH_FRAMES):
                viewer.update(
                    np.random.default_rng(9).uniform(10.0, 20.0, TOTAL_SOURCES)
                )
            refreshed = viewer.latched_clim
            assert refreshed is not None
            assert refreshed != first
            assert refreshed[0] < refreshed[1] < refreshed[2]
            assert viewer.brain._data["fmax"] == refreshed[2]
        finally:
            viewer.close()

    def test_large_scale_jump_refreshes_early(self, anatomy):
        """A large relative fmax change does not wait for the frame interval."""
        viewer = CortexViewer(
            config=_percentile_viewer_config(), src=anatomy.src
        )
        try:
            viewer.update(np.random.default_rng(7).uniform(0.0, 1.0, TOTAL_SOURCES))
            held = viewer.latched_clim
            assert held is not None

            viewer.update(np.random.default_rng(8).uniform(1e6, 2e6, TOTAL_SOURCES))
            jumped = viewer.latched_clim
            assert jumped is not None
            assert jumped != held
            assert viewer.brain._data["fmax"] == jumped[2]
        finally:
            viewer.close()

    def test_gui_defaults_reach_the_renderer(self, anatomy):
        """Production display config survives add_data (pial, no transparency)."""
        from mne.surface import read_surface

        viewer = CortexViewer(
            config=VisualizationConfig(
                subject="fsaverage",
                surf="pial",
                hemi="both",
                colormap="hot",
                smoothing_steps=1,
                reduction="latest",
                offscreen=True,
                views="dorsal",
                colorbar=True,
                transparent=False,
                clim={"kind": "percentile", "percentiles": [5.0, 50.0, 99.0]},
            ),
            src=anatomy.src,
        )
        try:
            viewer.update(np.linspace(0.0, 1.0, TOTAL_SOURCES))
            assert viewer.config.surf == "pial"
            assert viewer.config.reduction == "latest"
            assert viewer.config.smoothing_steps == 1

            rendered = np.asarray(viewer.brain._layered_meshes["lh"]._vertices)
            surf_dir = viewer.subjects_dir / "fsaverage" / "surf"
            pial, _ = read_surface(str(surf_dir / "lh.pial"))
            inflated, _ = read_surface(str(surf_dir / "lh.inflated"))
            assert np.array_equal(rendered, pial)
            assert not np.allclose(rendered, inflated, atol=1e-3)

            assert viewer.brain._data["transparent"] is False
            assert viewer.brain._scalar_bar is not None
            assert viewer.latched_clim is not None
        finally:
            viewer.close()

    def test_without_clim_limits_still_come_from_each_frame(self, viewer):
        """The unset-clim default (per-frame limits) is unchanged."""
        viewer.update(np.linspace(0.0, 1.0, TOTAL_SOURCES))
        assert viewer.latched_clim is None
        assert viewer.brain._data["transparent"] is False


class TestCamera:
    def test_named_view_switch(self, viewer):
        viewer.show_view("lateral")
        viewer.show_view("dorsal")

    def test_unknown_view_rejected(self, viewer):
        with pytest.raises(VisualizationError, match="camera view"):
            viewer.show_view("sideways")

    def test_view_from_foreign_thread_rejected(self, viewer):
        errors: list[Exception] = []

        def _switch() -> None:
            try:
                viewer.show_view("dorsal")
            except Exception as exc:  # noqa: BLE001 - the point of the test
                errors.append(exc)

        thread = threading.Thread(target=_switch)
        thread.start()
        thread.join(10.0)
        assert errors and isinstance(errors[0], VisualizationError)

    def test_bridge_forwards_set_view(self, viewer):
        bridge = RealtimeCortexBridge(viewer)
        bridge.set_view("dorsal")
        with pytest.raises(VisualizationError, match="camera view"):
            bridge.set_view("sideways")
        bridge.close()
        with pytest.raises(VisualizationError):
            bridge.set_view("dorsal")


# ---------------------------------------------------------------------------
# Scientific correctness of the displayed map: vertices + intensity
# ---------------------------------------------------------------------------


class TestDisplayedScientificValues:
    """The mesh must show the sLORETA values at the correct vertices.

    Display transforms (``reduction``, colormap limits, smoothing) may
    change how values look; they must never invent, rescale or relocate
    the scientific source estimate.
    """

    def test_latest_reduction_is_last_scientific_sample(
        self, viewer, real_estimate
    ):
        source_window, _inverse = real_estimate
        config = VisualizationConfig(
            subject="fsaverage",
            surf="inflated",
            hemi="both",
            colormap="viridis",
            smoothing_steps=1,
            reduction="latest",
            offscreen=True,
            views="dorsal",
        )
        v = CortexViewer(config=config, src=viewer.source_space)
        try:
            v.update(source_window)
            expected = np.asarray(source_window.data, dtype=float)[:, -1]
            lh_n = v.hemisphere_vertices[0].size
            assert np.array_equal(
                np.asarray(v.brain._data["lh"]["array"], dtype=float),
                expected[:lh_n],
            )
            assert np.array_equal(
                np.asarray(v.brain._data["rh"]["array"], dtype=float),
                expected[lh_n:],
            )
            # intensity is the scientific value — no extra gain/normalisation
            assert np.allclose(expected, source_window.data[:, -1], rtol=0, atol=0)
        finally:
            v.close()

    def test_displayed_argmax_vertex_matches_scientific_argmax(
        self, viewer, real_estimate
    ):
        source_window, _inverse = real_estimate
        config = VisualizationConfig(
            subject="fsaverage",
            surf="inflated",
            hemi="both",
            colormap="viridis",
            smoothing_steps=0,
            reduction="latest",
            offscreen=True,
            views="dorsal",
        )
        v = CortexViewer(config=config, src=viewer.source_space)
        try:
            v.update(source_window)
            reduced = np.asarray(source_window.data, dtype=float)[:, -1]
            sci_idx = int(np.argmax(np.abs(reduced)))
            lh_n = v.hemisphere_vertices[0].size
            lh_vertno, rh_vertno = v.hemisphere_vertices
            if sci_idx < lh_n:
                hemi, local = "lh", sci_idx
                expected_vertex = int(lh_vertno[local])
            else:
                hemi, local = "rh", sci_idx - lh_n
                expected_vertex = int(rh_vertno[local])

            mesh_vals = np.asarray(v.brain._data[hemi]["array"], dtype=float)
            mesh_idx = int(np.argmax(np.abs(mesh_vals)))
            mesh_vertices = np.asarray(
                v.brain._data[hemi]["vertices"], dtype=np.int64
            )
            assert int(mesh_vertices[mesh_idx]) == expected_vertex
            # displayed peak intensity equals the scientific peak
            assert mesh_vals[mesh_idx] == reduced[sci_idx]
        finally:
            v.close()

    def test_reduce_source_window_does_not_alter_scientific_array(
        self, real_estimate
    ):
        source_window, _inverse = real_estimate
        original = np.asarray(source_window.data, dtype=float).copy()
        for method in ("rms", "mean", "peak", "latest"):
            out = reduce_source_window(original, method=method)
            assert out.shape == (TOTAL_SOURCES,)
        np.testing.assert_array_equal(original, source_window.data)

    def test_vertices_reject_permuted_rows(self, viewer, real_estimate):
        """A permuted vertex list must not be accepted (location integrity)."""
        source_window, _inverse = real_estimate
        lh, rh = source_window.vertices
        bad_lh = lh[::-1].copy()
        with pytest.raises(VisualizationError, match="do not match"):
            viewer.update(
                SourceWindow(
                    data=source_window.data,
                    times=source_window.times,
                    t0=source_window.t0,
                    vertices=(bad_lh, rh),
                )
            )
