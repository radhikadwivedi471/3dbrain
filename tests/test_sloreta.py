"""Integration tests for the sLORETA engine (Phase 5 scientific validation).

The key test is a source-imaging round trip: a known cortical source is
projected to sensor space through the prepared lead field, and sLORETA must
localize the activity back to that source.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from brain_sloreta.config import ScientificConfig, default_config
from brain_sloreta.model import ForwardResult, prepare_inverse
from brain_sloreta.sloreta import (
    SloretaEngine,
    SloretaError,
    preprocess_window,
    summarize_sources,
)

SFREQ = 500.0
N_TIMES = 1000  # 2 s window


@pytest.fixture(scope="session")
def engine(forward_result: ForwardResult, forward_cache_config: ScientificConfig):
    """Session-scoped sLORETA engine on the prepared inverse operator."""
    inverse = prepare_inverse(
        forward_result, forward_cache_config, bads=(), use_cache=True
    )
    return SloretaEngine(inverse, forward_cache_config)


@pytest.fixture(scope="session")
def planted_source(
    forward_result: ForwardResult, standard_geometry
) -> dict:
    """Plant a source under the Cz electrode and simulate its sensor data."""
    lf = forward_result.lead_field
    source_rr = lf.source_rr
    cz_pos = np.asarray(
        standard_geometry.montage.get_positions()["ch_pos"]["Cz"], dtype=float
    )
    distances = np.linalg.norm(source_rr - cz_pos, axis=1)
    src_idx = int(np.argmin(distances))

    times = np.arange(N_TIMES) / SFREQ
    envelope = np.hanning(N_TIMES)
    waveform = np.sin(2.0 * np.pi * 10.0 * times) * envelope

    normal = np.asarray(
        forward_result.forward["source_nn"][3 * src_idx], dtype=float
    )
    gain_block = lf.data[:, 3 * src_idx : 3 * src_idx + 3]
    sensor_data = gain_block @ np.outer(normal, waveform)

    return {
        "src_idx": src_idx,
        "rr": source_rr[src_idx].copy(),
        "sensor_data": sensor_data,
        "waveform": waveform,
    }


class TestSourceRoundTrip:
    def test_localizes_planted_source(
        self,
        engine: SloretaEngine,
        planted_source: dict,
        forward_result: ForwardResult,
    ) -> None:
        """sLORETA of noiseless synthetic data must peak near the true source."""
        window = engine.estimate_window(planted_source["sensor_data"], t0=0.0)
        recovered_idx = int(np.argmax(np.abs(window.data).max(axis=1)))
        recovered_rr = forward_result.lead_field.source_rr[recovered_idx]
        distance = float(np.linalg.norm(recovered_rr - planted_source["rr"]))
        assert distance <= 0.015, (
            f"recovered source is {distance * 1e3:.1f} mm from the true source"
        )

    def test_temporal_profile_matches_waveform_envelope(
        self, engine: SloretaEngine, planted_source: dict
    ) -> None:
        window = engine.estimate_window(planted_source["sensor_data"])
        recovered_idx = int(np.argmax(np.abs(window.data).max(axis=1)))
        recovered_ts = window.data[recovered_idx]
        # With pick_ori=None, MNE combines current components into a
        # magnitude-like estimate: the time course tracks |waveform|.
        correlation = float(
            np.corrcoef(recovered_ts, np.abs(planted_source["waveform"]))[0, 1]
        )
        assert correlation > 0.8


class TestEngineContract:
    def test_window_shape(self, engine: SloretaEngine, planted_source: dict) -> None:
        window = engine.estimate_window(planted_source["sensor_data"])
        assert window.data.ndim == 2
        assert window.data.shape[1] == N_TIMES
        assert window.times.shape == (N_TIMES,)

    def test_output_has_signal(
        self, engine: SloretaEngine, planted_source: dict
    ) -> None:
        window = engine.estimate_window(planted_source["sensor_data"])
        # scalar sLORETA estimates are signed; require non-trivial activity
        assert np.abs(window.data).max() > 0.0

    def test_output_finite(self, engine: SloretaEngine, planted_source: dict) -> None:
        window = engine.estimate_window(planted_source["sensor_data"])
        assert np.isfinite(window.data).all()

    def test_ch_names_exposed(self, engine: SloretaEngine, forward_result) -> None:
        assert engine.ch_names == forward_result.lead_field.ch_names

    def test_rejects_wrong_channel_count(self, engine: SloretaEngine) -> None:
        with pytest.raises(SloretaError, match="expected data shaped"):
            engine.estimate_window(np.zeros((3, N_TIMES)))

    def test_rejects_nonfinite_data(
        self, engine: SloretaEngine, planted_source: dict
    ) -> None:
        bad = planted_source["sensor_data"].copy()
        bad[0, 0] = np.nan
        with pytest.raises(SloretaError, match="non-finite"):
            engine.estimate_window(bad)

    def test_rejects_single_sample(self, engine: SloretaEngine) -> None:
        n_ch = len(engine.ch_names)
        with pytest.raises(SloretaError, match="at least 2 samples"):
            engine.estimate_window(np.zeros((n_ch, 1)))

    def test_channel_order_is_significant(
        self, engine: SloretaEngine, planted_source: dict
    ) -> None:
        """The engine must not silently reorder or symmetrize channels:
        swapping two input rows must change the source estimate."""
        base = engine.estimate_window(planted_source["sensor_data"])
        swapped = planted_source["sensor_data"].copy()
        swapped[[0, 1]] = swapped[[1, 0]]
        permuted = engine.estimate_window(swapped)
        assert not np.allclose(base.data, permuted.data)


class TestPreprocessing:
    def test_shape_preserved(self) -> None:
        data = np.random.default_rng(0).standard_normal((18, N_TIMES))
        out = preprocess_window(data, SFREQ)
        assert out.shape == data.shape

    def test_attenuates_50hz_line(self) -> None:
        times = np.arange(N_TIMES) / SFREQ
        line = np.sin(2.0 * np.pi * 50.0 * times)
        data = np.tile(line, (18, 1))
        out = preprocess_window(data, SFREQ)
        # 50 Hz is above the 40 Hz high corner: strong attenuation expected
        assert np.std(out) < 0.2 * np.std(data)

    def test_passes_10hz(self) -> None:
        times = np.arange(N_TIMES) / SFREQ
        signal = np.sin(2.0 * np.pi * 10.0 * times)
        data = np.tile(signal, (18, 1))
        out = preprocess_window(data, SFREQ)
        assert np.std(out) > 0.8 * np.std(data)

    def test_rejects_1d(self) -> None:
        with pytest.raises(SloretaError, match="2-D"):
            preprocess_window(np.zeros(N_TIMES), SFREQ)

    def test_finite_output(self) -> None:
        data = np.random.default_rng(1).standard_normal((18, N_TIMES))
        out = preprocess_window(data, SFREQ)
        assert np.isfinite(out).all()

    def test_preserves_channel_order(self) -> None:
        """Each output row must remain the filtered version of the same
        input row (no cross-channel mixing or reordering).

        Uses distinct in-band frequencies per channel (5–14 Hz, all within
        the 1–40 Hz passband) so rows are mutually near-orthogonal over the
        window: a reordered output would decorrelate from its own input.
        """
        times = np.arange(N_TIMES) / SFREQ
        freqs = np.linspace(5.0, 14.0, 18)
        data = np.stack(
            [np.sin(2.0 * np.pi * f * times) for f in freqs]
        )
        out = preprocess_window(data, SFREQ)
        correlations = [
            np.corrcoef(out[i], data[i])[0, 1] for i in range(18)
        ]
        assert np.all(np.asarray(correlations) > 0.9)
        cross = np.corrcoef(out[0], data[1])[0, 1]
        assert abs(cross) < 0.3

    def test_config_driven_corners(self) -> None:
        """Filtering must honour the configured bandpass, not a hard-coded
        default: with h_freq=20 Hz, a 30 Hz signal must be attenuated."""
        cfg = dataclasses.replace(default_config(), l_freq=1.0, h_freq=20.0)
        times = np.arange(N_TIMES) / SFREQ
        signal = np.sin(2.0 * np.pi * 30.0 * times)
        data = np.tile(signal, (18, 1))
        out = preprocess_window(data, SFREQ, cfg)
        assert np.std(out) < 0.2 * np.std(data)


class TestSummarize:
    def test_keys(self, engine: SloretaEngine, planted_source: dict) -> None:
        window = engine.estimate_window(planted_source["sensor_data"])
        summary = summarize_sources(window)
        assert {"max", "mean", "argmax_source"} <= set(summary)


class TestPreparedInverse:
    """The operator is derived once — and that must change no numbers.

    ``apply_inverse(prepared=False)`` (MNE's default) re-runs
    ``prepare_inverse_operator`` for every window: covariance rescaling,
    regularized inverse, SSP projector, whitener and the Python-loop
    sLORETA ``noisenorm``. Preparing once and passing ``prepared=True`` is
    sanctioned by MNE and must be byte-identical output, because ``nave``,
    ``lambda2`` and ``method`` are constant across windows.
    """

    def test_operator_prepared_once(self, engine: SloretaEngine) -> None:
        assert engine.prepared is True

    def test_output_matches_per_window_preparation(
        self,
        engine: SloretaEngine,
        planted_source: dict,
        forward_cache_config: ScientificConfig,
    ) -> None:
        from mne import EvokedArray
        from mne.minimum_norm import apply_inverse

        window = planted_source["sensor_data"]
        prepared = engine.estimate_window(window, t0=0.0)

        # same operator, same Evoked: only the prepared flag differs
        evoked = EvokedArray(window, engine._info, tmin=0.0, nave=1)
        if evoked.proj is False and len(evoked.info["projs"]) > 0:
            evoked.apply_proj()
        reference = apply_inverse(
            evoked,
            engine._inverse_operator,
            lambda2=forward_cache_config.lambda2,
            method=forward_cache_config.inverse_method,
            pick_ori=None,
            prepared=False,
        )
        assert np.array_equal(prepared.data, np.asarray(reference.data))
        assert len(prepared.vertices) == len(reference.vertices)
        for got, want in zip(prepared.vertices, reference.vertices, strict=True):
            assert np.array_equal(np.asarray(got), np.asarray(want))

    def test_repeated_windows_are_deterministic(
        self, engine: SloretaEngine, planted_source: dict
    ) -> None:
        window = planted_source["sensor_data"]
        first = engine.estimate_window(window, t0=0.0)
        again = engine.estimate_window(window, t0=0.0)
        assert np.array_equal(first.data, again.data)

    def test_kernel_cache_matches_stock_apply_inverse(
        self,
        engine: SloretaEngine,
        planted_source: dict,
        forward_cache_config: ScientificConfig,
    ) -> None:
        """Cached imaging-kernel path is bit-identical to stock MNE.

        The first window builds the cache; later windows reuse it. Both
        must match ``apply_inverse(prepared=False)`` exactly — no science
        change, only redundant MNE bookkeeping removed.
        """
        from mne import EvokedArray
        from mne.minimum_norm import apply_inverse

        window = planted_source["sensor_data"]
        # First window: builds the kernel cache (and must already match).
        first = engine.estimate_window(window, t0=0.0)
        assert engine.kernel_cached
        # Second window: pure cache path.
        second = engine.estimate_window(window, t0=0.1)
        assert engine.kernel_cached

        evoked = EvokedArray(window, engine._info, tmin=0.0, nave=1)
        if evoked.proj is False and len(evoked.info["projs"]) > 0:
            evoked.apply_proj()
        reference = apply_inverse(
            evoked,
            engine._inverse_operator,
            lambda2=forward_cache_config.lambda2,
            method=forward_cache_config.inverse_method,
            pick_ori=None,
            prepared=True,
        )
        assert np.array_equal(first.data, np.asarray(reference.data))
        assert np.array_equal(second.data, np.asarray(reference.data))
        for got, want in zip(first.vertices, reference.vertices, strict=True):
            assert np.array_equal(np.asarray(got), np.asarray(want))

    def test_chunked_combine_matches_mne_bitwise(self) -> None:
        """Orientation collapse must be bit-identical to mne.combine_xyz."""
        from mne.minimum_norm.inverse import combine_xyz

        from brain_sloreta.sloreta import _combine_xyz_chunked

        rng = np.random.default_rng(42)
        vec = rng.standard_normal((3 * 8196, 64))
        expected = combine_xyz(vec)
        got = _combine_xyz_chunked(vec)
        assert np.array_equal(got, expected)

    @pytest.mark.parametrize(
        ("n_times", "chunk"),
        [(7, 4), (1, 4), (200, 200), (201, 1), (64, 7)],
    )
    def test_chunked_combine_bitwise_across_chunk_shapes(
        self, n_times: int, chunk: int
    ) -> None:
        """Partial/odd chunks never change a single float versus MNE."""
        from mne.minimum_norm.inverse import combine_xyz

        from brain_sloreta.sloreta import _combine_xyz_chunked

        rng = np.random.default_rng(7)
        vec = rng.standard_normal((3 * 8196, n_times))
        assert np.array_equal(
            _combine_xyz_chunked(vec, chunk=chunk), combine_xyz(vec)
        )

    def test_chunked_combine_rejects_bad_shapes(self) -> None:
        from brain_sloreta.sloreta import _combine_xyz_chunked

        with pytest.raises(SloretaError, match="3N"):
            _combine_xyz_chunked(np.zeros((10, 8)))
        with pytest.raises(SloretaError, match="chunk"):
            _combine_xyz_chunked(np.zeros((12, 8)), chunk=0)


class TestMemoryErrorHandling:
    def test_oom_never_retries_stock_apply_inverse(
        self,
        engine: SloretaEngine,
        planted_source: dict,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """MemoryError must raise SloretaError without a stock retry.

        A second apply_inverse would allocate another full kernel solution
        (~197 MB) — on a low-RAM machine that turns one OOM window into a
        crash spiral.
        """
        import brain_sloreta.sloreta as sloreta_mod

        stock_calls: list[int] = []

        def stock_spy(*args: object, **kwargs: object) -> object:
            stock_calls.append(1)
            raise AssertionError(
                "stock apply_inverse must not be retried on MemoryError"
            )

        def oom(*args: object, **kwargs: object) -> object:
            raise MemoryError("simulated OOM")

        monkeypatch.setattr(sloreta_mod, "apply_inverse", stock_spy)
        monkeypatch.setattr(engine, "_apply_from_cache", oom)

        with pytest.raises(SloretaError, match="out of memory"):
            engine.estimate_window(planted_source["sensor_data"])
        assert stock_calls == []

    def test_non_memory_failure_keeps_stock_fallback(
        self,
        engine: SloretaEngine,
        planted_source: dict,
        forward_cache_config: ScientificConfig,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Non-OOM cache failures still fall back to stock MNE (bitwise)."""
        from mne import EvokedArray
        from mne.minimum_norm import apply_inverse as stock

        def broken(*args: object, **kwargs: object) -> object:
            raise RuntimeError("simulated cache bug")

        # Build the stock reference BEFORE breaking the cache path.
        window = planted_source["sensor_data"]
        evoked = EvokedArray(window, engine._info, tmin=0.0, nave=1)
        if evoked.proj is False and len(evoked.info["projs"]) > 0:
            evoked.apply_proj()
        reference = stock(
            evoked,
            engine._inverse_operator,
            lambda2=forward_cache_config.lambda2,
            method=forward_cache_config.inverse_method,
            pick_ori=None,
            prepared=True,
        )

        monkeypatch.setattr(engine, "_apply_from_cache", broken)
        result = engine.estimate_window(window, t0=0.0)
        assert np.array_equal(result.data, np.asarray(reference.data))

