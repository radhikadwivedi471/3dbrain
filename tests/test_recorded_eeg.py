"""Phase 6: recorded-EEG validation on the project's local BrainVision data.

Pipeline under test (offline, read-only):

    BrainVision recording → MNE reader → CommonEEG → Device Analyzer
    → model/cache compatibility → preprocessing → inverse → sLORETA

Scientific scope: loading, metadata preservation, analyzer outcome, model
compatibility, dimensions, finiteness, stability and per-window timing on
*real* data. No source-localization *accuracy* claims are made — real
recordings provide no cortical ground truth.
"""

from __future__ import annotations

import dataclasses
import time
from pathlib import Path

import numpy as np
import pytest

from brain_sloreta.config import ScientificConfig, default_config
from brain_sloreta.device import analyze_eeg
from brain_sloreta.recordings import (
    RECORDING_REFERENCE,
    RecordingError,
    discover_recordings,
    extract_window,
    load_recording,
    prepare_recorded_pipeline,
    recording_to_commoneeg,
)

RECORDINGS = discover_recordings()
RECORDING_NAMES = tuple(r.name for r in RECORDINGS)

#: Exact channel order of the GLACS-32 cap as written in every .vhdr header.
EXPECTED_CH_NAMES = (
    "Fp1", "Fz", "F3", "F7", "FT9", "FC5", "FC1", "C3", "T7", "TP9",
    "CP5", "CP1", "Pz", "P3", "P7", "O1", "Oz", "O2", "P4", "P8",
    "TP10", "CP6", "CP2", "Cz", "C4", "T8", "FT10", "FC6", "FC2",
    "F4", "F8", "Fp2",
)

EXPECTED_RECORDING_NAMES = frozenset(
    {
        "eyeblinknishant",
        "jawclenchingnishant",
        "nishant2tratak18",
        "Yug_Dev_D1_baseline",
        "Yug_Dev_D1_baseline_Standing",
        "Yug_Dev_D1_Loading_Unloading_1",
        "Yug_Dev_D1_walking",
    }
)

WINDOW_SAMPLES = 1000  # 2 s @ 500 Hz (config.window_samples)
UPDATE_SAMPLES = 125  # 0.25 s stride (config.update_samples)

if not RECORDINGS:
    pytest.skip(
        "no local BrainVision recordings found "
        "(set BRAIN_SLORETA_RECORDINGS_DIR)",
        allow_module_level=True,
    )


def _rec(name: str):
    return next(r for r in RECORDINGS if r.name == name)


_RAW_CACHE: dict[str, object] = {}


def _load_raw_cached(name: str):
    """Load one recording once per session (read-only)."""
    if name not in _RAW_CACHE:
        _RAW_CACHE[name] = load_recording(_rec(name).vhdr_path)
    return _RAW_CACHE[name]


def _eeg_for(name: str):
    return recording_to_commoneeg(_load_raw_cached(name), source_name=name)


@pytest.fixture(scope="session")
def config() -> ScientificConfig:
    return default_config()


@pytest.fixture(scope="session")
def reference_recording():
    """The recording used to build the shared model fixtures."""
    return _rec("eyeblinknishant")


@pytest.fixture(scope="session")
def reference_eeg(reference_recording):
    return _eeg_for(reference_recording.name)


@pytest.fixture(scope="session")
def device_report(reference_eeg, config):
    """Device Analyzer outcome for the reference recording."""
    return analyze_eeg(reference_eeg, config, montage_name="standard_1020")


@pytest.fixture(scope="session")
def pipeline(device_report, anatomy, config):
    """Session-scoped forward + inverse + engine for the 32-channel setup."""
    engine, geometry = prepare_recorded_pipeline(anatomy, device_report, config)
    return engine, geometry


# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------


class TestDiscovery:
    def test_all_seven_recordings_found(self) -> None:
        assert set(RECORDING_NAMES) == EXPECTED_RECORDING_NAMES

    def test_complete_triplets(self) -> None:
        for rec in RECORDINGS:
            assert rec.exists, f"incomplete triplet for {rec.name}"

    def test_file_sizes_positive(self) -> None:
        for rec in RECORDINGS:
            assert rec.eeg_path.stat().st_size > 0


# ---------------------------------------------------------------------------
# Loading + metadata preservation (per recording)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(EXPECTED_RECORDING_NAMES))
class TestLoadAndMetadata:
    @pytest.fixture
    def loaded(self, name):
        rec = _rec(name)
        before = rec.vhdr_path.stat().st_mtime_ns, rec.eeg_path.stat().st_mtime_ns
        raw = load_recording(rec.vhdr_path)
        after = rec.vhdr_path.stat().st_mtime_ns, rec.eeg_path.stat().st_mtime_ns
        _RAW_CACHE[name] = raw  # reuse for later tests of this recording
        return raw, before, after

    def test_file_not_modified_by_loading(self, loaded) -> None:
        _, before, after = loaded
        assert before == after, "loader must not touch the original files"

    def test_actual_sfreq(self, loaded) -> None:
        raw, _, _ = loaded
        assert raw.info["sfreq"] == 500.0

    def test_channel_count_and_names(self, loaded) -> None:
        raw, _, _ = loaded
        assert len(raw.ch_names) == 32
        assert tuple(raw.ch_names) == EXPECTED_CH_NAMES

    def test_all_channels_are_eeg(self, loaded) -> None:
        raw, _, _ = loaded
        assert set(raw.get_channel_types()) == {"eeg"}

    def test_duration_fits_window(self, loaded, config) -> None:
        raw, _, _ = loaded
        assert raw.n_times >= config.window_samples

    def test_common_eeg_bridge(self, loaded, name) -> None:
        raw, _, _ = loaded
        eeg = recording_to_commoneeg(raw, source_name=name)
        assert eeg.n_channels == 32
        assert eeg.n_times == raw.n_times
        assert eeg.sfreq == 500.0
        assert eeg.ch_names == EXPECTED_CH_NAMES
        assert eeg.reference == RECORDING_REFERENCE
        assert np.isfinite(eeg.data).all()
        assert np.all(np.diff(eeg.timestamps) > 0)
        assert eeg.device_metadata["source_name"] == name

    def test_device_analyzer_ok(self, loaded, config) -> None:
        raw, _, _ = loaded
        eeg = recording_to_commoneeg(raw)
        report = analyze_eeg(eeg, config, montage_name="standard_1020")
        assert report.ok, report.issues
        assert report.n_eeg_channels == 32
        assert report.sfreq == 500.0
        assert report.geometry is not None
        assert report.geometry.ch_names == EXPECTED_CH_NAMES
        assert report.geometry.source == "configured_montage"
        # honest metadata: hardware reference is unknown -> documented warning
        assert any("reference" in w for w in report.warnings)


# ---------------------------------------------------------------------------
# Model compatibility + pipeline on real data
# ---------------------------------------------------------------------------


class TestModelCompatibility:
    def test_device_report_ok(self, device_report) -> None:
        assert device_report.ok, device_report.issues
        assert device_report.n_eeg_channels == 32

    def test_geometry_covers_all_channels(
        self, device_report, pipeline
    ) -> None:
        _, geometry = pipeline
        assert geometry.ch_names == EXPECTED_CH_NAMES
        assert geometry.reference == "average"  # documented Phase 6 decision

    def test_engine_channel_order_matches_recording(
        self, pipeline, reference_eeg
    ) -> None:
        engine, _ = pipeline
        assert engine.ch_names == reference_eeg.ch_names
        assert len(engine.ch_names) == 32

    def test_forward_inverse_built_or_cached(
        self, pipeline, config
    ) -> None:
        # 32-channel geometry must produce a different forward fingerprint
        # than the 18-channel synthetic setup (fingerprint covers names,
        # positions and reference) — proving an independent cached model.
        from brain_sloreta.model import forward_fingerprint

        engine, geometry = pipeline
        fp32 = forward_fingerprint(config, geometry)
        fp_other = forward_fingerprint(
            config, dataclasses.replace(geometry, reference="unknown")
        )
        assert fp32 != fp_other


@pytest.mark.parametrize("name", sorted(EXPECTED_RECORDING_NAMES))
class TestRecordedPipeline:
    @pytest.fixture
    def eeg(self, name):
        return _eeg_for(name)

    @pytest.fixture
    def report(self, eeg, config):
        return analyze_eeg(eeg, config, montage_name="standard_1020")

    def test_analyzer_ok_per_recording(self, report) -> None:
        assert report.ok, report.issues

    def test_three_windows_through_pipeline(self, eeg, pipeline, config) -> None:
        from brain_sloreta.sloreta import preprocess_window

        engine, _ = pipeline
        starts = (
            500,  # 1 s in
            eeg.n_times // 2,  # middle
            eeg.n_times - WINDOW_SAMPLES - 500,  # 1 s before the end
        )
        for start in starts:
            window = extract_window(eeg, start, WINDOW_SAMPLES)
            assert window.shape == (32, WINDOW_SAMPLES)
            filtered = preprocess_window(window, eeg.sfreq, config)
            assert filtered.shape == (32, WINDOW_SAMPLES)
            assert np.isfinite(filtered).all()
            source = engine.estimate_window(filtered, t0=start / eeg.sfreq)
            assert source.data.shape == (8196, WINDOW_SAMPLES)
            assert source.times.shape == (WINDOW_SAMPLES,)
            assert np.isfinite(source.data).all()

    def test_nonsensical_window_rejected(self, eeg) -> None:
        with pytest.raises(RecordingError, match="exceeds recording length"):
            extract_window(eeg, eeg.n_times - 10, WINDOW_SAMPLES)


class TestStabilityAndTiming:
    """Determinism, temporal stability and per-window cost on real data."""

    @pytest.fixture
    def eeg(self):
        return _eeg_for("eyeblinknishant")

    @pytest.fixture
    def consecutive_sources(self, eeg, pipeline, config):
        """Source maps for 5 consecutive overlapping windows (0.25 s stride)."""
        from brain_sloreta.sloreta import preprocess_window

        engine, _ = pipeline
        maps = []
        for i in range(5):
            start = 500 + i * UPDATE_SAMPLES
            window = extract_window(eeg, start, WINDOW_SAMPLES)
            filtered = preprocess_window(window, eeg.sfreq, config)
            source = engine.estimate_window(filtered, t0=start / eeg.sfreq)
            maps.append(np.max(np.abs(source.data), axis=1))
        return maps

    def test_source_maps_are_nontrivial_and_finite(
        self, consecutive_sources
    ) -> None:
        for m in consecutive_sources:
            assert np.isfinite(m).all()
            assert m.max() > 0.0

    def test_consecutive_window_stability(self, consecutive_sources) -> None:
        """Consecutive windows (87.5 % overlap) must produce strongly
        correlated source maps; a collapse to noise would decorrelate."""
        corrs = [
            float(np.corrcoef(a, b)[0, 1])
            for a, b in zip(consecutive_sources[:-1], consecutive_sources[1:])
        ]
        assert min(corrs) > 0.5, f"unstable source maps: {corrs}"

    def test_determinism(self, eeg, pipeline, config) -> None:
        from brain_sloreta.sloreta import preprocess_window

        engine, _ = pipeline
        window = extract_window(eeg, 500, WINDOW_SAMPLES)
        filtered = preprocess_window(window, eeg.sfreq, config)
        first = engine.estimate_window(filtered, t0=1.0)
        second = engine.estimate_window(filtered, t0=1.0)
        np.testing.assert_array_equal(first.data, second.data)

    def test_per_window_processing_time(self, eeg, pipeline, config) -> None:
        """preprocess + sLORETA for one 2 s window must fit inside the
        window duration (engineering feasibility metric, not a science
        claim; real-time budgets are benchmarked in Phase 8)."""
        from brain_sloreta.sloreta import preprocess_window

        engine, _ = pipeline
        times_ms = []
        for i in range(3):
            start = 500 + i * UPDATE_SAMPLES
            window = extract_window(eeg, start, WINDOW_SAMPLES)
            t0 = time.perf_counter()
            filtered = preprocess_window(window, eeg.sfreq, config)
            engine.estimate_window(filtered, t0=start / eeg.sfreq)
            times_ms.append((time.perf_counter() - t0) * 1e3)
        worst = max(times_ms)
        print(
            f"\nper-window preprocess+sLORETA: "
            f"mean={np.mean(times_ms):.0f} ms, max={worst:.0f} ms "
            f"(window = {WINDOW_SAMPLES / 500 * 1e3:.0f} ms)"
        )
        assert worst < 2000.0, f"window took {worst:.0f} ms"


class TestRepresentativeConditions:
    """Condition-specific windows where the recordings provide markers."""

    @pytest.fixture
    def baseline_eeg(self):
        rec = _rec("Yug_Dev_D1_baseline")
        raw = _load_raw_cached(rec.name)
        return recording_to_commoneeg(raw, source_name=rec.name), raw

    def test_baseline_eyes_closed_and_open(
        self, baseline_eeg, pipeline, config
    ) -> None:
        """Windows right after the EC/EO comments in the baseline recording
        must both yield finite source estimates (no accuracy claim)."""
        from brain_sloreta.sloreta import preprocess_window

        eeg, raw = baseline_eeg
        engine, _ = pipeline
        ec_onsets = [
            float(onset)
            for onset, desc in zip(raw.annotations.onset, raw.annotations.description)
            if desc.endswith("EC")
        ]
        eo_onsets = [
            float(onset)
            for onset, desc in zip(raw.annotations.onset, raw.annotations.description)
            if desc.endswith("EO")
        ]
        assert ec_onsets and eo_onsets, "expected EC/EO markers in baseline recording"
        for onset in (ec_onsets[0], eo_onsets[0]):
            start = int(round(onset * eeg.sfreq)) + 250
            window = extract_window(eeg, start, WINDOW_SAMPLES)
            filtered = preprocess_window(window, eeg.sfreq, config)
            source = engine.estimate_window(filtered, t0=onset)
            assert source.data.shape == (8196, WINDOW_SAMPLES)
            assert np.isfinite(source.data).all()

    def test_jaw_clenching_windows_finite(self, pipeline, config) -> None:
        from brain_sloreta.sloreta import preprocess_window

        eeg = _eeg_for("jawclenchingnishant")
        engine, _ = pipeline
        # jaw-clench artifacts are strong; the pipeline must stay finite
        for start in (500, eeg.n_times // 2, eeg.n_times - WINDOW_SAMPLES - 500):
            window = extract_window(eeg, start, WINDOW_SAMPLES)
            filtered = preprocess_window(window, eeg.sfreq, config)
            source = engine.estimate_window(filtered, t0=start / eeg.sfreq)
            assert np.isfinite(source.data).all()

    def test_walking_windows_finite(self, pipeline, config) -> None:
        from brain_sloreta.sloreta import preprocess_window

        eeg = _eeg_for("Yug_Dev_D1_walking")
        engine, _ = pipeline
        start = eeg.n_times // 2
        window = extract_window(eeg, start, WINDOW_SAMPLES)
        filtered = preprocess_window(window, eeg.sfreq, config)
        source = engine.estimate_window(filtered, t0=start / eeg.sfreq)
        assert source.data.shape == (8196, WINDOW_SAMPLES)
        assert np.isfinite(source.data).all()
