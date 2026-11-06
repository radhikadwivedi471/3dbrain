"""Phase 7: LSL replay transport for recorded EEG.

Pipeline under test (transport only):

    recorded CommonEEG → LSL Replay Outlet → LSL Receiver → CommonEEG
                       → (same) Device Analyzer / preprocessing / sLORETA

LSL is a transport mechanism, not part of the scientific engine; the
CommonEEG boundary must survive the round trip bit-exactly (float32 LSL
format aside) so the validated Phase 5/6 science applies unchanged to
LSL-received data. Uses the project's single reference recording
(``eyeblinknishant``) or a synthetic CommonEEG where no recording is
needed.
"""

from __future__ import annotations

import time
import uuid

import numpy as np
import pytest
from numpy.typing import NDArray

from brain_sloreta.config import default_config
from brain_sloreta.device import SFREQ_TOLERANCE, analyze_eeg
from brain_sloreta.eeg import CommonEEG
from brain_sloreta.lsl_replay import (
    DEFAULT_STREAM_NAME,
    DEFAULT_STREAM_TYPE,
    LSLError,
    LSLReceiver,
    METADATA_CONVENTION,
    ReplayOutlet,
    build_stream_info,
    compare_roundtrip,
    perform_handshake,
    replay_and_receive,
    resolve_replay_stream,
)
from brain_sloreta.logging_setup import get_logger
from brain_sloreta.model import prepare_anatomy
from brain_sloreta.recordings import (
    discover_recordings,
    load_recording,
    prepare_recorded_pipeline,
    recording_to_commoneeg,
    slice_commoneeg,
)
from brain_sloreta.sloreta import preprocess_window

logger = get_logger("tests.lsl_replay")

RECORDINGS = discover_recordings()
#: Single-recording scope: every real-data check uses ``eyeblinknishant``.
RECORDING_NAMES = ("eyeblinknishant",)

#: Round-trip error bound: LSL transports float32; measured maxima on the
#: local recordings are <= 2e-9 V (float32 quantization of microvolt-scale
#: EEG). The bound is 50x the measured worst case.
ROUNDTRIP_MAX_ABS_ERROR = 1e-7

#: Scientific similarity bound: direct vs LSL-received data produce sLORETA
#: maps with measured cosine similarity >= 0.999999 (float32 transport
#: noise filtered through the same validated pipeline).
SLORETA_MIN_COSINE = 0.9999

SEGMENT_SAMPLES = 2500  # 5 s @ 500 Hz
CADENCE_SAMPLES = 1000  # 2 s @ 500 Hz (one config window)


def _unique(prefix: str) -> str:
    return f"test-{prefix}-{uuid.uuid4().hex[:12]}"


# ---------------------------------------------------------------------------
# Synthetic CommonEEG (no recordings required)
# ---------------------------------------------------------------------------

SYNTH_N_CHANNELS = 4
SYNTH_N_TIMES = 500
SYNTH_SFREQ = 500.0


def make_synth_eeg(seed: int = 7, **overrides: object) -> CommonEEG:
    rng = np.random.default_rng(seed)
    kwargs: dict[str, object] = {
        "data": rng.standard_normal((SYNTH_N_CHANNELS, SYNTH_N_TIMES)) * 1e-6,
        "timestamps": np.arange(SYNTH_N_TIMES) / SYNTH_SFREQ,
        "sfreq": SYNTH_SFREQ,
        "ch_names": ("Fp1", "Fp2", "Cz", "Oz"),
        "ch_types": ("eeg", "eeg", "eeg", "eeg"),
        "coordinate_frame": "head",
        "reference": "average",
        "device_metadata": {"source_name": "synthetic", "serial": "TEST-1"},
    }
    kwargs.update(overrides)
    return CommonEEG(**kwargs)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Real-recording fixtures (cached per session; read-only)
# ---------------------------------------------------------------------------

_SEGMENT_CACHE: dict[tuple[str, int, int], CommonEEG] = {}

if RECORDINGS:
    RECORDING_SET = frozenset(RECORDING_NAMES)
else:
    RECORDING_SET = frozenset()


def _load_segment(name: str, start: int, n_samples: int) -> CommonEEG:
    key = (name, start, n_samples)
    if key not in _SEGMENT_CACHE:
        rec = next(r for r in RECORDINGS if r.name == name)
        raw = load_recording(rec.vhdr_path)
        eeg = recording_to_commoneeg(raw, source_name=rec.name)
        _SEGMENT_CACHE[key] = slice_commoneeg(eeg, start, n_samples)
    return _SEGMENT_CACHE[key]


@pytest.fixture(scope="module")
def sloreta_engine():
    """One shared (cached) sLORETA engine built from the local recordings."""
    if not RECORDINGS:
        pytest.skip("no local recordings")
    config = default_config()
    anatomy = prepare_anatomy(config)
    eeg = _load_segment(RECORDING_NAMES[0], 0, CADENCE_SAMPLES)
    report = analyze_eeg(eeg, config, montage_name="standard_1020")
    assert report.ok, report.issues
    engine, geometry = prepare_recorded_pipeline(anatomy, report, config)
    return engine, geometry


# ---------------------------------------------------------------------------
# Metadata convention
# ---------------------------------------------------------------------------


class TestStreamMetadata:
    def test_standard_fields(self) -> None:
        import pylsl

        eeg = make_synth_eeg()
        info = build_stream_info(eeg, source_id=_unique("meta"))
        assert info.name() == DEFAULT_STREAM_NAME
        assert info.type() == DEFAULT_STREAM_TYPE
        assert info.channel_count() == SYNTH_N_CHANNELS
        assert info.nominal_srate() == pytest.approx(SYNTH_SFREQ)
        # pylsl returns the format as an int code; compare against a
        # locally-built float32 reference (version-independent).
        ref = pylsl.StreamInfo("r", "EEG", 1, 500.0, "float32", "ref")
        assert info.channel_format() == ref.channel_format()
        assert info.source_id().startswith("test-meta-")

    def test_channel_labels_types_units(self) -> None:
        eeg = make_synth_eeg()
        info = build_stream_info(eeg, source_id=_unique("meta"))
        assert info.get_channel_labels() == list(eeg.ch_names)
        assert info.get_channel_types() == list(eeg.ch_types)
        assert info.get_channel_units() == ["V"] * SYNTH_N_CHANNELS

    def test_metadata_json_convention(self) -> None:
        import json

        eeg = make_synth_eeg(bads=("Oz",), reference="average")
        info = build_stream_info(eeg, source_id=_unique("meta"))
        payload = json.loads(info.desc().child_value("metadata_json"))
        assert payload["convention"] == METADATA_CONVENTION
        assert payload["reference"] == "average"
        assert payload["coordinate_frame"] == "head"
        assert payload["bads"] == ["Oz"]
        assert payload["device_metadata"]["serial"] == "TEST-1"
        assert payload["montage"] is None

    def test_source_id_derived_from_source_name(self) -> None:
        eeg = make_synth_eeg()
        info = build_stream_info(eeg)
        assert info.source_id() == "brainvision-replay:synthetic"

    def test_stream_name_and_type_configurable(self) -> None:
        eeg = make_synth_eeg()
        info = build_stream_info(
            eeg, stream_name="Custom", stream_type="EEG", source_id="x"
        )
        assert info.name() == "Custom"
        assert info.type() == "EEG"
        assert info.source_id() == "x"


# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------


class TestDiscovery:
    def test_resolve_by_source_id(self) -> None:
        sid = _unique("disc")
        outlet = ReplayOutlet(make_synth_eeg(), source_id=sid)
        try:
            info = resolve_replay_stream(source_id=sid, timeout=5.0)
            assert info.source_id() == sid
            assert info.name() == DEFAULT_STREAM_NAME
        finally:
            outlet.close()

    def test_resolve_unknown_source_times_out(self) -> None:
        with pytest.raises(LSLError, match="no LSL stream"):
            resolve_replay_stream(
                source_id="definitely-not-a-stream-42", timeout=0.3
            )

    def test_resolve_requires_identity(self) -> None:
        with pytest.raises(LSLError, match="need source_id or stream_name"):
            resolve_replay_stream(timeout=0.1)

    def test_resolve_by_stream_name(self) -> None:
        sid = _unique("disc-name")
        outlet = ReplayOutlet(
            make_synth_eeg(), stream_name="DiscNameTest", source_id=sid
        )
        try:
            info = resolve_replay_stream(stream_name="DiscNameTest", timeout=5.0)
            assert info.name() == "DiscNameTest"
        finally:
            outlet.close()


# ---------------------------------------------------------------------------
# Round-trip on the reference recording (single-recording scope)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not RECORDINGS, reason="no local recordings")
@pytest.mark.parametrize("rec_name", RECORDING_NAMES)
class TestRecordingRoundTrip:
    def test_samples_survive_bit_exact(self, rec_name: str) -> None:
        seg = _load_segment(rec_name, 500, SEGMENT_SAMPLES)
        recv, replay_stats, _ = replay_and_receive(
            seg, source_id=_unique(f"rt-{rec_name}")
        )
        rep = compare_roundtrip(seg, recv)
        assert rep.sample_count_difference == 0
        assert rep.max_abs_error < ROUNDTRIP_MAX_ABS_ERROR
        assert rep.channel_order_equal
        assert replay_stats.finished
        assert replay_stats.samples_sent == SEGMENT_SAMPLES
        logger.info(
            "round-trip %s: max_abs_err=%.3e", rec_name, rep.max_abs_error
        )

    def test_commoneeg_metadata_preserved(self, rec_name: str) -> None:
        seg = _load_segment(rec_name, 0, 1500)
        recv, _, _ = replay_and_receive(
            seg, source_id=_unique(f"meta-{rec_name}")
        )
        assert recv.ch_names == seg.ch_names
        assert recv.ch_types == seg.ch_types
        assert recv.reference == seg.reference
        assert recv.coordinate_frame == seg.coordinate_frame
        assert recv.bads == seg.bads
        assert dict(recv.device_metadata) == dict(seg.device_metadata)
        assert recv.sfreq == seg.sfreq
        if seg.montage is None:
            assert recv.montage is None
        else:
            p1 = seg.montage.get_positions()
            p2 = recv.montage.get_positions()
            assert p1["coord_frame"] == p2["coord_frame"]
            assert set(p1["ch_pos"]) == set(p2["ch_pos"])
            for name, pos in p1["ch_pos"].items():
                assert np.allclose(pos, p2["ch_pos"][name], atol=1e-9)
            assert np.allclose(p1["nasion"], p2["nasion"], atol=1e-9)

    def test_effective_rate_and_timestamps(self, rec_name: str) -> None:
        seg = _load_segment(rec_name, 1000, 1000)
        recv, _, recv_stats = replay_and_receive(
            seg, source_id=_unique(f"rate-{rec_name}")
        )
        assert recv_stats.timestamps_monotonic
        rep = compare_roundtrip(seg, recv)
        assert rep.timestamps_monotonic
        rel = abs(rep.effective_rate_hz - seg.sfreq) / seg.sfreq
        assert rel < SFREQ_TOLERANCE
        # timestamps track the nominal cadence, not wall-clock jitter
        assert np.allclose(
            np.diff(recv.timestamps), 1.0 / seg.sfreq, atol=1e-6
        )


@pytest.mark.skipif(not RECORDINGS, reason="no local recordings")
class TestSloretaThroughLsl:
    """The received data must feed the validated pipeline identically."""

    @pytest.mark.parametrize("rec_name", RECORDING_NAMES)
    def test_sloreta_similarity_vs_direct_path(
        self, rec_name: str, sloreta_engine
    ) -> None:
        engine, _ = sloreta_engine
        seg = _load_segment(rec_name, 500, CADENCE_SAMPLES)
        recv, _, _ = replay_and_receive(
            seg, source_id=_unique(f"stc-{rec_name}")
        )
        config = default_config()
        t0 = 500 / seg.sfreq
        direct = engine.estimate_window(
            preprocess_window(seg.data, seg.sfreq, config), t0=t0
        ).data
        via_lsl = engine.estimate_window(
            preprocess_window(recv.data, recv.sfreq, config), t0=t0
        ).data
        assert direct.shape == via_lsl.shape
        assert np.isfinite(via_lsl).all()
        n1, n2 = np.linalg.norm(direct), np.linalg.norm(via_lsl)
        assert n1 > 0 and n2 > 0
        cos = float(np.sum(direct * via_lsl) / (n1 * n2))
        assert cos > SLORETA_MIN_COSINE, (
            f"{rec_name}: cosine {cos:.12f} below {SLORETA_MIN_COSINE}"
        )
        peak_direct = int(np.argmax(np.abs(direct).mean(axis=0)))
        peak_lsl = int(np.argmax(np.abs(via_lsl).mean(axis=0)))
        assert peak_direct == peak_lsl
        logger.info("sLORETA %s: cosine=%.12f peak=%d", rec_name, cos, peak_lsl)


# ---------------------------------------------------------------------------
# Realtime cadence
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not RECORDINGS, reason="no local recordings")
class TestRealtimeCadence:
    def test_nominal_cadence_replay(self) -> None:
        seg = _load_segment("eyeblinknishant", 500, CADENCE_SAMPLES)
        nominal = CADENCE_SAMPLES / seg.sfreq
        t0 = time.perf_counter()
        recv, replay_stats, recv_stats = replay_and_receive(
            seg, source_id=_unique("cadence"), speed=1.0, receive_timeout=30.0
        )
        wall = time.perf_counter() - t0
        rep = compare_roundtrip(seg, recv)
        assert rep.max_abs_error < ROUNDTRIP_MAX_ABS_ERROR
        assert replay_stats.finished
        assert recv_stats.timestamps_monotonic
        # receive duration within loose bounds of the nominal duration
        assert 0.4 * nominal < recv_stats.duration_seconds < 3.0 * nominal
        # wall time includes handshake/setup; generous upper bound only
        assert wall < 30.0
        logger.info(
            "cadence: nominal=%.2fs recv=%.2fs wall=%.2fs",
            nominal, recv_stats.duration_seconds, wall,
        )


# ---------------------------------------------------------------------------
# Lifecycle
# ---------------------------------------------------------------------------


class TestLifecycle:
    def test_start_without_handshake_refused(self) -> None:
        outlet = ReplayOutlet(make_synth_eeg(), source_id=_unique("life"))
        try:
            with pytest.raises(LSLError, match="perform_handshake"):
                outlet.start()
        finally:
            outlet.close()

    def test_double_start_refused(self) -> None:
        seg = make_synth_eeg()
        outlet = ReplayOutlet(seg, source_id=_unique("life"), speed=0.0)
        try:
            info = resolve_replay_stream(source_id=outlet.source_id, timeout=5.0)
            receiver = LSLReceiver(info)
            receiver.connect(timeout=5.0)
            perform_handshake(outlet, receiver, timeout=10.0)
            outlet.start()
            with pytest.raises(LSLError, match="already started"):
                outlet.start()
            receiver.receive(seg.n_times, timeout=10.0)
            outlet.wait(timeout=10.0)
        finally:
            outlet.close()

    def test_close_idempotent_and_stream_removed(self) -> None:
        sid = _unique("life")
        outlet = ReplayOutlet(make_synth_eeg(), source_id=sid)
        outlet.close()
        outlet.close()  # idempotent
        assert outlet.is_closed
        with pytest.raises(LSLError, match="no LSL stream"):
            resolve_replay_stream(source_id=sid, timeout=0.3)

    def test_context_manager_closes(self) -> None:
        sid = _unique("life")
        with ReplayOutlet(make_synth_eeg(), source_id=sid) as outlet:
            assert not outlet.is_closed
        assert outlet.is_closed
        with pytest.raises(LSLError, match="no LSL stream"):
            resolve_replay_stream(source_id=sid, timeout=0.3)

    def test_warmup_after_start_refused(self) -> None:
        seg = make_synth_eeg()
        outlet = ReplayOutlet(seg, source_id=_unique("life"), speed=1.0)
        try:
            info = resolve_replay_stream(source_id=outlet.source_id, timeout=5.0)
            receiver = LSLReceiver(info)
            receiver.connect(timeout=5.0)
            perform_handshake(outlet, receiver, timeout=10.0)
            outlet.start()
            with pytest.raises(LSLError, match="before start"):
                outlet.warmup()
            receiver.receive(seg.n_times, timeout=10.0)
            outlet.wait(timeout=10.0)
        finally:
            outlet.close()

    def test_handshake_rejects_mismatched_receiver(self) -> None:
        outlet = ReplayOutlet(make_synth_eeg(), source_id=_unique("life-a"))
        other_info = build_stream_info(
            make_synth_eeg(seed=8), source_id=_unique("life-b")
        )
        receiver = LSLReceiver(other_info)  # never connected
        try:
            with pytest.raises(LSLError, match="receiver connected to"):
                perform_handshake(outlet, receiver, timeout=0.5)
        finally:
            outlet.close()

    def test_stats_reflect_completed_run(self) -> None:
        seg = make_synth_eeg()
        _, replay_stats, recv_stats = replay_and_receive(
            seg, source_id=_unique("stats")
        )
        assert replay_stats.samples_total == SYNTH_N_TIMES
        assert replay_stats.samples_sent == SYNTH_N_TIMES
        assert replay_stats.finished
        assert replay_stats.timestamps_monotonic
        assert replay_stats.configured_srate == pytest.approx(SYNTH_SFREQ)
        assert replay_stats.duration_seconds >= 0
        assert recv_stats.samples_expected == SYNTH_N_TIMES
        assert recv_stats.samples_received == SYNTH_N_TIMES
        assert recv_stats.timestamps_monotonic


# ---------------------------------------------------------------------------
# Receiver validation (to_common_eeg / receive unit paths)
# ---------------------------------------------------------------------------


class TestReceiverValidation:
    def _receiver_for(self, eeg: CommonEEG) -> LSLReceiver:
        info = build_stream_info(eeg, source_id=_unique("val"))
        return LSLReceiver(info)

    def test_to_common_eeg_happy_path(self) -> None:
        eeg = make_synth_eeg()
        receiver = self._receiver_for(eeg)
        data = eeg.data.T  # (n_times, n_channels) as received from LSL
        stamps = eeg.timestamps
        out = receiver.to_common_eeg(data, stamps)
        assert out.ch_names == eeg.ch_names
        assert out.data.shape == eeg.data.shape
        assert np.allclose(out.data, eeg.data)

    def test_rejects_wrong_shape(self) -> None:
        receiver = self._receiver_for(make_synth_eeg())
        with pytest.raises(LSLError, match="expected data shaped"):
            receiver.to_common_eeg(
                np.zeros((10, 3)), np.arange(10) / SYNTH_SFREQ
            )

    def test_rejects_timestamp_count_mismatch(self) -> None:
        receiver = self._receiver_for(make_synth_eeg())
        with pytest.raises(LSLError, match="timestamps"):
            receiver.to_common_eeg(
                np.zeros((10, SYNTH_N_CHANNELS)), np.arange(9) / SYNTH_SFREQ
            )

    def test_rejects_too_few_samples(self) -> None:
        receiver = self._receiver_for(make_synth_eeg())
        with pytest.raises(LSLError, match="at least 2 samples"):
            receiver.to_common_eeg(
                np.zeros((1, SYNTH_N_CHANNELS)), np.zeros(1)
            )

    def test_rejects_non_finite(self) -> None:
        receiver = self._receiver_for(make_synth_eeg())
        data = np.zeros((10, SYNTH_N_CHANNELS))
        data[3, 1] = np.nan
        with pytest.raises(LSLError, match="non-finite"):
            receiver.to_common_eeg(data, np.arange(10) / SYNTH_SFREQ)

    def test_rejects_non_monotonic_timestamps(self) -> None:
        receiver = self._receiver_for(make_synth_eeg())
        stamps = np.arange(10) / SYNTH_SFREQ
        stamps[5] = stamps[4]
        with pytest.raises(LSLError, match="strictly increasing"):
            receiver.to_common_eeg(np.zeros((10, SYNTH_N_CHANNELS)), stamps)

    def test_rejects_sfreq_beyond_tolerance(self) -> None:
        eeg = make_synth_eeg()
        info = build_stream_info(eeg, source_id=_unique("val-sfreq"))
        receiver = LSLReceiver(info)
        stamps = np.arange(10) / (SYNTH_SFREQ / 2)  # 250 Hz vs nominal 500
        with pytest.raises(LSLError, match="sampling rate"):
            receiver.to_common_eeg(np.zeros((10, SYNTH_N_CHANNELS)), stamps)

    def test_rejects_unsupported_convention(self) -> None:
        import json

        import pylsl

        info = pylsl.StreamInfo(
            "bad", "EEG", 2, SYNTH_SFREQ, "float32", _unique("val-conf")
        )
        info.desc().append_child_value(
            "metadata_json",
            json.dumps({"convention": "something-else/v9"}),
        )
        receiver = LSLReceiver(info)
        with pytest.raises(LSLError, match="metadata convention"):
            receiver.to_common_eeg(
                np.zeros((10, 2)), np.arange(10) / SYNTH_SFREQ
            )

    def test_rejects_missing_metadata(self) -> None:
        import pylsl

        info = pylsl.StreamInfo(
            "bad", "EEG", 2, SYNTH_SFREQ, "float32", _unique("val-miss")
        )
        receiver = LSLReceiver(info)
        with pytest.raises(LSLError, match="metadata convention"):
            receiver.to_common_eeg(
                np.zeros((10, 2)), np.arange(10) / SYNTH_SFREQ
            )

    def test_receive_before_connect_refused(self) -> None:
        receiver = self._receiver_for(make_synth_eeg())
        with pytest.raises(LSLError, match="not connected"):
            receiver.receive(10, timeout=0.1)

    def test_receive_rejects_bad_count(self) -> None:
        seg = make_synth_eeg()
        outlet = ReplayOutlet(seg, source_id=_unique("val-cnt"))
        try:
            info = resolve_replay_stream(source_id=outlet.source_id, timeout=5.0)
            receiver = LSLReceiver(info)
            receiver.connect(timeout=5.0)
            with pytest.raises(LSLError, match="n_samples"):
                receiver.receive(0, timeout=0.1)
            receiver.close()
        finally:
            outlet.close()


# ---------------------------------------------------------------------------
# Round-trip comparison helpers
# ---------------------------------------------------------------------------


class TestCompareRoundTrip:
    def test_identical_is_exact(self) -> None:
        eeg = make_synth_eeg()
        rep = compare_roundtrip(eeg, eeg)
        assert rep.exact
        assert rep.sample_count_difference == 0
        assert rep.channel_order_equal
        assert rep.timestamps_monotonic
        assert rep.effective_rate_hz == pytest.approx(SYNTH_SFREQ)

    def test_shape_mismatch_raises(self) -> None:
        a = make_synth_eeg(seed=1)
        b = make_synth_eeg(seed=1, data=np.zeros((SYNTH_N_CHANNELS, 100)),
                           timestamps=np.arange(100) / SYNTH_SFREQ)
        with pytest.raises(LSLError, match="shape mismatch"):
            compare_roundtrip(a, b)


# ---------------------------------------------------------------------------
# slice_commoneeg (added for Phase 7 segmentation)
# ---------------------------------------------------------------------------


class TestSliceCommoneeg:
    def test_slice_preserves_metadata_and_values(self) -> None:
        eeg = make_synth_eeg(seed=3)
        seg = slice_commoneeg(eeg, 100, 200)
        assert seg.data.shape == (SYNTH_N_CHANNELS, 200)
        assert np.array_equal(seg.data, eeg.data[:, 100:300])
        assert seg.ch_names == eeg.ch_names
        assert seg.sfreq == eeg.sfreq
        assert seg.reference == eeg.reference
        assert seg.coordinate_frame == eeg.coordinate_frame
        assert dict(seg.device_metadata) == dict(eeg.device_metadata)

    def test_slice_rejects_out_of_range(self) -> None:
        from brain_sloreta.recordings import RecordingError

        eeg = make_synth_eeg()
        with pytest.raises(RecordingError, match="exceeds"):
            slice_commoneeg(eeg, SYNTH_N_TIMES - 10, 20)
