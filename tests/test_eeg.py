"""Tests for the CommonEEG transport-agnostic data model."""

from __future__ import annotations

import numpy as np
import pytest

from brain_sloreta.eeg import EEGValidationError, CommonEEG

SFREQ = 500.0
N_CHANNELS = 4
N_TIMES = 1000


def make_common_eeg(**overrides: object) -> CommonEEG:
    kwargs: dict[str, object] = {
        "data": np.zeros((N_CHANNELS, N_TIMES)),
        "timestamps": np.arange(N_TIMES) / SFREQ,
        "sfreq": SFREQ,
        "ch_names": ("Fp1", "Fp2", "Cz", "Oz"),
        "ch_types": ("eeg", "eeg", "eeg", "eeg"),
        "coordinate_frame": "head",
        "reference": "Cz",
    }
    kwargs.update(overrides)
    return CommonEEG(**kwargs)  # type: ignore[arg-type]


class TestConstruction:
    def test_valid_construction(self) -> None:
        eeg = make_common_eeg()
        assert eeg.n_channels == N_CHANNELS
        assert eeg.n_times == N_TIMES
        assert eeg.duration == pytest.approx(N_TIMES / SFREQ)
        assert eeg.ch_names == ("Fp1", "Fp2", "Cz", "Oz")

    def test_eeg_channel_indices(self) -> None:
        eeg = make_common_eeg(ch_types=("eeg", "eog", "eeg", "stim"))
        indices = eeg.eeg_channel_indices()
        assert indices.tolist() == [0, 2]

    def test_no_eeg_channels_returns_empty(self) -> None:
        eeg = make_common_eeg(ch_types=("eog", "ecg", "misc", "stim"))
        assert eeg.eeg_channel_indices().size == 0

    def test_device_metadata_read_only(self) -> None:
        eeg = make_common_eeg(device_metadata={"device": "LiveAmp 32"})
        with pytest.raises(TypeError):
            eeg.device_metadata["device"] = "other"  # type: ignore[index]

    def test_data_is_copied_to_float(self) -> None:
        raw = np.ones((N_CHANNELS, N_TIMES), dtype=np.int16)
        eeg = make_common_eeg(data=raw)
        assert eeg.data.dtype == np.float64


class TestValidation:
    def test_rejects_1d_data(self) -> None:
        with pytest.raises(EEGValidationError, match="2-D"):
            make_common_eeg(data=np.zeros(N_TIMES))

    def test_rejects_channel_count_mismatch(self) -> None:
        with pytest.raises(EEGValidationError, match="channels"):
            make_common_eeg(data=np.zeros((3, N_TIMES)))

    def test_rejects_timestamp_length_mismatch(self) -> None:
        with pytest.raises(EEGValidationError, match="timestamps"):
            make_common_eeg(timestamps=np.arange(N_TIMES - 1) / SFREQ)

    def test_rejects_duplicate_channel_names(self) -> None:
        with pytest.raises(EEGValidationError, match="unique"):
            make_common_eeg(ch_names=("Fp1", "Fp1", "Cz", "Oz"))

    def test_rejects_name_type_length_mismatch(self) -> None:
        with pytest.raises(EEGValidationError, match="same length"):
            make_common_eeg(ch_types=("eeg", "eeg", "eeg"))

    def test_rejects_nonpositive_sfreq(self) -> None:
        with pytest.raises(EEGValidationError, match="sfreq"):
            make_common_eeg(sfreq=0.0)

    def test_rejects_non_increasing_timestamps(self) -> None:
        ts = np.arange(N_TIMES) / SFREQ
        ts[10] = ts[9]
        with pytest.raises(EEGValidationError, match="increasing"):
            make_common_eeg(timestamps=ts)

    def test_rejects_unsupported_channel_type(self) -> None:
        with pytest.raises(EEGValidationError, match="unsupported"):
            make_common_eeg(ch_types=("eeg", "resp", "eeg", "eeg"))

    def test_rejects_unknown_bad_channel(self) -> None:
        with pytest.raises(EEGValidationError, match="bads"):
            make_common_eeg(bads=("NOT_A_CHANNEL",))

    def test_rejects_empty_channel_names(self) -> None:
        with pytest.raises(EEGValidationError, match="ch_names"):
            make_common_eeg(ch_names=())

    def test_rejects_empty_coordinate_frame(self) -> None:
        with pytest.raises(EEGValidationError, match="coordinate_frame"):
            make_common_eeg(coordinate_frame="")

    def test_rejects_empty_reference(self) -> None:
        with pytest.raises(EEGValidationError, match="reference"):
            make_common_eeg(reference="")

    def test_accepts_mixed_supported_types(self) -> None:
        eeg = make_common_eeg(ch_types=("eeg", "eog", "ecg", "stim"))
        assert eeg.n_channels == 4
