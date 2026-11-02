"""Unit tests for the Device Analyzer (Phase 3)."""

from __future__ import annotations

import mne
import numpy as np
import pytest

from brain_sloreta.config import default_config
from brain_sloreta.device import (
    MIN_EEG_CHANNELS,
    analyze_eeg,
    info_with_geometry,
    make_mne_info,
)
from brain_sloreta.eeg import CommonEEG

SFREQ = 500.0
N_TIMES = 10
EEG_NAMES = ("Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2", "Fz", "Cz")


def standard_montage_for(names: tuple[str, ...]) -> mne.channels.DigMontage:
    """Restricted standard 10-20 montage for the given channel names."""
    standard = mne.channels.make_standard_montage("standard_1020")
    positions = standard.get_positions()
    ch_pos = {name: np.asarray(positions["ch_pos"][name]) for name in names}
    return mne.channels.make_dig_montage(
        ch_pos=ch_pos,
        nasion=np.asarray(positions["nasion"]),
        lpa=np.asarray(positions["lpa"]),
        rpa=np.asarray(positions["rpa"]),
        coord_frame=str(positions["coord_frame"]),
    )


def make_eeg(
    *,
    ch_names: tuple[str, ...] = EEG_NAMES,
    ch_types: tuple[str, ...] | None = None,
    montage: mne.channels.DigMontage | None = None,
    sfreq: float = SFREQ,
    coordinate_frame: str = "head",
    reference: str = "Cz",
    bads: tuple[str, ...] = (),
) -> CommonEEG:
    if ch_types is None:
        ch_types = tuple("eeg" for _ in ch_names)
    n_ch = len(ch_names)
    return CommonEEG(
        data=np.zeros((n_ch, N_TIMES)),
        timestamps=np.arange(N_TIMES) / sfreq,
        sfreq=sfreq,
        ch_names=ch_names,
        ch_types=ch_types,
        montage=montage,
        coordinate_frame=coordinate_frame,
        reference=reference,
        bads=bads,
    )


class TestValidSetups:
    def test_stream_montage_ok(self) -> None:
        montage = standard_montage_for(EEG_NAMES)
        eeg = make_eeg(montage=montage)
        report = analyze_eeg(eeg)
        assert report.ok
        assert report.issues == ()
        assert report.geometry is not None
        assert report.geometry.source == "stream"
        assert report.geometry.coordinate_frame == str(
            montage.get_positions()["coord_frame"]
        )
        assert report.geometry.ch_names == EEG_NAMES

    def test_configured_montage_ok(self) -> None:
        eeg = make_eeg(montage=None)
        report = analyze_eeg(eeg, montage_name="standard_1020")
        assert report.ok
        assert report.geometry is not None
        assert report.geometry.source == "configured_montage"

    def test_extra_non_eeg_channels_ok(self) -> None:
        names = EEG_NAMES + ("STI 014", "EOG")
        types = tuple("eeg" for _ in EEG_NAMES) + ("stim", "eog")
        eeg = make_eeg(
            ch_names=names,
            ch_types=types,
            montage=standard_montage_for(EEG_NAMES),
        )
        report = analyze_eeg(eeg)
        assert report.ok
        assert report.n_eeg_channels == len(EEG_NAMES)
        assert report.geometry is not None
        assert set(report.geometry.ch_names) == set(EEG_NAMES)

    def test_restricted_montage_has_fiducials(self) -> None:
        eeg = make_eeg(montage=standard_montage_for(EEG_NAMES))
        report = analyze_eeg(eeg)
        assert report.geometry is not None
        pos = report.geometry.montage.get_positions()
        assert pos["nasion"] is not None
        assert pos["lpa"] is not None
        assert pos["rpa"] is not None

    def test_unknown_reference_is_warning_not_issue(self) -> None:
        eeg = make_eeg(montage=standard_montage_for(EEG_NAMES), reference="unknown")
        report = analyze_eeg(eeg)
        assert report.ok
        assert any("reference" in w for w in report.warnings)

    def test_slightly_off_sfreq_is_warning(self) -> None:
        eeg = make_eeg(montage=standard_montage_for(EEG_NAMES), sfreq=490.0)
        report = analyze_eeg(eeg)
        assert report.ok
        assert any("sampling rate" in w for w in report.warnings)


class TestInvalidSetups:
    def test_missing_geometry_refuses_to_guess(self) -> None:
        eeg = make_eeg(montage=None)
        report = analyze_eeg(eeg)
        assert not report.ok
        assert report.geometry is None
        assert any("refusing to guess" in issue for issue in report.issues)

    def test_configured_montage_not_covering_channels(self) -> None:
        names = EEG_NAMES[:-1] + ("TP999",)
        eeg = make_eeg(ch_names=names, montage=None)
        report = analyze_eeg(eeg, montage_name="standard_1020")
        assert not report.ok
        assert any("does not cover" in issue for issue in report.issues)

    def test_stream_montage_missing_channel(self) -> None:
        eeg = make_eeg(montage=standard_montage_for(EEG_NAMES[:-1]))
        report = analyze_eeg(eeg)
        assert not report.ok
        assert any("does not cover" in issue for issue in report.issues)

    def test_too_few_eeg_channels(self) -> None:
        names = EEG_NAMES[: MIN_EEG_CHANNELS - 1]
        eeg = make_eeg(ch_names=names, montage=standard_montage_for(names))
        report = analyze_eeg(eeg)
        assert not report.ok
        assert any("at least" in issue for issue in report.issues)

    def test_wrong_sampling_rate_blocks(self) -> None:
        eeg = make_eeg(montage=standard_montage_for(EEG_NAMES), sfreq=250.0)
        report = analyze_eeg(eeg)
        assert not report.ok
        assert any("sampling rate" in issue for issue in report.issues)

    def test_invalid_montage_name(self) -> None:
        eeg = make_eeg(montage=None)
        report = analyze_eeg(eeg, montage_name="not_a_montage")
        assert not report.ok
        assert any("invalid" in issue for issue in report.issues)

    def test_no_eeg_channels(self) -> None:
        names = ("STI 014", "EOG", "ECG", "EMG", "MISC", "STI 001", "STI 002", "STI 003")
        types = ("stim", "eog", "ecg", "emg", "misc", "stim", "stim", "stim")
        eeg = make_eeg(ch_names=names, ch_types=types)
        report = analyze_eeg(eeg)
        assert not report.ok
        assert report.n_eeg_channels == 0


class TestMneInfo:
    def test_make_mne_info(self) -> None:
        eeg = make_eeg(bads=("O2",))
        info = make_mne_info(eeg)
        assert info["ch_names"] == list(EEG_NAMES)
        assert float(info["sfreq"]) == SFREQ
        assert info["bads"] == ["O2"]
        types = {ch["ch_name"]: ch["kind"] for ch in info["chs"]}
        assert types["Fp1"] == mne.io.constants.FIFF.FIFFV_EEG_CH

    def test_info_with_geometry_has_dig_points(self) -> None:
        eeg = make_eeg(
            ch_names=EEG_NAMES + ("STI 014",),
            ch_types=tuple("eeg" for _ in EEG_NAMES) + ("stim",),
            montage=standard_montage_for(EEG_NAMES),
        )
        report = analyze_eeg(eeg)
        assert report.ok and report.geometry is not None
        info = info_with_geometry(eeg, report.geometry)
        assert len(info["dig"]) >= len(EEG_NAMES)
