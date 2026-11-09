"""Shared loaders for the local BrainVision recording(s).

The recorded-data tests (Phases 6/7/10) all repeat the same three steps:
find the reference recording, load it once per session, and slice a
CommonEEG window out of it. Loading the multi-megabyte BrainVision file is
not free, so every loader caches its result for the life of the process.
"""

from __future__ import annotations

from functools import lru_cache

import pytest

from brain_sloreta.eeg import CommonEEG
from brain_sloreta.recordings import (
    RecordingInfo,
    discover_recordings,
    load_recording,
    recording_to_commoneeg,
    slice_commoneeg,
)

#: The project's single test recording (every test/driver uses this one).
REFERENCE_RECORDING: str = "eyeblinknishant"


def find_recording(name: str = REFERENCE_RECORDING) -> RecordingInfo:
    """The named recording, or ``pytest.skip`` when it is not on disk."""
    rec = next((r for r in discover_recordings() if r.name == name), None)
    if rec is None:
        pytest.skip(
            f"recording {name!r} not found (set BRAIN_SLORETA_RECORDINGS_DIR)"
        )
    return rec


@lru_cache(maxsize=None)
def load_raw(name: str = REFERENCE_RECORDING):
    """One MNE ``Raw`` per recording per session (read-only)."""
    return load_recording(find_recording(name).vhdr_path)


def load_eeg(name: str = REFERENCE_RECORDING) -> CommonEEG:
    """Whole-recording ``CommonEEG`` (raw cached, rebuilt per call)."""
    return recording_to_commoneeg(load_raw(name), source_name=name)


@lru_cache(maxsize=None)
def load_segment(name: str, start: int, n_samples: int) -> CommonEEG:
    """``n_samples`` samples from ``start``, cached by ``(name, start, n)``."""
    return slice_commoneeg(load_eeg(name), start, n_samples)
