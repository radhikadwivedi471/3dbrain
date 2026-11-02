"""Common EEG representation and (later) LSL acquisition boundary.

Responsibilities
----------------
* ``CommonEEG``: transport-agnostic internal representation of EEG data.
* LSL stream discovery, metadata extraction and sample reception
  (implemented in the LSL acquisition phases).

This module never performs source-localization calculations.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np
from numpy.typing import NDArray

#: Channel types accepted by the V1 scientific pipeline.
SUPPORTED_CH_TYPES: frozenset[str] = frozenset(
    {"eeg", "eog", "ecg", "emg", "misc", "stim"}
)

#: Allowed coordinate-frame identifiers (free-form extension permitted,
#: but an empty frame is never valid).
KNOWN_COORDINATE_FRAMES: frozenset[str] = frozenset(
    {"unknown", "head", "fsaverage", "ras", "mri"}
)


class EEGValidationError(ValueError):
    """Raised when incoming EEG data or metadata is scientifically invalid."""


def _as_str_tuple(values: Any, name: str) -> tuple[str, ...]:
    try:
        out = tuple(str(v) for v in values)
    except TypeError as exc:
        raise EEGValidationError(f"{name} must be an iterable of strings.") from exc
    if not out:
        raise EEGValidationError(f"{name} must not be empty.")
    return out


@dataclass(frozen=True)
class CommonEEG:
    """Transport-agnostic EEG representation.

    The scientific engine operates exclusively on this representation;
    it must not know whether data arrived from LiveAmp, replay, or a
    custom source.

    Attributes
    ----------
    data
        EEG samples, shape ``(n_channels, n_times)``.
    timestamps
        Sample timestamps in seconds, shape ``(n_times,)``,
        strictly increasing.
    sfreq
        Sampling frequency in Hz (> 0).
    ch_names
        Unique channel names, length ``n_channels``.
    ch_types
        Channel types (see :data:`SUPPORTED_CH_TYPES`), same length as
        ``ch_names``.
    montage
        Optional electrode montage / digitization. ``None`` means
        electrode geometry is not yet known.
    coordinate_frame
        Identifier of the montage coordinate frame.
    reference
        Description of the recording reference.
    bads
        Names of channels currently marked bad.
    device_metadata
        Transport/device-specific metadata retained for diagnostics.
    """

    data: NDArray[np.floating]
    timestamps: NDArray[np.floating]
    sfreq: float
    ch_names: tuple[str, ...]
    ch_types: tuple[str, ...]
    montage: Any | None = None
    coordinate_frame: str = "unknown"
    reference: str = "unknown"
    bads: tuple[str, ...] = ()
    device_metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        data = np.asarray(self.data, dtype=float)
        if data.ndim != 2:
            raise EEGValidationError(
                f"data must be 2-D (n_channels, n_times), got shape {data.shape}."
            )
        object.__setattr__(self, "data", data)

        timestamps = np.asarray(self.timestamps, dtype=float).ravel()
        object.__setattr__(self, "timestamps", timestamps)

        ch_names = _as_str_tuple(self.ch_names, "ch_names")
        ch_types = _as_str_tuple(self.ch_types, "ch_types")
        object.__setattr__(self, "ch_names", ch_names)
        object.__setattr__(self, "ch_types", ch_types)

        if len(set(ch_names)) != len(ch_names):
            raise EEGValidationError("ch_names must be unique.")
        if len(ch_names) != len(ch_types):
            raise EEGValidationError(
                f"ch_names ({len(ch_names)}) and ch_types ({len(ch_types)}) "
                "must have the same length."
            )
        if data.shape[0] != len(ch_names):
            raise EEGValidationError(
                f"data has {data.shape[0]} channels but {len(ch_names)} "
                "channel names were provided."
            )
        if timestamps.shape[0] != data.shape[1]:
            raise EEGValidationError(
                f"data has {data.shape[1]} samples but "
                f"{timestamps.shape[0]} timestamps were provided."
            )
        if not np.isfinite(self.sfreq) or self.sfreq <= 0:
            raise EEGValidationError(f"sfreq must be > 0, got {self.sfreq}.")
        if timestamps.shape[0] > 1 and not np.all(np.diff(timestamps) > 0):
            raise EEGValidationError("timestamps must be strictly increasing.")

        unsupported = sorted(set(ch_types) - SUPPORTED_CH_TYPES)
        if unsupported:
            raise EEGValidationError(
                f"unsupported channel types: {unsupported}. "
                f"Supported: {sorted(SUPPORTED_CH_TYPES)}."
            )

        if not isinstance(self.coordinate_frame, str) or not self.coordinate_frame:
            raise EEGValidationError("coordinate_frame must be a non-empty string.")
        if not isinstance(self.reference, str) or not self.reference:
            raise EEGValidationError("reference must be a non-empty string.")

        bads = _as_str_tuple(self.bads, "bads") if len(self.bads) else ()
        unknown_bads = sorted(set(bads) - set(ch_names))
        if unknown_bads:
            raise EEGValidationError(
                f"bads contains names not present in ch_names: {unknown_bads}."
            )
        object.__setattr__(self, "bads", bads)

        object.__setattr__(
            self, "device_metadata", MappingProxyType(dict(self.device_metadata))
        )

    @property
    def n_channels(self) -> int:
        """Number of channels."""
        return int(self.data.shape[0])

    @property
    def n_times(self) -> int:
        """Number of time samples."""
        return int(self.data.shape[1])

    @property
    def duration(self) -> float:
        """Duration of the contained data in seconds."""
        return self.n_times / self.sfreq

    def eeg_channel_indices(self) -> NDArray[np.intp]:
        """Indices of channels of type ``"eeg"``."""
        return np.array(
            [i for i, t in enumerate(self.ch_types) if t == "eeg"], dtype=np.intp
        )
