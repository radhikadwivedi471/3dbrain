"""Recorded BrainVision EEG loading for Phase 6 validation (offline only).

Responsibilities
----------------
* Discover local BrainVision recordings (``.vhdr`` triplets) read-only.
* Load them with the MNE BrainVision reader.
* Bridge a loaded recording into :class:`~brain_sloreta.eeg.CommonEEG`
  (the acquisition-boundary representation) so the Device Analyzer and the
  scientific pipeline operate exactly as they will on a live stream.

This module never modifies, moves, or copies recordings, and never
downloads external datasets (master spec: local real data only).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mne
import numpy as np

from brain_sloreta.config import ScientificConfig, default_config
from brain_sloreta.eeg import CommonEEG
from brain_sloreta.logging_setup import get_logger

logger = get_logger("recordings")

#: Environment variable overriding the recordings directory.
RECORDINGS_DIR_ENV: str = "BRAIN_SLORETA_RECORDINGS_DIR"

#: Reference description for these LiveAmp recordings: the amplifier
#: used a common reference electrode whose name is not encoded in the
#: per-channel BrainVision header fields, so the honest label is
#: ``"unknown"`` (the Device Analyzer will surface a warning).
RECORDING_REFERENCE: str = "unknown"


class RecordingError(RuntimeError):
    """Raised when a local recording cannot be located or loaded."""


@dataclass(frozen=True)
class RecordingInfo:
    """Identity of one discovered BrainVision recording."""

    name: str
    vhdr_path: Path
    eeg_path: Path
    vmrk_path: Path

    @property
    def exists(self) -> bool:
        """True when the complete triplet (vhdr/eeg/vmrk) is present."""
        return self.vhdr_path.is_file() and self.eeg_path.is_file() and (
            self.vmrk_path.is_file()
        )


def default_recordings_dir() -> Path:
    """Return the active project's local recordings directory.

    Priority: the ``BRAIN_SLORETA_RECORDINGS_DIR`` environment variable,
    then ``<project root>/eeg data`` (the Phase 9 location). No path
    outside the active project is consulted.
    """
    env = os.environ.get(RECORDINGS_DIR_ENV)
    if env:
        return Path(env)
    from brain_sloreta.config import PROJECT_ROOT

    return PROJECT_ROOT / "eeg data"


def discover_recordings(directory: Path | None = None) -> tuple[RecordingInfo, ...]:
    """Discover BrainVision ``.vhdr`` recordings (read-only).

    A recording is reported only when its referenced ``.eeg`` data file
    exists alongside the header; the ``.vmrk`` marker file is optional
    but reported.
    """
    directory = Path(directory) if directory is not None else default_recordings_dir()
    if not directory.is_dir():
        logger.warning("Recordings directory not found: %s", directory)
        return ()

    found: list[RecordingInfo] = []
    for vhdr in sorted(directory.glob("*.vhdr")):
        stem = vhdr.stem
        eeg = vhdr.with_suffix(".eeg")
        vmrk = vhdr.with_suffix(".vmrk")
        if not eeg.is_file():
            logger.warning("Skipping %s: referenced .eeg data file missing.", vhdr.name)
            continue
        found.append(
            RecordingInfo(
                name=stem,
                vhdr_path=vhdr,
                eeg_path=eeg,
                vmrk_path=vmrk,
            )
        )
    logger.info(
        "Discovered %d BrainVision recording(s) in %s.", len(found), directory
    )
    return tuple(found)


def load_recording(vhdr_path: Path, preload: bool = True) -> mne.io.RawBrainVision:
    """Load one BrainVision recording with the MNE reader (read-only)."""
    vhdr_path = Path(vhdr_path)
    if not vhdr_path.is_file():
        raise RecordingError(f"recording header not found: {vhdr_path}")
    try:
        raw = mne.io.read_raw_brainvision(
            str(vhdr_path), preload=preload, verbose="error"
        )
    except Exception as exc:
        raise RecordingError(f"failed to load {vhdr_path.name}: {exc}") from exc
    logger.info(
        "Loaded %s: %d channels, %.1f Hz, %.1f s.",
        vhdr_path.name,
        len(raw.ch_names),
        raw.info["sfreq"],
        float(raw.times[-1] - raw.times[0]) if len(raw.times) else 0.0,
    )
    return raw


def recording_to_commoneeg(
    raw: mne.io.Raw,
    reference: str = RECORDING_REFERENCE,
    source_name: str | None = None,
) -> CommonEEG:
    """Bridge a loaded recording into the transport-agnostic CommonEEG model.

    Data are taken verbatim from the MNE raw object (volts); channel
    names/types/order and the actual sampling frequency are preserved.
    No montage is attached here — electrode geometry is resolved later by
    the Device Analyzer via an explicitly configured standard montage
    (never inferred from the device name).
    """
    data = np.asarray(raw.get_data(), dtype=float)
    ch_names = tuple(str(n) for n in raw.ch_names)
    ch_types = tuple(raw.get_channel_types())
    timestamps = np.asarray(raw.times, dtype=float)
    device_metadata = {
        "source": "brainvision",
        "source_name": source_name or Path(raw.filenames[0]).stem,
        "mne_reader": "read_raw_brainvision",
        "n_annotations": len(raw.annotations),
    }
    return CommonEEG(
        data=data,
        timestamps=timestamps,
        sfreq=float(raw.info["sfreq"]),
        ch_names=ch_names,
        ch_types=ch_types,
        montage=None,
        coordinate_frame="unknown",
        reference=reference,
        bads=tuple(raw.info["bads"]),
        device_metadata=device_metadata,
    )


def extract_window(
    eeg: CommonEEG,
    start_sample: int,
    n_samples: int,
) -> np.ndarray:
    """Extract one ``(n_channels, n_samples)`` window from a CommonEEG.

    Raises
    ------
    RecordingError
        When the requested window exceeds the available samples.
    """
    if start_sample < 0:
        raise RecordingError(f"start_sample must be >= 0, got {start_sample}.")
    stop = start_sample + n_samples
    if stop > eeg.n_times:
        raise RecordingError(
            f"window [{start_sample}:{stop}] exceeds recording length "
            f"({eeg.n_times} samples)."
        )
    return np.asarray(eeg.data[:, start_sample:stop], dtype=float)


def slice_commoneeg(
    eeg: CommonEEG,
    start_sample: int,
    n_samples: int,
) -> CommonEEG:
    """Slice a segment out of a CommonEEG, preserving all metadata.

    Used to feed a bounded, actual segment of a recording into the LSL
    replay transport without altering any samples.
    """
    data = extract_window(eeg, start_sample, n_samples)
    timestamps = np.asarray(
        eeg.timestamps[start_sample : start_sample + n_samples], dtype=float
    )
    return CommonEEG(
        data=data,
        timestamps=timestamps,
        sfreq=eeg.sfreq,
        ch_names=eeg.ch_names,
        ch_types=eeg.ch_types,
        montage=eeg.montage,
        coordinate_frame=eeg.coordinate_frame,
        reference=eeg.reference,
        bads=eeg.bads,
        device_metadata=dict(eeg.device_metadata),
    )


def prepare_recorded_pipeline(
    anatomy: Any,
    device_report: Any,
    config: Any | None = None,
) -> tuple[Any, Any]:
    """Build (or load from cache) forward + inverse + sLORETA engine for a
    validated recording setup.

    Phase 6 reference decision (documented): the recordings' hardware
    reference is unknown/common (flagged as a warning by the Device
    Analyzer); the analysis therefore uses an **average reference**, the
    standard convention for 32-channel scalp EEG, so the inverse operator
    carries the matching average-reference projector (rank n-1). This
    keeps data, forward and inverse in one consistent reference space.
    """
    import dataclasses

    from brain_sloreta.model import prepare_forward, prepare_inverse
    from brain_sloreta.sloreta import SloretaEngine

    if getattr(device_report, "ok", False) is not True:
        raise RecordingError("device validation failed; refusing to build pipeline.")
    geometry = dataclasses.replace(device_report.geometry, reference="average")
    config = config or default_config()
    # Bad channels flagged by the analyzer/reader must reach the inverse
    # operator (they are excluded from the data the operator is built for).
    # An unknown name is an inconsistency, never something to drop silently.
    summary = getattr(device_report, "metadata_summary", None) or {}
    bads = tuple(str(b) for b in summary.get("bads", ()))
    unknown = sorted(set(bads) - set(geometry.ch_names))
    if unknown:
        raise RecordingError(
            f"bad channels not present in the validated geometry: {unknown}"
        )
    anatomy_obj = anatomy
    forward = prepare_forward(anatomy_obj, geometry, config, use_cache=True)
    inverse = prepare_inverse(forward, config, bads=bads, use_cache=True)
    engine = SloretaEngine(inverse, config)
    return engine, geometry
