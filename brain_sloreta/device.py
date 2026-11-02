"""EEG setup validation — the Device Analyzer.

Scientifically validates an incoming EEG setup (channels, electrode
geometry, montage, reference, coordinate frame) and reports exactly what
information is missing or ambiguous.

Critical rule: electrode geometry is NEVER inferred from a device name.
A standard montage is used only when explicitly configured by the operator
and only when it reliably matches the channel configuration.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import mne
import numpy as np

from brain_sloreta.config import ScientificConfig, default_config
from brain_sloreta.eeg import CommonEEG
from brain_sloreta.logging_setup import get_logger

logger = get_logger("device")

#: Minimum number of EEG channels for V1 source localization.
#: Below this, an sLORETA solution is not scientifically meaningful.
MIN_EEG_CHANNELS: int = 8

#: Relative tolerance when checking stream sfreq against the configured
#: expected sampling rate before raising a blocking issue.
SFREQ_TOLERANCE: float = 0.05


class DeviceValidationError(RuntimeError):
    """Raised when the EEG setup cannot be validated for source localization."""


@dataclass(frozen=True)
class ElectrodeGeometry:
    """Validated electrode geometry ready for forward-model computation.

    Attributes
    ----------
    montage
        Restricted MNE dig montage covering exactly the EEG channels.
    ch_names
        EEG channel names covered by the montage (order preserved).
    coordinate_frame
        Montage coordinate frame (e.g. ``"head"``).
    reference
        Description of the recording reference.
    source
        How the geometry was obtained: ``"stream"`` (positions arrived with
        the data) or ``"configured_montage"`` (explicit operator choice).
    """

    montage: mne.channels.DigMontage
    ch_names: tuple[str, ...]
    coordinate_frame: str
    reference: str
    source: str


@dataclass(frozen=True)
class DeviceReport:
    """Outcome of validating an EEG setup for source localization."""

    ok: bool
    n_channels: int
    n_eeg_channels: int
    sfreq: float
    issues: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    geometry: ElectrodeGeometry | None = None
    metadata_summary: dict[str, Any] = field(default_factory=dict)


def _restricted_montage(
    montage: mne.channels.DigMontage,
    eeg_names: tuple[str, ...],
    what: str,
) -> tuple[mne.channels.DigMontage | None, list[str]]:
    """Restrict ``montage`` to ``eeg_names``; return (montage, missing_names)."""
    positions = montage.get_positions()
    full_pos: dict[str, np.ndarray] = {
        name: np.asarray(pos) for name, pos in positions["ch_pos"].items()
    }
    missing = [name for name in eeg_names if name not in full_pos]
    if missing:
        return None, missing
    ch_pos = {name: full_pos[name] for name in eeg_names}
    nasion, lpa, rpa = positions.get("nasion"), positions.get("lpa"), positions.get("rpa")
    if nasion is None or lpa is None or rpa is None:
        return None, [f"{what}: montage lacks fiducials (nasion/lpa/rpa)"]
    restricted = mne.channels.make_dig_montage(
        ch_pos=ch_pos,
        nasion=np.asarray(nasion),
        lpa=np.asarray(lpa),
        rpa=np.asarray(rpa),
        coord_frame=str(positions["coord_frame"]),
    )
    return restricted, []


def _geometry_from_stream(
    eeg: CommonEEG, issues: list[str], warnings: list[str]
) -> ElectrodeGeometry | None:
    """Build geometry from positions that arrived with the stream."""
    eeg_names = tuple(eeg.ch_names[i] for i in eeg.eeg_channel_indices())
    restricted, missing = _restricted_montage(eeg.montage, eeg_names, "stream montage")
    if restricted is None:
        issues.append(
            "stream montage does not cover EEG channels: " + ", ".join(missing[:10])
        )
        return None
    frame = str(restricted.get_positions()["coord_frame"])
    if eeg.coordinate_frame not in ("unknown", frame):
        warnings.append(
            f"CommonEEG coordinate_frame '{eeg.coordinate_frame}' differs from "
            f"stream montage frame '{frame}'; using the montage frame."
        )
    logger.info(
        "Electrode geometry taken from stream positions (%d channels, frame=%s).",
        len(eeg_names),
        frame,
    )
    return ElectrodeGeometry(
        montage=restricted,
        ch_names=eeg_names,
        coordinate_frame=frame,
        reference=eeg.reference,
        source="stream",
    )


def _geometry_from_configured_montage(
    eeg: CommonEEG,
    montage_name: str,
    issues: list[str],
) -> ElectrodeGeometry | None:
    """Build geometry from an explicitly configured standard montage."""
    try:
        standard = mne.channels.make_standard_montage(montage_name)
    except Exception as exc:
        issues.append(f"configured montage '{montage_name}' is invalid: {exc}")
        return None
    eeg_names = tuple(eeg.ch_names[i] for i in eeg.eeg_channel_indices())
    restricted, missing = _restricted_montage(
        standard, eeg_names, f"montage '{montage_name}'"
    )
    if restricted is None:
        issues.append(
            f"configured montage '{montage_name}' does not cover EEG channels "
            f"(missing: {', '.join(missing[:10])}). Refusing to guess geometry."
        )
        return None
    frame = str(restricted.get_positions()["coord_frame"])
    logger.info(
        "Electrode geometry taken from configured montage '%s' (%d channels).",
        montage_name,
        len(eeg_names),
    )
    return ElectrodeGeometry(
        montage=restricted,
        ch_names=eeg_names,
        coordinate_frame=frame,
        reference=eeg.reference,
        source="configured_montage",
    )


def analyze_eeg(
    eeg: CommonEEG,
    config: ScientificConfig | None = None,
    montage_name: str | None = None,
) -> DeviceReport:
    """Validate an EEG setup for V1 sLORETA source localization.

    Parameters
    ----------
    eeg
        The incoming EEG representation.
    config
        Scientific configuration (sampling-rate expectation).
    montage_name
        Explicit standard-montage name (e.g. ``"standard_1020"``) used only
        when the stream carries no electrode positions. Never inferred from
        a device name.

    Returns
    -------
    DeviceReport
        With ``ok=False`` and explicit ``issues`` when the setup is
        insufficient or ambiguous.
    """
    config = config or default_config()
    issues: list[str] = []
    warnings: list[str] = []

    eeg_indices = eeg.eeg_channel_indices()
    n_eeg = int(eeg_indices.size)
    if n_eeg < MIN_EEG_CHANNELS:
        issues.append(
            f"only {n_eeg} EEG channels found; at least {MIN_EEG_CHANNELS} "
            "are required for source localization."
        )

    if not np.isfinite(eeg.sfreq) or eeg.sfreq <= 0:
        issues.append(f"invalid sampling rate: {eeg.sfreq}.")
    else:
        rel = abs(eeg.sfreq - config.sampling_rate) / config.sampling_rate
        if rel > SFREQ_TOLERANCE:
            issues.append(
                f"sampling rate {eeg.sfreq:g} Hz differs from the expected "
                f"{config.sampling_rate:g} Hz by more than "
                f"{SFREQ_TOLERANCE:.0%}."
            )
        elif eeg.sfreq != config.sampling_rate:
            warnings.append(
                f"sampling rate {eeg.sfreq:g} Hz differs from configured "
                f"{config.sampling_rate:g} Hz (within tolerance)."
            )

    geometry: ElectrodeGeometry | None = None
    if n_eeg >= MIN_EEG_CHANNELS:
        if eeg.montage is not None:
            geometry = _geometry_from_stream(eeg, issues, warnings)
        elif montage_name is not None:
            geometry = _geometry_from_configured_montage(eeg, montage_name, issues)
        else:
            issues.append(
                "no electrode positions available: the stream carries no "
                "montage and no montage was explicitly configured. "
                "Source localization cannot proceed; refusing to guess "
                "geometry from a device name."
            )

    if eeg.reference in ("unknown", ""):
        warnings.append("recording reference is unknown; document it before "
                        "interpreting source estimates.")

    metadata_summary = {
        "channel_names": list(eeg.ch_names),
        "channel_types": list(eeg.ch_types),
        "bads": list(eeg.bads),
        "coordinate_frame": eeg.coordinate_frame,
        "reference": eeg.reference,
        "device_metadata": dict(eeg.device_metadata),
    }

    ok = not issues
    report = DeviceReport(
        ok=ok,
        n_channels=eeg.n_channels,
        n_eeg_channels=n_eeg,
        sfreq=float(eeg.sfreq),
        issues=tuple(issues),
        warnings=tuple(warnings),
        geometry=geometry if ok else None,
        metadata_summary=metadata_summary,
    )
    if ok:
        logger.info(
            "Device validation OK: %d EEG channels @ %.1f Hz, geometry=%s.",
            n_eeg,
            eeg.sfreq,
            geometry.source if geometry else "none",
        )
    else:
        logger.error("Device validation failed: %s", "; ".join(issues))
    return report


def make_mne_info(eeg: CommonEEG) -> mne.Info:
    """Create an :class:`mne.Info` from a CommonEEG (names, types, sfreq, bads)."""
    info = mne.create_info(
        ch_names=list(eeg.ch_names),
        sfreq=float(eeg.sfreq),
        ch_types=list(eeg.ch_types),
    )
    if eeg.bads:
        info["bads"] = list(eeg.bads)
    return info


def info_with_geometry(eeg: CommonEEG, geometry: ElectrodeGeometry) -> mne.Info:
    """Create an :class:`mne.Info` that also carries the electrode geometry.

    Non-EEG channels (stim, eog, ...) not present in the montage are
    tolerated via ``on_missing="ignore"``.
    """
    info = make_mne_info(eeg)
    info.set_montage(geometry.montage, on_missing="ignore")
    return info
