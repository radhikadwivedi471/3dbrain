"""Central scientific configuration for the real-time sLORETA application.

All scientific constants live here. No magic numbers elsewhere.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

#: V1 anatomy template. Individual MRI is explicitly out of scope for V1.
ANATOMY: str = "fsaverage"

#: V1 cortical source-space density (MNE oct6).
SOURCE_SPACE: str = "oct6"

#: 3-layer EEG BEM conductivities in S/m: (brain, skull, scalp).
#: These are V1 MNE modeling assumptions, not universal biological constants.
CONDUCTIVITY: tuple[float, float, float] = (0.30, 0.006, 0.30)

#: V1 inverse method.
INVERSE_METHOD: str = "sLORETA"

#: Real-time window length in seconds (engineering starting point).
WINDOW_SECONDS: float = 2.0

#: Real-time update interval in seconds (engineering starting point).
UPDATE_SECONDS: float = 0.25

#: Expected sampling rate of target recordings in Hz.
SAMPLING_RATE: float = 500.0

#: Supported noise-covariance strategies for the inverse operator.
#: ``"adhoc"``: diagonal ad-hoc covariance (MNE ``make_ad_hoc_cov``);
#: empirical resting-noise covariance may be added in a later phase.
SUPPORTED_NOISE_COV: frozenset[str] = frozenset({"adhoc"})

#: Default real-time preprocessing bandpass corners in Hz.
L_FREQ: float = 1.0
H_FREQ: float = 40.0

#: Default cache directory (relative to project root, overridable).
CACHE_DIR: Path = PROJECT_ROOT / "cache"


class ConfigError(ValueError):
    """Raised when a scientific configuration value is invalid."""


@dataclass(frozen=True)
class ScientificConfig:
    """Immutable scientific configuration.

    Attributes
    ----------
    anatomy
        Anatomical template identifier. V1 supports only ``"fsaverage"``.
    source_space
        Cortical source-space density. V1 supports only ``"oct6"``.
    conductivity
        ``(brain, skull, scalp)`` BEM conductivities in S/m.
    inverse_method
        Inverse solver. V1 uses ``"sLORETA"``.
    window_seconds
        Real-time analysis window length in seconds.
    update_seconds
        Real-time update interval in seconds.
    sampling_rate
        Expected EEG sampling rate in Hz.
    snr
        Assumed SNR for inverse regularization (MNE convention).
    depth
        Depth-weighting exponent for the inverse operator.
    loose
        Orientation constraint for surface sources (MNE ``loose`` parameter).
    noise_cov
        Noise-covariance strategy for the inverse operator
        (V1: ``"adhoc"`` diagonal covariance).
    l_freq
        Lower bandpass corner (Hz) for real-time preprocessing.
    h_freq
        Upper bandpass corner (Hz) for real-time preprocessing.
    cache_dir
        Root directory for cached anatomical/device/forward/inverse models.
    """

    anatomy: str = ANATOMY
    source_space: str = SOURCE_SPACE
    conductivity: tuple[float, float, float] = CONDUCTIVITY
    inverse_method: str = INVERSE_METHOD
    window_seconds: float = WINDOW_SECONDS
    update_seconds: float = UPDATE_SECONDS
    sampling_rate: float = SAMPLING_RATE
    snr: float = 3.0
    depth: float = 0.8
    loose: float | str = "auto"
    noise_cov: str = "adhoc"
    l_freq: float = 1.0
    h_freq: float = 40.0
    cache_dir: Path = field(default_factory=lambda: CACHE_DIR)

    def __post_init__(self) -> None:
        if self.anatomy != ANATOMY:
            raise ConfigError(
                f"V1 supports only anatomy '{ANATOMY}', got '{self.anatomy}'."
            )
        if self.source_space != SOURCE_SPACE:
            raise ConfigError(
                f"V1 supports only source space '{SOURCE_SPACE}', got '{self.source_space}'."
            )
        if len(self.conductivity) != 3:
            raise ConfigError(
                "conductivity must contain exactly 3 values (brain, skull, scalp)."
            )
        brain, skull, scalp = self.conductivity
        for name, value in zip(("brain", "skull", "scalp"), (brain, skull, scalp)):
            if value <= 0:
                raise ConfigError(f"conductivity[{name}] must be > 0, got {value}.")
        if skull >= brain or skull >= scalp:
            raise ConfigError(
                "skull conductivity must be lower than brain and scalp conductivity "
                f"for a 3-layer EEG BEM, got {self.conductivity}."
            )
        if self.inverse_method != INVERSE_METHOD:
            raise ConfigError(
                f"V1 supports only inverse method '{INVERSE_METHOD}', "
                f"got '{self.inverse_method}'."
            )
        if self.window_seconds <= 0:
            raise ConfigError(f"window_seconds must be > 0, got {self.window_seconds}.")
        if self.update_seconds <= 0:
            raise ConfigError(f"update_seconds must be > 0, got {self.update_seconds}.")
        if self.update_seconds > self.window_seconds:
            raise ConfigError(
                "update_seconds must not exceed window_seconds "
                f"({self.update_seconds} > {self.window_seconds})."
            )
        if self.sampling_rate <= 0:
            raise ConfigError(f"sampling_rate must be > 0, got {self.sampling_rate}.")
        if self.snr <= 0:
            raise ConfigError(f"snr must be > 0, got {self.snr}.")
        if self.depth < 0:
            raise ConfigError(f"depth must be >= 0, got {self.depth}.")
        if self.noise_cov not in SUPPORTED_NOISE_COV:
            raise ConfigError(
                f"noise_cov must be one of {sorted(SUPPORTED_NOISE_COV)}, "
                f"got '{self.noise_cov}'."
            )
        if self.l_freq <= 0:
            raise ConfigError(f"l_freq must be > 0, got {self.l_freq}.")
        if self.h_freq <= 0:
            raise ConfigError(f"h_freq must be > 0, got {self.h_freq}.")
        if self.l_freq >= self.h_freq:
            raise ConfigError(
                f"l_freq must be < h_freq ({self.l_freq} >= {self.h_freq})."
            )
        if not isinstance(self.cache_dir, Path):
            object.__setattr__(self, "cache_dir", Path(self.cache_dir))

    @property
    def lambda2(self) -> float:
        """Regularization parameter ``lambda2 = 1 / snr**2`` (MNE convention)."""
        return 1.0 / self.snr**2

    @property
    def window_samples(self) -> int:
        """Number of samples per channel in one analysis window."""
        return int(round(self.window_seconds * self.sampling_rate))

    @property
    def update_samples(self) -> int:
        """Number of new samples between successive source estimates."""
        return int(round(self.update_seconds * self.sampling_rate))

    def as_fingerprint_dict(self) -> dict[str, object]:
        """Return the subset of settings that define a model fingerprint."""
        return {
            "anatomy": self.anatomy,
            "source_space": self.source_space,
            "conductivity": list(self.conductivity),
            "inverse_method": self.inverse_method,
            "snr": self.snr,
            "depth": self.depth,
            "loose": self.loose,
            "noise_cov": self.noise_cov,
        }


def default_config() -> ScientificConfig:
    """Return the default V1 scientific configuration."""
    return ScientificConfig()
