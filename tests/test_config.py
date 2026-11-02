"""Tests for the central scientific configuration."""

from __future__ import annotations

from pathlib import Path

import pytest

from brain_sloreta.config import (
    ANATOMY,
    CONDUCTIVITY,
    INVERSE_METHOD,
    SAMPLING_RATE,
    SOURCE_SPACE,
    UPDATE_SECONDS,
    WINDOW_SECONDS,
    ConfigError,
    ScientificConfig,
    default_config,
)


class TestDefaults:
    def test_default_values(self) -> None:
        config = default_config()
        assert config.anatomy == ANATOMY == "fsaverage"
        assert config.source_space == SOURCE_SPACE == "oct6"
        assert config.conductivity == CONDUCTIVITY == (0.30, 0.006, 0.30)
        assert config.inverse_method == INVERSE_METHOD == "sLORETA"
        assert config.window_seconds == WINDOW_SECONDS == 2.0
        assert config.update_seconds == UPDATE_SECONDS == 0.25
        assert config.sampling_rate == SAMPLING_RATE == 500.0

    def test_window_and_update_samples(self) -> None:
        config = default_config()
        assert config.window_samples == 1000
        assert config.update_samples == 125

    def test_lambda2_mne_convention(self) -> None:
        config = default_config()
        assert config.lambda2 == pytest.approx(1.0 / 9.0)

    def test_cache_dir_is_path(self) -> None:
        assert isinstance(default_config().cache_dir, Path)

    def test_cache_dir_string_coerced_to_path(self) -> None:
        config = ScientificConfig(cache_dir="some/dir")  # type: ignore[arg-type]
        assert isinstance(config.cache_dir, Path)

    def test_config_is_immutable(self) -> None:
        config = default_config()
        with pytest.raises(Exception):
            config.window_seconds = 3.0  # type: ignore[misc]

    def test_fingerprint_dict(self) -> None:
        fp = default_config().as_fingerprint_dict()
        assert fp["anatomy"] == "fsaverage"
        assert fp["source_space"] == "oct6"
        assert fp["conductivity"] == [0.30, 0.006, 0.30]
        assert fp["inverse_method"] == "sLORETA"


class TestValidation:
    def test_rejects_unknown_anatomy(self) -> None:
        with pytest.raises(ConfigError, match="anatomy"):
            ScientificConfig(anatomy="bert")

    def test_rejects_unknown_source_space(self) -> None:
        with pytest.raises(ConfigError, match="source space"):
            ScientificConfig(source_space="oct4")

    def test_rejects_unknown_inverse_method(self) -> None:
        with pytest.raises(ConfigError, match="inverse method"):
            ScientificConfig(inverse_method="eLORETA")

    def test_rejects_wrong_conductivity_length(self) -> None:
        with pytest.raises(ConfigError, match="exactly 3"):
            ScientificConfig(conductivity=(0.3, 0.006))  # type: ignore[arg-type]

    def test_rejects_nonpositive_conductivity(self) -> None:
        with pytest.raises(ConfigError, match="must be > 0"):
            ScientificConfig(conductivity=(0.3, 0.0, 0.3))

    def test_rejects_skull_higher_than_brain(self) -> None:
        with pytest.raises(ConfigError, match="skull"):
            ScientificConfig(conductivity=(0.006, 0.3, 0.3))

    def test_rejects_nonpositive_window(self) -> None:
        with pytest.raises(ConfigError, match="window_seconds"):
            ScientificConfig(window_seconds=0.0)

    def test_rejects_update_larger_than_window(self) -> None:
        with pytest.raises(ConfigError, match="update_seconds"):
            ScientificConfig(window_seconds=1.0, update_seconds=2.0)

    def test_rejects_nonpositive_sfreq(self) -> None:
        with pytest.raises(ConfigError, match="sampling_rate"):
            ScientificConfig(sampling_rate=0.0)

    def test_rejects_nonpositive_snr(self) -> None:
        with pytest.raises(ConfigError, match="snr"):
            ScientificConfig(snr=0.0)

    def test_rejects_negative_depth(self) -> None:
        with pytest.raises(ConfigError, match="depth"):
            ScientificConfig(depth=-0.1)

    def test_rejects_unknown_noise_cov(self) -> None:
        with pytest.raises(ConfigError, match="noise_cov"):
            ScientificConfig(noise_cov="empirical")

    def test_rejects_nonpositive_l_freq(self) -> None:
        with pytest.raises(ConfigError, match="l_freq"):
            ScientificConfig(l_freq=0.0)

    def test_rejects_l_freq_above_h_freq(self) -> None:
        with pytest.raises(ConfigError, match="l_freq"):
            ScientificConfig(l_freq=45.0, h_freq=40.0)


class TestPhase5Defaults:
    def test_noise_cov_default_adhoc(self) -> None:
        assert default_config().noise_cov == "adhoc"

    def test_filter_defaults(self) -> None:
        config = default_config()
        assert config.l_freq == 1.0
        assert config.h_freq == 40.0

    def test_fingerprint_includes_noise_cov(self) -> None:
        assert default_config().as_fingerprint_dict()["noise_cov"] == "adhoc"
