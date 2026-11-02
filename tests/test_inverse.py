"""Integration tests for Phase 5 inverse operator preparation and caching."""

from __future__ import annotations

import dataclasses

import mne
import pytest

from brain_sloreta.config import ScientificConfig
from brain_sloreta.model import (
    ForwardResult,
    ModelError,
    inverse_fingerprint,
    prepare_inverse,
)


@pytest.fixture(scope="session")
def inverse_result(forward_result: ForwardResult, forward_cache_config: ScientificConfig):
    """Session-scoped prepared sLORETA inverse operator."""
    result = prepare_inverse(
        forward_result, forward_cache_config, bads=(), use_cache=True
    )
    assert not result.cache_hit, "fresh session cache should not hit"
    return result


class TestInverseOperator:
    def test_is_mne_inverse_operator(self, inverse_result) -> None:
        from mne.minimum_norm import InverseOperator

        assert isinstance(inverse_result.inverse_operator, InverseOperator)

    def test_info_channels_match_forward(
        self, inverse_result, forward_result: ForwardResult
    ) -> None:
        assert tuple(inverse_result.info["ch_names"]) == (
            forward_result.lead_field.ch_names
        )

    def test_fresh_build_not_cache_hit(self, inverse_result) -> None:
        assert not inverse_result.cache_hit


class TestInverseCache:
    def test_cache_hit_on_second_call(
        self,
        forward_result: ForwardResult,
        forward_cache_config: ScientificConfig,
        inverse_result,
    ) -> None:
        again = prepare_inverse(
            forward_result, forward_cache_config, bads=(), use_cache=True
        )
        assert again.cache_hit
        assert again.fingerprint == inverse_result.fingerprint

    def test_cache_dir_contains_verified_record(
        self,
        forward_cache_config: ScientificConfig,
        inverse_result,
    ) -> None:
        from pathlib import Path

        cache_dir = (
            Path(forward_cache_config.cache_dir)
            / "inverse"
            / inverse_result.fingerprint
        )
        assert (cache_dir / "meta.json").is_file()
        assert (cache_dir / "inverse-inv.fif").is_file()


class TestInverseFingerprint:
    def test_bads_change_fingerprint(
        self, forward_cache_config: ScientificConfig, forward_result: ForwardResult
    ) -> None:
        base = inverse_fingerprint(forward_cache_config, "fwd", bads=())
        with_bads = inverse_fingerprint(
            forward_cache_config, "fwd", bads=("Cz", "P4")
        )
        assert base != with_bads

    def test_forward_identity_propagates(
        self, forward_cache_config: ScientificConfig
    ) -> None:
        assert inverse_fingerprint(forward_cache_config, "a") != (
            inverse_fingerprint(forward_cache_config, "b")
        )

    def test_snr_change_invalidates(
        self, forward_cache_config: ScientificConfig
    ) -> None:
        stricter = dataclasses.replace(forward_cache_config, snr=5.0)
        assert inverse_fingerprint(forward_cache_config, "fwd") != (
            inverse_fingerprint(stricter, "fwd")
        )

    def test_unknown_bad_channel_rejected(
        self, forward_result: ForwardResult, forward_cache_config: ScientificConfig
    ) -> None:
        with pytest.raises(ModelError, match="not in the forward"):
            prepare_inverse(
                forward_result,
                forward_cache_config,
                bads=("NOT_A_CHANNEL",),
                use_cache=False,
            )
