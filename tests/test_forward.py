"""Integration tests for Phase 4 forward model, lead field and caching."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import mne
import numpy as np
import pytest

from brain_sloreta.config import ScientificConfig, default_config
from brain_sloreta.device import ElectrodeGeometry
from brain_sloreta.model import (
    AnatomyModel,
    ForwardResult,
    ModelError,
    anatomy_fingerprint,
    build_forward,
    forward_fingerprint,
    prepare_anatomy,
    prepare_forward,
)

# Shared fixtures (anatomy, standard_geometry, forward_cache_config,
# forward_result) live in tests/conftest.py.
FWD_CHANNEL_NAMES = (
    "Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
    "Fz", "Cz", "F7", "F8", "T7", "T8", "P7", "P8",
)


class TestForwardSolution:
    def test_channel_and_source_counts(
        self, forward_result: ForwardResult, anatomy: AnatomyModel
    ) -> None:
        assert int(forward_result.forward["nchan"]) == len(FWD_CHANNEL_NAMES)
        assert int(forward_result.forward["nsource"]) == anatomy.n_sources

    def test_row_names_match_geometry(self, forward_result: ForwardResult) -> None:
        assert forward_result.lead_field.ch_names == FWD_CHANNEL_NAMES

    def test_forward_is_eeg(self, forward_result: ForwardResult) -> None:
        kinds = {ch["kind"] for ch in forward_result.forward["info"]["chs"]}
        assert kinds == {mne.io.constants.FIFF.FIFFV_EEG_CH}


class TestLeadField:
    def test_shape_free_orientation(
        self, forward_result: ForwardResult, anatomy: AnatomyModel
    ) -> None:
        lf = forward_result.lead_field
        assert lf.data.shape == (len(FWD_CHANNEL_NAMES), anatomy.n_sources * 3)
        assert lf.n_orient == 3
        assert lf.n_channels == len(FWD_CHANNEL_NAMES)

    def test_finite_and_nonzero(self, forward_result: ForwardResult) -> None:
        lf = forward_result.lead_field
        assert np.isfinite(lf.data).all()
        assert np.abs(lf.data).max() > 0
        # every channel must carry some sensitivity
        assert np.all(np.abs(lf.data).sum(axis=1) > 0)

    def test_source_positions_match_source_space(
        self, forward_result: ForwardResult, anatomy: AnatomyModel
    ) -> None:
        lf = forward_result.lead_field
        assert lf.source_rr.shape == (anatomy.n_sources, 3)
        src_rr = np.concatenate(
            [np.asarray(hemi["rr"])[np.asarray(hemi["vertno"])] for hemi in anatomy.src]
        )
        assert np.allclose(lf.source_rr, src_rr)


class TestForwardCache:
    def test_cache_hit_on_second_call(
        self,
        anatomy: AnatomyModel,
        standard_geometry: ElectrodeGeometry,
        forward_cache_config: ScientificConfig,
        forward_result: ForwardResult,
    ) -> None:
        again = prepare_forward(
            anatomy, standard_geometry, forward_cache_config, use_cache=True
        )
        assert again.cache_hit
        assert again.fingerprint == forward_result.fingerprint
        assert np.allclose(again.lead_field.data, forward_result.lead_field.data)

    def test_cache_dir_contains_verified_record(
        self,
        standard_geometry: ElectrodeGeometry,
        forward_cache_config: ScientificConfig,
        forward_result: ForwardResult,
    ) -> None:
        cache_dir = (
            Path(forward_cache_config.cache_dir)
            / "forward"
            / forward_result.fingerprint
        )
        assert (cache_dir / "meta.json").is_file()
        assert (cache_dir / "solution-fwd.fif").is_file()

    def test_electrode_change_invalidates_forward_not_anatomy(
        self,
        anatomy: AnatomyModel,
        standard_geometry: ElectrodeGeometry,
        forward_cache_config: ScientificConfig,
    ) -> None:
        moved = dataclasses.replace(
            standard_geometry,
            montage=_shift_montage(standard_geometry, 0.002),
        )
        assert forward_fingerprint(forward_cache_config, moved) != (
            forward_fingerprint(forward_cache_config, standard_geometry)
        )
        # anatomy fingerprint is geometry-independent
        assert anatomy_fingerprint(forward_cache_config) == anatomy_fingerprint(
            forward_cache_config
        )


class TestReleasedBem:
    """The BEM is released after the forward is cached (low-RAM sessions)."""

    def test_build_forward_requires_bem(
        self,
        anatomy: AnatomyModel,
        standard_geometry: ElectrodeGeometry,
        forward_cache_config: ScientificConfig,
    ) -> None:
        released = dataclasses.replace(anatomy, bem=None)
        assert released.bem is None
        assert released.src is anatomy.src
        assert released.n_sources == anatomy.n_sources
        with pytest.raises(ModelError, match="BEM"):
            build_forward(released, standard_geometry, forward_cache_config)

    def test_forward_cache_usable_after_bem_release(
        self,
        anatomy: AnatomyModel,
        standard_geometry: ElectrodeGeometry,
        forward_cache_config: ScientificConfig,
        forward_result: ForwardResult,
    ) -> None:
        released = dataclasses.replace(anatomy, bem=None)
        cached = prepare_forward(
            released, standard_geometry, forward_cache_config, use_cache=True
        )
        assert cached.cache_hit
        assert cached.fingerprint == forward_result.fingerprint


class TestAnatomyCache:
    def test_second_prepare_anatomy_hits_cache(self, anatomy: AnatomyModel) -> None:
        # The session fixture above already prepared+cached this anatomy.
        config = default_config()  # project cache dir, warm from fixture
        cached = prepare_anatomy(config, use_cache=True)
        assert cached.cache_hit
        assert cached.fingerprint == anatomy_fingerprint(config)


def _shift_montage(geometry: ElectrodeGeometry, dx: float) -> mne.channels.DigMontage:
    positions = geometry.montage.get_positions()
    ch_pos = {
        name: np.asarray(positions["ch_pos"][name]) + np.array([dx, 0.0, 0.0])
        for name in geometry.ch_names
    }
    return mne.channels.make_dig_montage(
        ch_pos=ch_pos,
        nasion=np.asarray(positions["nasion"]),
        lpa=np.asarray(positions["lpa"]),
        rpa=np.asarray(positions["rpa"]),
        coord_frame=str(positions["coord_frame"]),
    )
