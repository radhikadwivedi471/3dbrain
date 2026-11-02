"""Unit tests for cache fingerprints and cache metadata verification."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from brain_sloreta.config import ScientificConfig, default_config
from brain_sloreta.device import ElectrodeGeometry
from brain_sloreta.model import (
    _meta_matches,
    _write_meta,
    anatomy_fingerprint,
    forward_fingerprint,
    geometry_fingerprint,
)

EEG_NAMES = ("Fp1", "Fp2", "Cz", "Oz", "F3", "F4", "P3", "P4")


def make_geometry(
    names: tuple[str, ...] = EEG_NAMES,
    offset: float = 0.0,
    reference: str = "Cz",
) -> ElectrodeGeometry:
    import mne

    standard = mne.channels.make_standard_montage("standard_1020")
    pos = standard.get_positions()
    ch_pos = {
        name: np.asarray(pos["ch_pos"][name]) + np.array([offset, 0.0, 0.0])
        for name in names
    }
    montage = mne.channels.make_dig_montage(
        ch_pos=ch_pos,
        nasion=np.asarray(pos["nasion"]),
        lpa=np.asarray(pos["lpa"]),
        rpa=np.asarray(pos["rpa"]),
        coord_frame=str(pos["coord_frame"]),
    )
    return ElectrodeGeometry(
        montage=montage,
        ch_names=names,
        coordinate_frame=str(pos["coord_frame"]),
        reference=reference,
        source="configured_montage",
    )


class TestAnatomyFingerprint:
    def test_stable_hex(self) -> None:
        fp1 = anatomy_fingerprint(default_config())
        fp2 = anatomy_fingerprint(default_config())
        assert fp1 == fp2
        assert len(fp1) == 64
        int(fp1, 16)  # valid hex

    def test_independent_of_non_anatomy_settings(self) -> None:
        a = anatomy_fingerprint(default_config())
        b = anatomy_fingerprint(
            dataclasses.replace(default_config(), window_seconds=1.0, snr=5.0)
        )
        assert a == b


class TestGeometryFingerprint:
    def test_identical_geometry_same_fingerprint(self) -> None:
        assert geometry_fingerprint(make_geometry()) == geometry_fingerprint(
            make_geometry()
        )

    def test_moved_electrode_changes_fingerprint(self) -> None:
        assert geometry_fingerprint(make_geometry()) != geometry_fingerprint(
            make_geometry(offset=0.001)
        )

    def test_reference_changes_fingerprint(self) -> None:
        assert geometry_fingerprint(make_geometry(reference="Cz")) != (
            geometry_fingerprint(make_geometry(reference="average"))
        )

    def test_channel_order_changes_fingerprint(self) -> None:
        assert geometry_fingerprint(make_geometry()) != geometry_fingerprint(
            make_geometry(names=tuple(reversed(EEG_NAMES)))
        )

    def test_channel_set_changes_fingerprint(self) -> None:
        assert geometry_fingerprint(make_geometry()) != geometry_fingerprint(
            make_geometry(names=EEG_NAMES[:-1])
        )


class TestForwardFingerprint:
    def test_depends_on_geometry(self) -> None:
        config = default_config()
        assert forward_fingerprint(config, make_geometry()) != (
            forward_fingerprint(config, make_geometry(offset=0.002))
        )

    def test_stable_for_same_inputs(self) -> None:
        config = default_config()
        assert forward_fingerprint(config, make_geometry()) == (
            forward_fingerprint(config, make_geometry())
        )


class TestCacheMeta:
    def test_roundtrip_ok(self, tmp_path: Path) -> None:
        meta_path = tmp_path / "meta.json"
        params = {"a": 1, "b": [1, 2]}
        _write_meta(meta_path, {"schema": 1, "kind": "test", "fingerprint": "abc", "params": params})
        assert _meta_matches(meta_path, "abc", params)

    def test_missing_file(self, tmp_path: Path) -> None:
        assert not _meta_matches(tmp_path / "nope.json", "abc", {})

    def test_tampered_fingerprint(self, tmp_path: Path) -> None:
        meta_path = tmp_path / "meta.json"
        _write_meta(meta_path, {"schema": 1, "kind": "test", "fingerprint": "abc", "params": {}})
        assert not _meta_matches(meta_path, "different", {})

    def test_params_mismatch(self, tmp_path: Path) -> None:
        meta_path = tmp_path / "meta.json"
        _write_meta(meta_path, {"schema": 1, "kind": "test", "fingerprint": "abc", "params": {"a": 1}})
        assert not _meta_matches(meta_path, "abc", {"a": 2})

    def test_corrupted_json(self, tmp_path: Path) -> None:
        meta_path = tmp_path / "meta.json"
        meta_path.write_text("{not json", encoding="utf-8")
        assert not _meta_matches(meta_path, "abc", {})

    def test_schema_bump_invalidates(self, tmp_path: Path) -> None:
        meta_path = tmp_path / "meta.json"
        _write_meta(meta_path, {"schema": 0, "kind": "test", "fingerprint": "abc", "params": {}})
        assert not _meta_matches(meta_path, "abc", {})


class TestConfigReplace:
    def test_frozen_dataclass_replace_cache_dir(self, tmp_path: Path) -> None:
        config = ScientificConfig(cache_dir=tmp_path)
        assert config.cache_dir == tmp_path
        other = dataclasses.replace(default_config(), cache_dir=tmp_path / "x")
        assert other.cache_dir == tmp_path / "x"
