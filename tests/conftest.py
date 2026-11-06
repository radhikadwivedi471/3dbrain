"""Test-path bootstrap and shared session fixtures."""

from __future__ import annotations

import dataclasses
import os
import sys
from pathlib import Path

# Phase 10: one Qt binding for the whole test process. Must be set before
# the first qtpy/pyvistaqt import so the GUI (PySide6) and the MNE Brain
# window (pyvistaqt via qtpy) share PySide6 instead of the qtpy default.
os.environ.setdefault("QT_API", "pyside6")

import mne
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

FWD_CHANNEL_NAMES = (
    "Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
    "Fz", "Cz", "F7", "F8", "T7", "T8", "P7", "P8",
)


@pytest.fixture(scope="session")
def anatomy():
    """Session-scoped prepared fsaverage anatomy (expensive; built once)."""
    from brain_sloreta.config import default_config
    from brain_sloreta.model import ModelError, prepare_anatomy

    try:
        return prepare_anatomy(default_config())
    except ModelError as exc:
        pytest.skip(f"fsaverage anatomy unavailable: {exc}")


@pytest.fixture(scope="session")
def standard_geometry():
    """Standard 10-20 subset geometry (18 channels, MRI frame)."""
    from brain_sloreta.device import ElectrodeGeometry

    standard = mne.channels.make_standard_montage("standard_1020")
    pos = standard.get_positions()
    ch_pos = {name: np.asarray(pos["ch_pos"][name]) for name in FWD_CHANNEL_NAMES}
    montage = mne.channels.make_dig_montage(
        ch_pos=ch_pos,
        nasion=np.asarray(pos["nasion"]),
        lpa=np.asarray(pos["lpa"]),
        rpa=np.asarray(pos["rpa"]),
        coord_frame=str(pos["coord_frame"]),
    )
    return ElectrodeGeometry(
        montage=montage,
        ch_names=FWD_CHANNEL_NAMES,
        coordinate_frame=str(pos["coord_frame"]),
        reference="average",
        source="configured_montage",
    )


@pytest.fixture(scope="session")
def forward_cache_config(tmp_path_factory):
    """Session config with an isolated cache directory."""
    from brain_sloreta.config import default_config

    return dataclasses.replace(
        default_config(), cache_dir=tmp_path_factory.mktemp("model_cache")
    )


@pytest.fixture(scope="session")
def forward_result(anatomy, standard_geometry, forward_cache_config):
    """Session-scoped prepared forward solution (18-ch standard geometry)."""
    from brain_sloreta.model import prepare_forward

    result = prepare_forward(
        anatomy, standard_geometry, forward_cache_config, use_cache=True
    )
    assert not result.cache_hit, "fresh session cache should not hit"
    return result
