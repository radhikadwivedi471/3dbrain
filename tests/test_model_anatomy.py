"""Integration tests for Phase 2 anatomical preparation (fsaverage + BEM + oct6).

Requires the MNE fsaverage dataset (one-time download; skipped if unavailable).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from brain_sloreta.config import default_config
from brain_sloreta.model import (
    EXPECTED_BEM_SURFACES,
    HEMI_IDS,
    AnatomyModel,
    ModelError,
    build_bem,
    fetch_fsaverage_subjects_dir,
    prepare_anatomy,
)

# The session-scoped `anatomy` fixture lives in tests/conftest.py.


class TestFsaverage:
    def test_subjects_dir_layout(self) -> None:
        try:
            subjects_dir = fetch_fsaverage_subjects_dir()
        except ModelError as exc:
            pytest.skip(str(exc))
        assert subjects_dir.is_dir()
        assert (subjects_dir / "fsaverage" / "bem").is_dir()

    def test_anatomy_model_metadata(self, anatomy: AnatomyModel) -> None:
        assert anatomy.subject == "fsaverage"
        assert isinstance(anatomy.subjects_dir, Path)
        assert (anatomy.subjects_dir / "fsaverage").is_dir()


class TestBem:
    def test_three_layer_compartments(self, anatomy: AnatomyModel) -> None:
        surf_ids = {int(s["id"]) for s in anatomy.bem["surfs"]}
        assert surf_ids == set(EXPECTED_BEM_SURFACES)

    def test_conductivities_match_config(self, anatomy: AnatomyModel) -> None:
        config = default_config()
        brain, skull, scalp = config.conductivity
        expected = {
            int(k): v
            for k, v in zip(
                EXPECTED_BEM_SURFACES,
                (brain, skull, scalp),
                strict=True,
            )
        }
        for surface in anatomy.bem["surfs"]:
            surf_id = int(surface["id"])
            assert float(surface["sigma"]) == pytest.approx(expected[surf_id])

    def test_not_a_sphere(self, anatomy: AnatomyModel) -> None:
        assert not anatomy.bem["is_sphere"]

    def test_build_bem_rejects_wrong_conductivity_length(self) -> None:
        with pytest.raises(ModelError, match="3 conductivities"):
            build_bem("fsaverage", Path("."), (0.3, 0.006))


class TestSourceSpace:
    def test_bilateral_surface_space(self, anatomy: AnatomyModel) -> None:
        assert anatomy.hemispheres == ("lh", "rh")
        for hemi_src in anatomy.src:
            assert hemi_src["type"] == "surf"
            assert int(hemi_src["nuse"]) > 1000

    def test_oct6_density_range(self, anatomy: AnatomyModel) -> None:
        # fsaverage oct6 yields 4098 sources per hemisphere (8196 total);
        # assert a generous range to stay robust across MNE versions.
        assert 4000 <= anatomy.n_sources <= 12000

    def test_sources_on_white_surface(self, anatomy: AnatomyModel) -> None:
        """Source-space geometry must coincide with the white surface."""
        import numpy as np
        from mne.surface import read_surface

        for hemi_src in anatomy.src:
            hemi = HEMI_IDS[int(hemi_src["id"])]
            white_rr, _ = read_surface(
                str(anatomy.subjects_dir / anatomy.subject / "surf" / f"{hemi}.white"),
                return_dict=False,
            )
            # FreeSurfer surfaces are in mm; source spaces are in meters.
            src_rr = np.asarray(hemi_src["rr"])
            white_rr_m = white_rr * 1e-3
            assert src_rr.shape == white_rr_m.shape
            assert np.allclose(src_rr, white_rr_m)
            vertno = np.asarray(hemi_src["vertno"])
            assert vertno.max() < src_rr.shape[0]
            assert vertno.size == int(hemi_src["nuse"])
