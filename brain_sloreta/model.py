"""Anatomy, BEM, source space, forward model, lead field and caching.

Preparation-stage module — nothing here runs inside the real-time loop.

* Phase 2: fsaverage fetch, 3-layer EEG BEM, oct6 cortical source space.
* Phase 4: device-specific forward solution, lead-field extraction,
  fingerprinted caching (anatomy reused across geometries; forward rebuilt
  when electrode geometry or reference changes).

Coordinate-frame decision (MNE >= 1.8): built-in standard montages are
expressed in the fsaverage/MRI frame, so the template forward solution uses
``trans=None`` (electrode positions interpreted directly in the MRI frame).
Individual-MRI support is out of scope for V1.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import mne
import numpy as np
from mne.bem import ConductorModel
from mne.forward import Forward
from mne.io.constants import FIFF
from mne.source_space import SourceSpaces

from brain_sloreta.config import PROJECT_ROOT, ScientificConfig, default_config
from brain_sloreta.device import ElectrodeGeometry
from brain_sloreta.logging_setup import get_logger

logger = get_logger("model")

#: Solved 3-layer EEG BEM surface ids (FIFF) with expected conductivity (S/m):
#: brain compartment, skull compartment, scalp (head) compartment.
EXPECTED_BEM_SURFACES: dict[int, float] = {
    int(FIFF.FIFFV_BEM_SURF_ID_BRAIN): 0.30,
    int(FIFF.FIFFV_BEM_SURF_ID_SKULL): 0.006,
    int(FIFF.FIFFV_BEM_SURF_ID_HEAD): 0.30,
}

#: Cortical source-space hemisphere ids (MNE surface source spaces).
HEMI_IDS: dict[int, str] = {
    int(FIFF.FIFFV_MNE_SURF_LEFT_HEMI): "lh",
    int(FIFF.FIFFV_MNE_SURF_RIGHT_HEMI): "rh",
}

#: Cache schema version — bump when cached artifact formats change.
CACHE_SCHEMA_VERSION: int = 1


class ModelError(RuntimeError):
    """Raised when anatomical or forward/inverse preparation fails."""


# ---------------------------------------------------------------------------
# Fingerprints (cache identity)
# ---------------------------------------------------------------------------


def _canonical_hash(payload: dict[str, Any]) -> str:
    """Stable SHA-256 hash of a JSON-serializable payload."""
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _round_vec(vector: Any, decimals: int = 6) -> list[float]:
    """Round one position vector (meters) for fingerprint stability (µm)."""
    return [round(float(v), decimals) for v in np.asarray(vector, dtype=float).ravel()]


def anatomy_fingerprint(config: ScientificConfig) -> str:
    """Fingerprint of anatomy-dependent parameters (BEM + source space)."""
    return _canonical_hash(
        {
            "schema": CACHE_SCHEMA_VERSION,
            "kind": "anatomy",
            "anatomy": config.anatomy,
            "source_space": config.source_space,
            "conductivity": list(config.conductivity),
        }
    )


def geometry_fingerprint(geometry: ElectrodeGeometry) -> str:
    """Fingerprint of electrode geometry (positions, fiducials, frame, reference).

    Bad channels are deliberately excluded: they do not change the lead
    field, only which rows the inverse operator uses.
    """
    positions = geometry.montage.get_positions()
    return _canonical_hash(
        {
            "schema": CACHE_SCHEMA_VERSION,
            "kind": "geometry",
            "ch_names": list(geometry.ch_names),
            "ch_pos": {
                name: _round_vec(positions["ch_pos"][name])
                for name in geometry.ch_names
            },
            "nasion": _round_vec(positions["nasion"]),
            "lpa": _round_vec(positions["lpa"]),
            "rpa": _round_vec(positions["rpa"]),
            "coordinate_frame": geometry.coordinate_frame,
            "reference": geometry.reference,
            "source": geometry.source,
        }
    )


def forward_fingerprint(config: ScientificConfig, geometry: ElectrodeGeometry) -> str:
    """Fingerprint of everything that determines the forward solution."""
    return _canonical_hash(
        {
            "schema": CACHE_SCHEMA_VERSION,
            "kind": "forward",
            "anatomy": anatomy_fingerprint(config),
            "geometry": geometry_fingerprint(geometry),
        }
    )


# ---------------------------------------------------------------------------
# Cache metadata
# ---------------------------------------------------------------------------


def _cache_meta_payload(kind: str, fingerprint: str, params: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema": CACHE_SCHEMA_VERSION,
        "kind": kind,
        "fingerprint": fingerprint,
        "params": params,
        "mne_version": mne.__version__,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }


def _write_meta(meta_path: Path, payload: dict[str, Any]) -> None:
    meta_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _meta_matches(meta_path: Path, fingerprint: str, params: dict[str, Any]) -> bool:
    """True only when the cache directory holds a verified matching record."""
    if not meta_path.is_file():
        return False
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return (
        meta.get("schema") == CACHE_SCHEMA_VERSION
        and meta.get("fingerprint") == fingerprint
        and meta.get("params") == params
    )


# ---------------------------------------------------------------------------
# Anatomy (Phase 2 + Phase 4 caching)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AnatomyModel:
    """Prepared fsaverage anatomy: BEM solution + oct6 source space.

    Attributes
    ----------
    subject
        FreeSurfer subject name (``"fsaverage"`` in V1).
    subjects_dir
        Directory containing the FreeSurfer subject data.
    bem
        3-layer EEG BEM solution. May be ``None`` after the forward model
        has been built and cached (the BEM is only needed to compute the
        forward); the next ``prepare_anatomy`` reloads it from cache.
    src
        Cortical surface source space (oct6), both hemispheres.
    fingerprint
        Cache identity of this anatomical model.
    cache_hit
        True when artifacts were loaded from the fingerprinted cache.
    """

    subject: str
    subjects_dir: Path
    bem: ConductorModel | None
    src: SourceSpaces
    fingerprint: str = ""
    cache_hit: bool = False

    @property
    def n_sources(self) -> int:
        """Total number of candidate cortical sources."""
        return int(sum(int(s["nuse"]) for s in self.src))

    @property
    def hemispheres(self) -> tuple[str, ...]:
        """Hemisphere keys (``"lh"``/``"rh"``) present in the source space."""
        return tuple(HEMI_IDS[int(s["id"])] for s in self.src)


def fetch_fsaverage_subjects_dir() -> Path:
    """Return the local FreeSurfer subjects directory containing fsaverage.

    The copy bundled with this project, at
    ``<PROJECT_ROOT>/data/mne/MNE-fsaverage-data``, is preferred whenever it
    is present (the normal case: fully offline). Only when it is absent does
    the MNE ``fsaverage`` dataset get fetched on first use (one-time network
    access); afterwards the data is used offline.

    Notes
    -----
    Since MNE 1.8, :func:`mne.datasets.fetch_fsaverage` returns the
    ``.../fsaverage`` subject directory itself, while MNE model-building
    functions expect its **parent** as ``subjects_dir``.

    The bundled copy is returned directly, so the MNE dataset fetcher --
    which writes the ``SUBJECTS_DIR`` machine configuration when it is
    currently unset -- is never reached and the environment is left
    untouched.

    Raises
    ------
    ModelError
        If the bundled data is unusable and no network fetch is possible.
    """
    bundled = PROJECT_ROOT / "data" / "mne" / "MNE-fsaverage-data"
    fsaverage_dir = bundled / "fsaverage"
    if (fsaverage_dir / "bem").is_dir():
        logger.info("fsaverage subjects_dir: %s (bundled copy)", bundled)
        return bundled
    if bundled.is_dir():
        logger.warning(
            "Bundled fsaverage data looks incomplete (missing fsaverage/bem/): "
            "%s -- falling back to the MNE dataset fetch.",
            bundled,
        )
    try:
        fsaverage_dir = Path(mne.datasets.fetch_fsaverage())
    except Exception as exc:  # network / dataset errors are all wrapped
        raise ModelError(
            "Could not fetch the MNE fsaverage dataset. An internet connection "
            "is required once; after that the data is used offline. "
            f"Original error: {exc}"
        ) from exc
    subjects_dir = fsaverage_dir.parent
    if not (fsaverage_dir / "bem").is_dir():
        raise ModelError(
            f"fsaverage data looks incomplete (missing bem/): {fsaverage_dir}"
        )
    logger.info("fsaverage subjects_dir: %s (MNE dataset)", subjects_dir)
    return subjects_dir


def build_bem(
    subject: str,
    subjects_dir: Path,
    conductivity: Sequence[float],
) -> ConductorModel:
    """Build and solve the 3-layer EEG BEM model.

    Parameters
    ----------
    subject
        FreeSurfer subject name.
    subjects_dir
        FreeSurfer subjects directory.
    conductivity
        ``(brain, skull, scalp)`` conductivities in S/m.

    Raises
    ------
    ModelError
        If the BEM model or solution cannot be built.
    """
    conductivity = tuple(float(c) for c in conductivity)
    if len(conductivity) != 3:
        raise ModelError(
            f"3-layer EEG BEM requires 3 conductivities, got {len(conductivity)}."
        )
    try:
        logger.info(
            "Building 3-layer BEM for %s (conductivity=%s S/m)...",
            subject,
            conductivity,
        )
        model = mne.make_bem_model(
            subject=subject,
            ico=4,
            conductivity=conductivity,
            subjects_dir=subjects_dir,
        )
        bem = mne.make_bem_solution(model)
    except Exception as exc:
        raise ModelError(f"Failed to build BEM for subject '{subject}': {exc}") from exc

    surfaces = bem["surfs"]
    found = {int(s["id"]) for s in surfaces}
    missing = sorted(set(EXPECTED_BEM_SURFACES) - found)
    if missing:
        raise ModelError(
            f"BEM solution is missing expected surfaces (FIFF ids): {missing} "
            f"(got {sorted(found)})."
        )
    for surface in surfaces:
        surf_id = int(surface["id"])
        if surf_id not in EXPECTED_BEM_SURFACES:
            continue
        expected = EXPECTED_BEM_SURFACES[surf_id]
        actual = float(surface["sigma"])
        if abs(actual - expected) > 1e-9:
            raise ModelError(
                f"BEM surface id={surf_id} has conductivity {actual} S/m, "
                f"expected {expected} S/m."
            )
    logger.info("BEM solution ready: %d surfaces.", len(surfaces))
    return bem


def build_source_space(
    subject: str,
    subjects_dir: Path,
    spacing: str = "oct6",
) -> SourceSpaces:
    """Build the cortical surface source space on the white matter surface.

    ``add_dist=False``: geodesic distances are not required for the V1
    sLORETA pipeline and skipping them speeds up preparation.

    Raises
    ------
    ModelError
        If the source space cannot be built or is not cortical/bilateral.
    """
    try:
        logger.info("Building %s cortical source space for %s...", spacing, subject)
        src = mne.setup_source_space(
            subject=subject,
            spacing=spacing,
            surface="white",
            subjects_dir=subjects_dir,
            add_dist=False,
            n_jobs=1,
        )
    except Exception as exc:
        raise ModelError(
            f"Failed to build {spacing} source space for '{subject}': {exc}"
        ) from exc

    if len(src) != 2:
        raise ModelError(f"Expected 2 cortical hemispheres, got {len(src)}.")
    hemispheres: list[str] = []
    for hemi_src in src:
        if hemi_src["type"] != "surf":
            raise ModelError(
                f"Expected surface ('surf') source space, got '{hemi_src['type']}'."
            )
        surf_id = int(hemi_src["id"])
        if surf_id not in HEMI_IDS:
            raise ModelError(f"Unknown cortical surface id: {surf_id}.")
        hemispheres.append(HEMI_IDS[surf_id])
        if int(hemi_src["nuse"]) == 0:
            raise ModelError("Source space hemisphere contains zero sources.")
    logger.info(
        "Source space ready: %d sources (%s).",
        sum(int(h["nuse"]) for h in src),
        "/".join(hemispheres),
    )
    return src


def _anatomy_params(config: ScientificConfig) -> dict[str, Any]:
    return {
        "anatomy": config.anatomy,
        "source_space": config.source_space,
        "conductivity": list(config.conductivity),
    }


def prepare_anatomy(
    config: ScientificConfig | None = None,
    use_cache: bool = True,
) -> AnatomyModel:
    """Prepare the complete V1 anatomical model (fsaverage + BEM + oct6).

    Artifacts are cached under ``<cache_dir>/anatomy/<fingerprint>/`` and
    reused only when the stored metadata record matches the fingerprint.

    This is a preparation-stage operation; it must never be called from the
    real-time loop.
    """
    config = config or default_config()
    subjects_dir = fetch_fsaverage_subjects_dir()
    fingerprint = anatomy_fingerprint(config)
    params = _anatomy_params(config)
    cache_dir = Path(config.cache_dir) / "anatomy" / fingerprint
    meta_path = cache_dir / "meta.json"
    bem_path = cache_dir / "model-bem-sol.fif"
    src_path = cache_dir / "source-space-src.fif"

    if use_cache and _meta_matches(meta_path, fingerprint, params):
        try:
            bem = mne.read_bem_solution(bem_path)
            src = mne.read_source_spaces(src_path)
            logger.info("Anatomy model loaded from cache: %s", cache_dir)
            return AnatomyModel(
                subject=config.anatomy,
                subjects_dir=subjects_dir,
                bem=bem,
                src=src,
                fingerprint=fingerprint,
                cache_hit=True,
            )
        except Exception as exc:
            logger.warning("Anatomy cache unusable (%s); rebuilding.", exc)

    bem = build_bem(config.anatomy, subjects_dir, config.conductivity)
    src = build_source_space(config.anatomy, subjects_dir, config.source_space)

    if use_cache:
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            mne.write_bem_solution(bem_path, bem, overwrite=True)
            mne.write_source_spaces(src_path, src, overwrite=True)
            _write_meta(
                meta_path,
                _cache_meta_payload("anatomy", fingerprint, params),
            )
            logger.info("Anatomy model cached: %s", cache_dir)
        except Exception as exc:
            logger.warning("Could not write anatomy cache (%s); continuing.", exc)

    model = AnatomyModel(
        subject=config.anatomy,
        subjects_dir=subjects_dir,
        bem=bem,
        src=src,
        fingerprint=fingerprint,
        cache_hit=False,
    )
    logger.info(
        "Anatomy model ready: subject=%s sources=%d hemispheres=%s",
        model.subject,
        model.n_sources,
        "/".join(model.hemispheres),
    )
    return model


# ---------------------------------------------------------------------------
# Forward model + lead field (Phase 4)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LeadField:
    """Lead field (gain matrix) extracted from a forward solution.

    Attributes
    ----------
    data
        Gain matrix, shape ``(n_channels, n_sources * n_orient)``.
    ch_names
        EEG channel names (rows), as used by the forward solution.
    n_sources
        Number of cortical source locations.
    n_orient
        Orientations per source (3 = free orientation).
    source_rr
        Source locations in meters, shape ``(n_sources, 3)``.
    """

    data: np.ndarray
    ch_names: tuple[str, ...]
    n_sources: int
    n_orient: int
    source_rr: np.ndarray

    @property
    def n_channels(self) -> int:
        """Number of EEG channels (rows)."""
        return int(self.data.shape[0])


@dataclass(frozen=True)
class ForwardResult:
    """Prepared, device-specific forward solution.

    Attributes
    ----------
    forward
        MNE forward solution.
    lead_field
        Extracted lead field.
    fingerprint
        Cache identity of this forward solution.
    reference
        Recording reference of the electrode geometry (used when preparing
        the inverse operator, e.g. to add an average-reference projector).
    cache_hit
        True when the forward was loaded from the fingerprinted cache.
    """

    forward: Forward
    lead_field: LeadField
    fingerprint: str
    reference: str = ""
    cache_hit: bool = field(default=False)


def extract_lead_field(forward: Forward) -> LeadField:
    """Extract the lead field from a prepared forward solution."""
    data = np.asarray(forward["sol"]["data"], dtype=float)
    ch_names = tuple(str(name) for name in forward["sol"]["row_names"])
    n_sources = int(forward["nsource"])
    if data.shape[1] % n_sources != 0:
        raise ModelError(
            f"Lead-field width {data.shape[1]} is not a multiple of "
            f"n_sources {n_sources}."
        )
    n_orient = data.shape[1] // n_sources
    source_rr = np.asarray(forward["source_rr"], dtype=float)
    if source_rr.shape != (n_sources, 3):
        raise ModelError(
            f"Unexpected source_rr shape {source_rr.shape}; "
            f"expected {(n_sources, 3)}."
        )
    if not np.isfinite(data).all():
        raise ModelError("Lead field contains non-finite values.")
    if not np.any(data):
        raise ModelError("Lead field is entirely zero.")
    return LeadField(
        data=data,
        ch_names=ch_names,
        n_sources=n_sources,
        n_orient=n_orient,
        source_rr=source_rr,
    )


def build_forward(
    anatomy: AnatomyModel,
    geometry: ElectrodeGeometry,
    config: ScientificConfig | None = None,
) -> Forward:
    """Compute the device-specific forward solution for fsaverage anatomy.

    Electrode positions are interpreted in the MRI frame (``trans=None``),
    matching MNE >= 1.8 standard montages on the fsaverage template.
    """
    config = config or default_config()
    if anatomy.bem is None:
        raise ModelError(
            "anatomy BEM solution is not available (it was released after "
            "an earlier forward build); call prepare_anatomy to reload it "
            "before rebuilding the forward model."
        )
    info = mne.create_info(
        ch_names=list(geometry.ch_names),
        sfreq=float(config.sampling_rate),
        ch_types="eeg",
    )
    info.set_montage(geometry.montage, on_missing="ignore")
    try:
        logger.info(
            "Computing forward solution (%d EEG channels, %d sources)...",
            len(geometry.ch_names),
            anatomy.n_sources,
        )
        forward = mne.make_forward_solution(
            info,
            trans=None,
            src=anatomy.src,
            bem=anatomy.bem,
            meg=False,
            eeg=True,
            mindist=0.0,
            n_jobs=1,
        )
    except Exception as exc:
        raise ModelError(f"Failed to compute forward solution: {exc}") from exc
    logger.info(
        "Forward solution ready: %d channels x %d sources.",
        int(forward["nchan"]),
        int(forward["nsource"]),
    )
    return forward


def _forward_params(config: ScientificConfig, geometry: ElectrodeGeometry) -> dict[str, Any]:
    return {
        "anatomy": _anatomy_params(config),
        "geometry": geometry_fingerprint(geometry),
        "reference": geometry.reference,
        "coordinate_frame": geometry.coordinate_frame,
    }


def prepare_forward(
    anatomy: AnatomyModel,
    geometry: ElectrodeGeometry,
    config: ScientificConfig | None = None,
    use_cache: bool = True,
) -> ForwardResult:
    """Prepare (or load from cache) the device-specific forward solution.

    Cache identity covers anatomy, electrode geometry, fiducials, coordinate
    frame and reference. Changing electrode positions invalidates the forward
    but reuses anatomy (master spec section 15).
    """
    config = config or default_config()
    fingerprint = forward_fingerprint(config, geometry)
    params = _forward_params(config, geometry)
    cache_dir = Path(config.cache_dir) / "forward" / fingerprint
    meta_path = cache_dir / "meta.json"
    fwd_path = cache_dir / "solution-fwd.fif"

    if use_cache and _meta_matches(meta_path, fingerprint, params):
        try:
            forward = mne.read_forward_solution(fwd_path)
            lead_field = extract_lead_field(forward)
            logger.info("Forward solution loaded from cache: %s", cache_dir)
            return ForwardResult(
                forward=forward,
                lead_field=lead_field,
                fingerprint=fingerprint,
                reference=geometry.reference,
                cache_hit=True,
            )
        except Exception as exc:
            logger.warning("Forward cache unusable (%s); rebuilding.", exc)

    forward = build_forward(anatomy, geometry, config)
    lead_field = extract_lead_field(forward)

    if use_cache:
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            mne.write_forward_solution(fwd_path, forward, overwrite=True)
            _write_meta(
                meta_path,
                _cache_meta_payload("forward", fingerprint, params),
            )
            logger.info("Forward solution cached: %s", cache_dir)
        except Exception as exc:
            logger.warning("Could not write forward cache (%s); continuing.", exc)

    return ForwardResult(
        forward=forward,
        lead_field=lead_field,
        fingerprint=fingerprint,
        reference=geometry.reference,
        cache_hit=False,
    )


# ---------------------------------------------------------------------------
# Inverse operator (Phase 5)
# ---------------------------------------------------------------------------


def inverse_fingerprint(
    config: ScientificConfig,
    forward_fprint: str,
    bads: Sequence[str] = (),
) -> str:
    """Fingerprint of everything that determines the inverse operator.

    Covers the forward solution identity, inverse settings (method, SNR,
    depth, loose), noise-covariance strategy and the bad-channel list.
    """
    return _canonical_hash(
        {
            "schema": CACHE_SCHEMA_VERSION,
            "kind": "inverse",
            "forward": forward_fprint,
            "inverse_method": config.inverse_method,
            "snr": config.snr,
            "depth": config.depth,
            "loose": config.loose,
            "noise_cov": config.noise_cov,
            "bads": sorted(bads),
        }
    )


@dataclass(frozen=True)
class InverseResult:
    """Prepared sLORETA inverse operator.

    Attributes
    ----------
    inverse_operator
        MNE inverse operator (``mne.inverse.InverseOperator``).
    info
        Channel info used to build the operator (includes bads).
    fingerprint
        Cache identity of this inverse operator.
    cache_hit
        True when loaded from the fingerprinted cache.
    """

    inverse_operator: Any
    info: mne.Info
    fingerprint: str
    cache_hit: bool = False


def _inverse_info(
    forward_result: ForwardResult,
    config: ScientificConfig,
    bads: Sequence[str],
) -> mne.Info:
    """Build the channel Info used for the inverse operator.

    Includes an average-reference projector when the electrode geometry
    used an average reference (MNE convention for rank handling).
    """
    ch_names = list(forward_result.lead_field.ch_names)
    info = mne.create_info(
        ch_names=ch_names,
        sfreq=float(config.sampling_rate),
        ch_types="eeg",
    )
    info["bads"] = list(bads)
    if forward_result.reference == "average":
        probe = mne.io.RawArray(np.zeros((len(ch_names), 1)), info, verbose="error")
        probe.set_eeg_reference("average", projection=True, verbose="error")
        info = probe.info
        info["bads"] = list(bads)
    return info


def build_inverse(
    forward_result: ForwardResult,
    config: ScientificConfig | None = None,
    bads: Sequence[str] = (),
) -> InverseResult:
    """Build the sLORETA inverse operator from a prepared forward solution.

    Uses an ad-hoc diagonal noise covariance by default (V1); an empirical
    resting-noise covariance can be supplied in a later phase.
    """
    config = config or default_config()
    bads = tuple(str(b) for b in bads)
    ch_names = list(forward_result.lead_field.ch_names)
    unknown = sorted(set(bads) - set(ch_names))
    if unknown:
        raise ModelError(f"bads contains channels not in the forward: {unknown}")
    info = _inverse_info(forward_result, config, bads)

    try:
        noise_cov = mne.make_ad_hoc_cov(info)
    except Exception as exc:
        raise ModelError(f"Failed to build ad-hoc noise covariance: {exc}") from exc

    try:
        logger.info(
            "Building %s inverse operator (lambda2=%.4g, bads=%s)...",
            config.inverse_method,
            config.lambda2,
            list(bads),
        )
        inverse_operator = mne.minimum_norm.make_inverse_operator(
            info,
            forward_result.forward,
            noise_cov,
            loose=config.loose,
            depth=config.depth,
            fixed="auto",
            rank=None,
            use_cps=True,
        )
    except Exception as exc:
        raise ModelError(f"Failed to build inverse operator: {exc}") from exc

    logger.info("Inverse operator ready.")
    return InverseResult(
        inverse_operator=inverse_operator,
        info=info,
        fingerprint=inverse_fingerprint(config, forward_result.fingerprint, bads),
        cache_hit=False,
    )


def _inverse_params(
    config: ScientificConfig,
    forward_fprint: str,
    bads: Sequence[str],
) -> dict[str, Any]:
    return {
        "forward": forward_fprint,
        "inverse_method": config.inverse_method,
        "snr": config.snr,
        "depth": config.depth,
        "loose": config.loose,
        "noise_cov": config.noise_cov,
        "bads": sorted(bads),
    }


def prepare_inverse(
    forward_result: ForwardResult,
    config: ScientificConfig | None = None,
    bads: Sequence[str] = (),
    use_cache: bool = True,
) -> InverseResult:
    """Prepare (or load from cache) the sLORETA inverse operator.

    The operator is prepared once during startup and reused for every
    real-time window; it must never be rebuilt inside the real-time loop.
    """
    config = config or default_config()
    bads = tuple(str(b) for b in bads)
    fingerprint = inverse_fingerprint(config, forward_result.fingerprint, bads)
    params = _inverse_params(config, forward_result.fingerprint, bads)
    cache_dir = Path(config.cache_dir) / "inverse" / fingerprint
    meta_path = cache_dir / "meta.json"
    inv_path = cache_dir / "inverse-inv.fif"

    if use_cache and _meta_matches(meta_path, fingerprint, params):
        try:
            inverse_operator = mne.minimum_norm.read_inverse_operator(inv_path)
            info = _inverse_info(forward_result, config, bads)
            logger.info("Inverse operator loaded from cache: %s", cache_dir)
            return InverseResult(
                inverse_operator=inverse_operator,
                info=info,
                fingerprint=fingerprint,
                cache_hit=True,
            )
        except Exception as exc:
            logger.warning("Inverse cache unusable (%s); rebuilding.", exc)

    result = build_inverse(forward_result, config, bads)

    if use_cache:
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            mne.minimum_norm.write_inverse_operator(
                inv_path, result.inverse_operator, overwrite=True
            )
            _write_meta(
                meta_path,
                _cache_meta_payload("inverse", fingerprint, params),
            )
            logger.info("Inverse operator cached: %s", cache_dir)
        except Exception as exc:
            logger.warning("Could not write inverse cache (%s); continuing.", exc)

    return result
