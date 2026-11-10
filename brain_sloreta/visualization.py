"""Phase 9: 3D cortex visualization for real-time sLORETA source estimates.

Architecture (master spec):

    LSL stream
        ↓
    RealtimeEngine (Phase 8)
        ↓
    WindowResult (source_estimate: 8196 × 1000, + vertices)
        ↓
    RealtimeCortexBridge (latest-only hand-off, no VTK work)
        ↓
    CortexViewer.update()  ← called from the GUI/rendering thread only
        ↓
    mne.viz.Brain (ONE persistent fsaverage 3D cortex)

Design rules
------------
* **One persistent viewer**: exactly one :class:`mne.viz.Brain` is created
  by :class:`CortexViewer` and updated in place. No window is opened per
  frame and no per-update Brain instance is ever created.
* **Strict separation**: this module never runs model preparation,
  forward/inverse building, filtering, LSL acquisition or EEG buffering.
  It only consumes completed source estimates.
* **Verified vertex correspondence**: the source-estimate rows are mapped
  to ``src[0]["vertno"]`` / ``src[1]["vertno"]`` in the order produced by
  ``apply_inverse``. When the input carries vertices (``WindowResult`` /
  ``SourceWindow``), they are compared **exactly** with the viewer's
  source-space vertices; a mismatch raises :class:`VisualizationError`
  instead of displaying misordered data. Raw arrays cannot carry vertex
  metadata and are therefore reported as unverified
  (``VisualizationTimings.vertices_verified == False``).
* **Thread safety**: MNE Brain/VTK objects are created and updated on the
  thread that constructs the viewer. :meth:`CortexViewer.update` refuses
  to run on any other thread. The bridge's :meth:`~RealtimeCortexBridge.
  on_result` (called by the Phase 8 worker thread) only stores the newest
  result; :meth:`~RealtimeCortexBridge.pump` is called from the GUI thread
  to render it.
* **Latest-result scheduling**: the bridge keeps a single pending slot. If
  a newer estimate arrives before the GUI thread has rendered the previous
  one, the older pending estimate is dropped and counted — never queued.
* **Isolated timing**: visualization timing lives in
  :class:`VisualizationTimings` / :class:`VisualizationStats` and never
  touches Phase 8 scientific timing.
"""

from __future__ import annotations

import dataclasses
import gc
import os
import threading
import time
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from mne.source_space import SourceSpaces
from mne.viz import Brain
from numpy.typing import NDArray

try:  # MNE 1.11 helper used internally by Brain.add_data; guarded + fallback.
    from mne.viz._brain._brain import _update_limits as _mne_update_limits
except Exception:  # pragma: no cover - keeps the viewer working on other MNE
    _mne_update_limits = None

from brain_sloreta.config import PROJECT_ROOT, ScientificConfig, default_config
from brain_sloreta.logging_setup import get_logger

logger = get_logger("visualization")

#: Number of candidate sources per hemisphere in the locked oct6 source space.
HEMI_SOURCES: int = 4098

#: Total candidate cortical sources in the locked bilateral oct6 model.
TOTAL_SOURCES: int = 8196

#: Supported spatial reductions (2D window → 1D cortex activation).
SUPPORTED_REDUCTIONS: frozenset[str] = frozenset({"rms", "mean", "peak", "latest"})

#: Supported cortical surface meshes.
SUPPORTED_SURFACES: frozenset[str] = frozenset({"inflated", "white", "pial"})

#: Supported hemisphere display layouts.
SUPPORTED_HEMIS: frozenset[str] = frozenset({"both", "lh", "rh", "split"})

#: Supported camera views (MNE ``Brain`` builtin named perspectives).
SUPPORTED_VIEWS: frozenset[str] = frozenset({
    "auto", "lateral", "medial", "rostral", "caudal", "dorsal", "ventral",
    "frontal", "parietal", "axial", "sagittal", "coronal",
})

#: Minimum displayed frames between percentile-clim refreshes.
CLIM_REFRESH_FRAMES: int = 8

#: Relative ``fmax`` change that forces an early clim refresh.
CLIM_REL_TOLERANCE: float = 0.25


class VisualizationError(RuntimeError):
    """Raised when cortical visualization fails or inputs violate contracts."""


@dataclass(frozen=True)
class ClimSpec:
    """Normalized ``VisualizationConfig.clim`` entry.

    Attributes
    ----------
    kind
        ``"value"`` for absolute limits, ``"percentile"`` for limits derived
        from the data distribution.
    values
        Three numbers: low / middle / high. Percentiles are in ``[0, 100]``.
    """

    kind: str
    values: tuple[float, float, float]


def parse_clim(clim: dict[str, Any] | str | None) -> ClimSpec | None:
    """Validate and normalize a colormap-limit specification.

    Returns ``None`` when ``clim`` is unset (the viewer then re-derives
    limits from every frame). Anything malformed raises instead of being
    silently ignored, so a typo cannot quietly disable the colour contract.
    """
    if clim is None:
        return None
    if isinstance(clim, str):
        raise VisualizationError(
            f"Unsupported clim shorthand {clim!r}; pass "
            "dict(kind='value', lims=[...]) or "
            "dict(kind='percentile', percentiles=[...])."
        )
    if not isinstance(clim, dict):
        raise VisualizationError(
            f"clim must be a dict or None, got {type(clim).__name__}."
        )
    kind = clim.get("kind")
    if kind == "value":
        key = "lims"
    elif kind == "percentile":
        key = "percentiles"
    else:
        raise VisualizationError(
            f"Unsupported clim kind {kind!r}; expected 'value' or 'percentile'."
        )
    raw = clim.get(key)
    if not isinstance(raw, (list, tuple)) or len(raw) != 3:
        raise VisualizationError(
            f"clim['{key}'] must be a sequence of 3 numbers, got {raw!r}."
        )
    try:
        values = tuple(float(v) for v in raw)
    except (TypeError, ValueError) as exc:
        raise VisualizationError(
            f"clim['{key}'] must hold numbers, got {raw!r}."
        ) from exc
    if not all(np.isfinite(values)):
        raise VisualizationError(f"clim['{key}'] must be finite, got {values}.")
    if kind == "value":
        if not values[0] <= values[1] <= values[2]:
            raise VisualizationError(
                f"clim['lims'] must be non-decreasing, got {values}."
            )
    elif not 0.0 <= values[0] < values[1] < values[2] <= 100.0:
        raise VisualizationError(
            f"clim['percentiles'] must satisfy 0 <= lo < mid < hi <= 100, "
            f"got {values}."
        )
    return ClimSpec(kind=kind, values=values)


def _percentile_limits(
    values: NDArray[np.floating], percentiles: tuple[float, float, float]
) -> tuple[float, float, float]:
    """Strictly increasing low/mid/high limits from data percentiles.

    A degenerate window (no spread at all) is widened around its middle so
    the colour scale stays well-formed instead of collapsing.
    """
    fmin, fmid, fmax = (float(v) for v in np.percentile(values, percentiles))
    if not fmin < fmid < fmax:
        span = max(1.0, abs(fmid) * 0.5)
        fmin, fmid, fmax = fmid - span, fmid, fmid + span
    return fmin, fmid, fmax


class ViewerState(str, Enum):
    """Lifecycle state of :class:`CortexViewer`."""

    DISCONNECTED = "disconnected"
    READY = "ready"
    UPDATING = "updating"
    CLOSED = "closed"


@dataclass(frozen=True)
class VisualizationConfig:
    """Configuration for 3D cortex visualization.

    Attributes
    ----------
    subject
        FreeSurfer subject name (default ``"fsaverage"``).
    surf
        Cortical surface mesh to display (``"inflated"``, ``"white"``,
        ``"pial"``).
    hemi
        Hemispheres to display (``"both"``, ``"lh"``, ``"rh"``, ``"split"``).
    colormap
        Matplotlib colormap name (default ``"viridis"``).
    smoothing_steps
        Smoothing / interpolation steps from source points to mesh vertices.
        Display-only: does not alter the scientific source values.
    reduction
        How a 2D ``(8196, n_times)`` window is collapsed to ``(8196,)``:
        ``"latest"`` (default — end-of-window sample, display transform
        only), ``"rms"``, ``"mean"`` or ``"peak"``.
    clim
        Optional colormap limits. Either MNE-style absolute limits,
        ``dict(kind="value", lims=[lo, mid, hi])``, or **percentile**
        limits, ``dict(kind="percentile", percentiles=[lo, mid, hi])``.
        Percentile limits are derived from the display vector and held
        stable for ``CLIM_REFRESH_FRAMES`` frames (or until ``fmax``
        moves by more than ``CLIM_REL_TOLERANCE``), then re-derived —
        not permanently latched on the first frame.
    views
        Initial camera view(s) (``"lateral"``, ``"dorsal"``, ``"auto"``, ...).
    colorbar
        Whether MNE draws its integrated colorbar.
    transparent
        Whether values below ``fmin`` render transparent (the cortical
        surface shows through) instead of the colormap's first colour.
    offscreen
        Render without showing a window (headless tests).
    subjects_dir
        Local FreeSurfer subjects directory (contains ``fsaverage/``).
    """

    subject: str = "fsaverage"
    surf: str = "inflated"
    hemi: str = "both"
    colormap: str = "viridis"
    smoothing_steps: int = 1
    reduction: str = "latest"
    clim: dict[str, Any] | str | None = None
    views: str | Sequence[str] = "lateral"
    colorbar: bool = False
    transparent: bool = False
    offscreen: bool = False
    subjects_dir: Path | str | None = None

    def __post_init__(self) -> None:
        if self.surf not in SUPPORTED_SURFACES:
            raise VisualizationError(
                f"Unsupported surface '{self.surf}'; must be one of "
                f"{sorted(SUPPORTED_SURFACES)}."
            )
        if self.hemi not in SUPPORTED_HEMIS:
            raise VisualizationError(
                f"Unsupported hemi '{self.hemi}'; must be one of "
                f"{sorted(SUPPORTED_HEMIS)}."
            )
        if self.reduction not in SUPPORTED_REDUCTIONS:
            raise VisualizationError(
                f"Unsupported reduction '{self.reduction}'; must be one of "
                f"{sorted(SUPPORTED_REDUCTIONS)}."
            )
        views = (
            (self.views,) if isinstance(self.views, str) else tuple(self.views)
        )
        if not views:
            raise VisualizationError("views must name at least one camera view.")
        for view in views:
            if view not in SUPPORTED_VIEWS:
                raise VisualizationError(
                    f"Unsupported camera view '{view}'; must be one of "
                    f"{sorted(SUPPORTED_VIEWS)}."
                )
        parse_clim(self.clim)  # fail loudly on a malformed colour contract
        if self.smoothing_steps < 0:
            raise VisualizationError(
                f"smoothing_steps must be non-negative, got {self.smoothing_steps}."
            )


@dataclass(frozen=True)
class VisualizationTimings:
    """Timing measurements for one cortex visualization update.

    Attributes
    ----------
    received_perf
        ``perf_counter`` timestamp when :meth:`CortexViewer.update` started.
    reduction_time_s
        Time spent reducing 2D window data to 1D vertex activations.
    update_time_s
        Time spent applying data to the MNE Brain and refreshing the scene.
    total_render_s
        Whole :meth:`CortexViewer.update` call duration.
    latency_s
        Queue + render latency, filled in by
        :meth:`RealtimeCortexBridge.pump` (0.0 when updated directly).
    vertices_verified
        True when the estimate's vertices were checked against the viewer's
        source space (False for raw arrays without vertex metadata).
    """

    received_perf: float
    reduction_time_s: float
    update_time_s: float
    total_render_s: float
    latency_s: float = 0.0
    vertices_verified: bool = False


@dataclass
class VisualizationStats:
    """Aggregate statistics across multiple visualization updates."""

    n_updates: int = 0
    n_dropped: int = 0
    n_errors: int = 0
    sum_update_s: float = 0.0
    max_update_s: float = 0.0
    sum_latency_s: float = 0.0
    max_latency_s: float = 0.0
    last_timings: VisualizationTimings | None = None

    @property
    def mean_update_s(self) -> float:
        return self.sum_update_s / self.n_updates if self.n_updates else 0.0

    @property
    def mean_latency_s(self) -> float:
        return self.sum_latency_s / self.n_updates if self.n_updates else 0.0


def resolve_local_subjects_dir(configured_dir: Path | str | None = None) -> Path:
    """Resolve the local fsaverage subjects directory (no downloads).

    Priority: explicit ``configured_dir`` → ``SUBJECTS_DIR`` environment
    variable (when it contains ``fsaverage/``) → the active project's
    ``<PROJECT_ROOT>/data/mne/MNE-fsaverage-data``. Raises
    :class:`VisualizationError` when no local fsaverage is available; Phase 9
    never fetches datasets from the network.
    """
    if configured_dir is not None:
        p = Path(configured_dir).resolve()
        if (p / "fsaverage").is_dir():
            return p
        raise VisualizationError(
            f"Configured subjects_dir does not contain 'fsaverage': {p}"
        )

    candidates: list[Path] = []
    env_dir = os.environ.get("SUBJECTS_DIR")
    if env_dir:
        candidates.append(Path(env_dir))
    candidates.append(PROJECT_ROOT / "data" / "mne" / "MNE-fsaverage-data")

    for candidate in candidates:
        p = candidate.resolve()
        if (p / "fsaverage").is_dir():
            return p
    raise VisualizationError(
        "Local fsaverage data not found (looked in: "
        f"{', '.join(str(c) for c in candidates)}). Phase 9 does not download "
        "datasets; provide subjects_dir explicitly or place the MNE "
        "MNE-fsaverage-data directory under <project>/data/mne/."
    )


def resolve_source_spaces(
    src: SourceSpaces | None = None,
    config: ScientificConfig | None = None,
) -> SourceSpaces:
    """Resolve and validate the bilateral oct6 cortical source space.

    When ``src`` is provided it is validated and returned unchanged. Only
    when it is omitted is the prepared anatomy loaded (startup-only, never
    inside an update).
    """
    if src is not None:
        _validate_source_spaces(src)
        return src

    config = config or default_config()
    from brain_sloreta.model import prepare_anatomy

    anatomy = prepare_anatomy(config)
    _validate_source_spaces(anatomy.src)
    return anatomy.src


def _validate_source_spaces(src: SourceSpaces) -> None:
    """Validate the locked bilateral oct6 source space (4098 + 4098)."""
    if len(src) != 2:
        raise VisualizationError(
            f"Expected bilateral source space (length 2), got {len(src)}."
        )
    for hemi_idx, name in enumerate(("LH", "RH")):
        hemi_src = src[hemi_idx]
        if hemi_src.get("type") != "surf":
            raise VisualizationError(
                f"{name} source space is not a surface ('surf') source space."
            )
        nuse = int(hemi_src["nuse"])
        if nuse != HEMI_SOURCES:
            raise VisualizationError(
                f"Expected {HEMI_SOURCES} {name} sources, got {nuse}."
            )
        vertno = np.asarray(hemi_src["vertno"])
        if vertno.shape != (nuse,) or vertno.ndim != 1:
            raise VisualizationError(
                f"{name} 'vertno' shape {vertno.shape} does not match nuse "
                f"{nuse}."
            )
        if not np.issubdtype(vertno.dtype, np.integer):
            raise VisualizationError(f"{name} 'vertno' must hold integers.")
    if int(src[0]["nuse"]) + int(src[1]["nuse"]) != TOTAL_SOURCES:
        raise VisualizationError(
            f"Expected {TOTAL_SOURCES} total sources, got "
            f"{int(src[0]['nuse']) + int(src[1]['nuse'])}."
        )


def reduce_source_window(
    data: NDArray[np.floating],
    method: str = "rms",
) -> NDArray[np.floating]:
    """Reduce a 2D source estimate ``(8196, n_times)`` to ``(8196,)``.

    The reduction is a display transform only; the underlying scientific
    array is never modified.
    """
    arr = np.asarray(data, dtype=float)
    if arr.ndim == 1:
        if arr.shape[0] != TOTAL_SOURCES:
            raise VisualizationError(
                f"Expected 1D vector of length {TOTAL_SOURCES}, got "
                f"{arr.shape[0]}."
            )
        return arr
    if arr.ndim != 2:
        raise VisualizationError(
            f"Expected 1D or 2D source estimate array, got ndim={arr.ndim} "
            f"with shape {arr.shape}."
        )
    if arr.shape[0] != TOTAL_SOURCES:
        raise VisualizationError(
            f"Expected array with {TOTAL_SOURCES} rows, got shape {arr.shape}."
        )
    if arr.shape[1] < 1:
        raise VisualizationError("Source estimate array has 0 time points.")

    if method == "rms":
        return np.sqrt(np.mean(arr**2, axis=1))
    if method == "mean":
        return np.mean(arr, axis=1)
    if method == "peak":
        return np.max(arr, axis=1)
    if method == "latest":
        return arr[:, -1]
    raise VisualizationError(f"Unsupported reduction method '{method}'.")


class CortexViewer:
    """Persistent 3D cortex visualizer for sLORETA source activity.

    Parameters
    ----------
    config
        Visualization options.
    src
        Prepared bilateral oct6 source space. When omitted, the cached
        anatomy is loaded once at construction.
    subjects_dir
        FreeSurfer subjects directory (defaults to the active project's
        local fsaverage data).
    """

    def __init__(
        self,
        config: VisualizationConfig | None = None,
        src: SourceSpaces | None = None,
        subjects_dir: Path | str | None = None,
    ) -> None:
        self._config = config or VisualizationConfig()
        self._subjects_dir = resolve_local_subjects_dir(
            subjects_dir or self._config.subjects_dir
        )
        self._src = resolve_source_spaces(src)

        self._lh_vertno: NDArray[np.int64] = np.asarray(
            self._src[0]["vertno"], dtype=np.int64
        )
        self._rh_vertno: NDArray[np.int64] = np.asarray(
            self._src[1]["vertno"], dtype=np.int64
        )
        self._n_lh = int(self._lh_vertno.size)
        self._n_rh = int(self._rh_vertno.size)

        self._stats = VisualizationStats()
        self._lock = threading.RLock()
        self._render_lock = threading.Lock()
        self._state = ViewerState.DISCONNECTED
        self._brain: Brain | None = None
        self._render_thread: int | None = None
        self._in_place_ready = False
        self._n_full_updates = 0
        self._n_in_place_updates = 0
        #: Active percentile-derived limits (held between refreshes).
        self._latched_clim: tuple[float, float, float] | None = None
        self._clim_frames_since_refresh: int = 0

        self._init_brain()

    # -- construction ------------------------------------------------------

    def _init_brain(self) -> None:
        if self._config.offscreen:
            try:
                import pyvista as pv

                pv.OFF_SCREEN = True
            except ImportError:  # pragma: no cover - pyvista is a dependency
                pass

        logger.info(
            "Initializing CortexViewer: subject=%s surf=%s hemi=%s offscreen=%s",
            self._config.subject,
            self._config.surf,
            self._config.hemi,
            self._config.offscreen,
        )
        try:
            self._brain = Brain(
                subject=self._config.subject,
                hemi=self._config.hemi,
                surf=self._config.surf,
                subjects_dir=self._subjects_dir,
                views=self._config.views,
                show=not self._config.offscreen,
            )
        except Exception as exc:
            with self._lock:
                self._state = ViewerState.CLOSED
            raise VisualizationError(
                f"Failed to initialize MNE Brain viewer: {exc}"
            ) from exc
        self._render_thread = threading.get_ident()
        with self._lock:
            self._state = ViewerState.READY

    # -- properties --------------------------------------------------------

    @property
    def config(self) -> VisualizationConfig:
        return self._config

    @property
    def state(self) -> ViewerState:
        with self._lock:
            return self._state

    @property
    def subjects_dir(self) -> Path:
        return self._subjects_dir

    @property
    def stats(self) -> VisualizationStats:
        with self._lock:
            return self._stats

    @property
    def brain(self) -> Brain | None:
        """The single persistent MNE Brain instance (camera/view controls)."""
        return self._brain

    @property
    def is_closed(self) -> bool:
        with self._lock:
            return self._state == ViewerState.CLOSED or self._brain is None

    @property
    def source_space(self) -> SourceSpaces:
        return self._src

    @property
    def hemisphere_vertices(self) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
        """The exact ``(lh, rh)`` source-space vertices the viewer displays."""
        return self._lh_vertno.copy(), self._rh_vertno.copy()

    @property
    def using_in_place(self) -> bool:
        """True when the persistent mesh can be updated without a redraw."""
        return self._in_place_ready

    @property
    def in_place_updates(self) -> int:
        """Number of updates applied to the existing mesh data layers."""
        return self._n_in_place_updates

    @property
    def full_updates(self) -> int:
        """Number of full ``remove_data`` + ``add_data`` redraws performed."""
        return self._n_full_updates

    @property
    def latched_clim(self) -> tuple[float, float, float] | None:
        """Active percentile-derived colour limits.

        ``None`` until the first percentile frame arrives, and ``None`` for
        the whole session when ``clim`` is unset or uses ``kind="value"``.
        Limits are held between refreshes (see ``CLIM_REFRESH_FRAMES``).
        """
        return self._latched_clim

    @property
    def hemispheres(self) -> tuple[str, ...]:
        """Hemispheres displayed by the persistent viewer."""
        if self._config.hemi in ("both", "split"):
            return ("lh", "rh")
        return (self._config.hemi,)

    # -- camera -------------------------------------------------------------

    def show_view(self, view: str) -> None:
        """Orient the camera to a named MNE perspective (``"dorsal"`` ...).

        Presentation only: geometry, data and colour limits are untouched.
        Must run on the thread that created the viewer.
        """
        if view not in SUPPORTED_VIEWS:
            raise VisualizationError(
                f"Unsupported camera view '{view}'; must be one of "
                f"{sorted(SUPPORTED_VIEWS)}."
            )
        if threading.get_ident() != self._render_thread:
            raise VisualizationError(
                "CortexViewer.show_view() must run on the thread that created "
                "the viewer (the GUI/rendering thread)."
            )
        brain = self._brain
        if brain is None:
            raise VisualizationError("Cortex viewer is not initialized.")
        try:
            with self._render_lock:
                brain.show_view(view)
                self._refresh_render()
        except VisualizationError:
            raise
        except Exception as exc:  # noqa: BLE001 - MNE/pyvista view errors
            raise VisualizationError(
                f"Failed to switch camera to '{view}': {exc}"
            ) from exc

    # -- update ------------------------------------------------------------

    def update(self, source_data: Any) -> VisualizationTimings:
        """Display one source estimate on the persistent 3D cortex.

        Accepts a Phase 8 :class:`~brain_sloreta.realtime.WindowResult`
        (preferred), a :class:`~brain_sloreta.sloreta.SourceWindow`, or a
        raw ``(8196,)`` / ``(8196, n_times)`` array. The underlying data is
        never modified, reordered or reshaped beyond the display split.
        """
        t_recv = time.perf_counter()

        if threading.get_ident() != self._render_thread:
            raise VisualizationError(
                "CortexViewer.update() must run on the thread that created "
                "the viewer (the GUI/rendering thread)."
            )

        with self._lock:
            if self._state == ViewerState.CLOSED or self._brain is None:
                raise VisualizationError("Cannot update closed CortexViewer.")
            if self._state == ViewerState.UPDATING:
                raise VisualizationError("A visualization update is already in progress.")
            self._state = ViewerState.UPDATING

        try:
            arr, vertices = self._extract_input(source_data)
            verified = self._verify_vertices(vertices)

            if not np.isfinite(arr).all():
                raise VisualizationError(
                    "Source estimate contains non-finite values."
                )

            t_red_start = time.perf_counter()
            reduced = reduce_source_window(arr, method=self._config.reduction)
            if reduced.shape != (TOTAL_SOURCES,):
                raise VisualizationError(
                    f"Reduced source vector has shape {reduced.shape}; "
                    f"expected {(TOTAL_SOURCES,)}."
                )
            reduction_s = time.perf_counter() - t_red_start

            t_up_start = time.perf_counter()
            with self._render_lock:
                self._apply_to_mesh(reduced)
            update_s = time.perf_counter() - t_up_start
            total_s = time.perf_counter() - t_recv

            timings = VisualizationTimings(
                received_perf=t_recv,
                reduction_time_s=reduction_s,
                update_time_s=update_s,
                total_render_s=total_s,
                latency_s=0.0,
                vertices_verified=verified,
            )
            with self._lock:
                if self._state != ViewerState.CLOSED:
                    self._state = ViewerState.READY
                st = self._stats
                st.n_updates += 1
                st.sum_update_s += update_s
                st.max_update_s = max(st.max_update_s, update_s)
                st.last_timings = timings
            return timings
        except Exception as exc:
            with self._lock:
                if self._state != ViewerState.CLOSED:
                    self._state = ViewerState.READY
                self._stats.n_errors += 1
            if isinstance(exc, VisualizationError):
                raise
            raise VisualizationError(f"Failed to update 3D mesh: {exc}") from exc

    def _extract_input(
        self, source_data: Any
    ) -> tuple[NDArray[np.floating], Any | None]:
        """Extract the raw array and optional vertex metadata from an input."""
        if hasattr(source_data, "source_estimate") and hasattr(
            source_data, "window_end_time"
        ):
            if source_data.source_estimate is None:
                raise VisualizationError("WindowResult has no source estimate.")
            arr = np.asarray(source_data.source_estimate, dtype=float)
            return arr, getattr(source_data, "vertices", None)

        if hasattr(source_data, "data") and hasattr(source_data, "t0"):
            arr = np.asarray(source_data.data, dtype=float)
            return arr, getattr(source_data, "vertices", None)

        return np.asarray(source_data, dtype=float), None

    def _verify_vertices(self, vertices: Any | None) -> bool:
        """Check estimate vertices against the viewer's source space exactly."""
        if vertices is None:
            return False
        try:
            seq = tuple(vertices)
        except TypeError as exc:
            raise VisualizationError(
                f"Vertex metadata must be a sequence of two arrays, got "
                f"{type(vertices).__name__}."
            ) from exc
        if len(seq) != 2:
            raise VisualizationError(
                f"Expected vertices for 2 hemispheres, got {len(seq)}."
            )
        for got, expected, name in (
            (seq[0], self._lh_vertno, "LH"),
            (seq[1], self._rh_vertno, "RH"),
        ):
            arr = np.asarray(got)
            if arr.ndim != 1 or arr.shape != expected.shape:
                raise VisualizationError(
                    f"{name} vertex array shape {arr.shape} does not match "
                    f"the source space {expected.shape}."
                )
            if not np.array_equal(arr.astype(np.int64), expected):
                raise VisualizationError(
                    f"{name} source-estimate vertices do not match the "
                    "configured source space; refusing to display misordered "
                    "source activity."
                )
        return True

    def _apply_to_mesh(self, reduced: NDArray[np.floating]) -> None:
        """Apply 1D activation to the persistent Brain (both hemispheres)."""
        brain = self._brain
        assert brain is not None
        lh_data = reduced[: self._n_lh]
        rh_data = reduced[self._n_lh :]
        if lh_data.size != self._lh_vertno.size or rh_data.size != self._n_rh:
            raise VisualizationError(
                "Hemisphere splits do not match the source-space vertex counts."
            )
        if not (np.isfinite(lh_data).all() and np.isfinite(rh_data).all()):
            raise VisualizationError("Reduced source activity is non-finite.")

        fmin = fmid = fmax = None
        spec = parse_clim(self._config.clim)
        if spec is not None:
            if spec.kind == "value":
                fmin, fmid, fmax = spec.values
            else:
                # Percentile limits stay stable between refreshes so the
                # scale does not flicker every frame, but they are not
                # permanently locked to the first (often blink-dominated)
                # estimate.
                candidate = _percentile_limits(
                    np.concatenate((lh_data, rh_data)), spec.values
                )
                if self._latched_clim is None:
                    self._latched_clim = candidate
                    self._clim_frames_since_refresh = 0
                else:
                    self._clim_frames_since_refresh += 1
                    old_fmax = self._latched_clim[2]
                    span = max(abs(old_fmax), abs(candidate[2]), 1e-12)
                    rel = abs(candidate[2] - old_fmax) / span
                    if (
                        self._clim_frames_since_refresh >= CLIM_REFRESH_FRAMES
                        or rel > CLIM_REL_TOLERANCE
                    ):
                        self._latched_clim = candidate
                        self._clim_frames_since_refresh = 0
                fmin, fmid, fmax = self._latched_clim

        if fmin is None:
            data_min = float(min(lh_data.min(), rh_data.min()))
            data_max = float(max(lh_data.max(), rh_data.max()))
            if abs(data_max - data_min) < 1e-12:
                span = max(1.0, abs(data_min) * 0.5)
                fmin, fmid, fmax = data_min - span, data_min, data_min + span

        if self._can_update_in_place():
            try:
                self._update_in_place(lh_data, rh_data, fmin, fmid, fmax)
            except Exception as exc:  # noqa: BLE001 - fall back to a full redraw
                logger.warning(
                    "In-place mesh update failed (%s); falling back to a "
                    "full redraw.",
                    exc,
                )
                self._apply_full(lh_data, rh_data, fmin, fmid, fmax)
                self._n_full_updates += 1
            else:
                self._n_in_place_updates += 1
        else:
            self._apply_full(lh_data, rh_data, fmin, fmid, fmax)
            self._n_full_updates += 1
        self._refresh_render()

    def _display_data(
        self,
        lh_data: NDArray[np.floating],
        rh_data: NDArray[np.floating],
    ) -> list[tuple[str, NDArray[np.floating], NDArray[np.int64]]]:
        """Per-hemisphere ``(name, values, vertices)`` in display order."""
        out: list[tuple[str, NDArray[np.floating], NDArray[np.int64]]] = []
        for hemi, values, vertno in (
            ("lh", lh_data, self._lh_vertno),
            ("rh", rh_data, self._rh_vertno),
        ):
            if hemi in self.hemispheres:
                out.append((hemi, values, vertno))
        return out

    def _apply_full(
        self,
        lh_data: NDArray[np.floating],
        rh_data: NDArray[np.floating],
        fmin: float | None,
        fmid: float | None,
        fmax: float | None,
    ) -> None:
        """Legacy path: rebuild the data layers with ``remove_data``/``add_data``."""
        brain = self._brain
        assert brain is not None
        brain.remove_data()
        for hemi, values, vertno in self._display_data(lh_data, rh_data):
            brain.add_data(
                values,
                hemi=hemi,
                vertices=vertno,
                smoothing_steps=self._config.smoothing_steps,
                colorbar=self._config.colorbar,
                colormap=self._config.colormap,
                transparent=self._config.transparent,
                fmin=fmin,
                fmid=fmid,
                fmax=fmax,
            )
        self._in_place_ready = self._has_updateable_layers()

    def _has_updateable_layers(self) -> bool:
        """Whether the current Brain exposes the verified in-place data layers.

        This inspects MNE's private ``_data``/``_layered_meshes`` structures.
        It is deliberately defensive: any mismatch (other MNE version, missing
        overlay, unexpected actor) makes the viewer stay on the legacy full
        redraw path instead of guessing.
        """
        if _mne_update_limits is None:
            return False
        brain = self._brain
        if brain is None:
            return False
        if not callable(getattr(brain, "_update_current_time_idx", None)):
            return False
        if not callable(getattr(brain, "_update_colormap_range", None)):
            return False
        meshes = getattr(brain, "_layered_meshes", None)
        data = getattr(brain, "_data", None)
        if not isinstance(meshes, dict) or not isinstance(data, dict):
            return False
        for hemi in self.hemispheres:
            mesh = meshes.get(hemi)
            hemi_data = data.get(hemi)
            if mesh is None or not isinstance(hemi_data, dict):
                return False
            overlays = getattr(mesh, "_overlays", None)
            if not overlays or "data" not in overlays:
                return False
            if getattr(mesh, "_actor", None) is None:
                return False
            if hemi_data.get("array") is None:
                return False
            vertices = hemi_data.get("vertices")
            if vertices is None:
                return False
            expected = self._lh_vertno if hemi == "lh" else self._rh_vertno
            if not np.array_equal(
                np.asarray(vertices, dtype=np.int64), expected
            ):
                return False
        return True

    def _can_update_in_place(self) -> bool:
        return self._in_place_ready and self._has_updateable_layers()

    def _update_in_place(
        self,
        lh_data: NDArray[np.floating],
        rh_data: NDArray[np.floating],
        fmin: float | None,
        fmid: float | None,
        fmax: float | None,
    ) -> None:
        """Update the existing overlay scalars without rebuilding the mesh.

        Uses the same MNE mechanism MNE itself uses to advance displayed data
        over time (``_update_current_time_idx``): replace each hemisphere's
        4098 source values, reuse the cached smoothing operator, recompute the
        colour range exactly like ``add_data``, and update the ``data`` overlay
        of the persistent mesh.
        """
        brain = self._brain
        assert brain is not None
        displays = self._display_data(lh_data, rh_data)
        if not displays:
            raise VisualizationError("No hemispheres configured for display.")

        data = brain._data
        for hemi, values, vertno in displays:
            hemi_data = data.get(hemi)
            if not isinstance(hemi_data, dict):
                raise VisualizationError(
                    f"In-place update unavailable for hemisphere '{hemi}'."
                )
            stored = hemi_data.get("vertices")
            if stored is None or not np.array_equal(
                np.asarray(stored, dtype=np.int64), vertno
            ):
                raise VisualizationError(
                    f"{hemi.upper()} vertices changed; refusing in-place update."
                )
            hemi_data["array"] = np.asarray(values, dtype=float)

        if fmin is None:
            assert _mne_update_limits is not None
            # Replicate ``add_data``'s per-hemisphere limit computation: later
            # displayed hemispheres override earlier ones (same order/merging).
            for _hemi, values, _vertno in displays:
                fmin, fmid, fmax = _mne_update_limits(
                    None, None, None, None, np.asarray(values, dtype=float)
                )
        assert fmin is not None and fmid is not None and fmax is not None
        brain._update_colormap_range(
            fmin=float(fmin), fmid=float(fmid), fmax=float(fmax), alpha=1.0
        )
        brain._update_current_time_idx(0)

    def _refresh_render(self) -> None:
        if self._config.offscreen:
            return
        plotter = getattr(self._brain, "plotter", None)
        if plotter is None:
            return
        try:
            plotter.render()
        except Exception as exc:  # pragma: no cover - windowing dependent
            logger.debug("plotter.render() failed: %s", exc)
        app = getattr(plotter, "app", None)
        if app is not None:
            try:
                app.processEvents()
            except Exception as exc:  # pragma: no cover - windowing dependent
                logger.debug("processEvents() failed: %s", exc)

    def note_dropped(self, count: int = 1) -> None:
        """Record that superseded pending estimates were dropped."""
        with self._lock:
            self._stats.n_dropped += int(count)

    def note_latency(self, latency_s: float) -> None:
        """Record the queue + render latency of one pumped estimate."""
        with self._lock:
            self._stats.sum_latency_s += float(latency_s)
            self._stats.max_latency_s = max(
                self._stats.max_latency_s, float(latency_s)
            )

    # -- lifecycle ---------------------------------------------------------

    def close(self) -> None:
        """Close the 3D viewer and release VTK resources (idempotent)."""
        with self._lock:
            if self._state == ViewerState.CLOSED:
                return
            self._state = ViewerState.CLOSED
            brain = self._brain
            self._brain = None
            self._in_place_ready = False
        if brain is not None:
            with self._render_lock:
                try:
                    brain.close()
                except Exception as exc:  # pragma: no cover - windowing dependent
                    logger.warning("Error during Brain.close(): %s", exc)
        logger.info("CortexViewer closed.")

    def __enter__(self) -> "CortexViewer":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class RealtimeCortexBridge:
    """Latest-result hand-off from the Phase 8 engine thread to the GUI thread.

    ``on_result`` is called by the :class:`~brain_sloreta.realtime.
    RealtimeEngine` worker (via ``on_result=``) and never touches VTK. It
    stores at most one pending estimate: a newer estimate replaces an older
    pending one (counted as dropped). ``pump`` — called from the GUI/rendering
    thread — renders the newest pending estimate.

    Parameters
    ----------
    viewer
        Persistent :class:`CortexViewer` (created on the GUI thread).
    engine
        Optional Phase 8 :class:`~brain_sloreta.realtime.RealtimeEngine`.
        When attached, every :meth:`pump` (and :meth:`stop`) drains the
        engine's result queue and releases those ``WindowResult`` objects.
        The callback hand-off already carries the newest estimate, so the
        queued copies are not needed by this consumer and must not be
        retained (each one owns a full source-estimate array).
    """

    def __init__(self, viewer: CortexViewer, engine: Any | None = None) -> None:
        self._viewer = viewer
        self._engine: Any | None = None
        self._lock = threading.Lock()
        self._pending: Any | None = None
        self._pending_perf: float | None = None
        self._dropped = 0
        self._n_pumped = 0
        self._n_errors = 0
        self._n_drained = 0
        self._last_timings: VisualizationTimings | None = None
        self._last_result: Any | None = None
        if engine is not None:
            self.attach_engine(engine)

    @property
    def viewer(self) -> CortexViewer:
        return self._viewer

    @property
    def engine(self) -> Any | None:
        """The engine whose result queue this consumer drains (if attached)."""
        with self._lock:
            return self._engine

    def attach_engine(self, engine: Any | None) -> None:
        """Attach (or detach) the engine queue drained on every pump."""
        with self._lock:
            self._engine = engine

    @property
    def drained_count(self) -> int:
        """Number of queued results released by this consumer so far."""
        with self._lock:
            return self._n_drained

    def _drain_engine_queue(self) -> int:
        """Release results the engine queued in addition to the callback.

        With ``on_result`` the newest estimate is already in the pending
        slot; leaving the queue copies unread retains one full
        ``(8196, 1000)`` array per produced result. Draining keeps consumer
        memory bounded without changing the engine or its queue semantics.
        """
        engine = self._engine
        if engine is None:
            return 0
        drain = getattr(engine, "drain_results", None)
        if not callable(drain):
            return 0
        try:
            released = drain()
        except Exception as exc:  # noqa: BLE001 - rendering must not fail here
            logger.debug("Draining engine results failed: %s", exc)
            return 0
        count = len(released)
        del released  # drop the last references immediately
        if count:
            with self._lock:
                self._n_drained += count
            # Release any reference cycles now: every result is a full
            # (8196, 1000) array (~65 MB) on a low-RAM machine.
            gc.collect()
        return count

    @property
    def dropped_count(self) -> int:
        with self._lock:
            return self._dropped

    @property
    def pending_count(self) -> int:
        with self._lock:
            return 0 if self._pending is None else 1

    @property
    def n_pumped(self) -> int:
        with self._lock:
            return self._n_pumped

    @property
    def n_errors(self) -> int:
        with self._lock:
            return self._n_errors

    @property
    def last_timings(self) -> VisualizationTimings | None:
        with self._lock:
            return self._last_timings

    @property
    def last_pumped_result(self) -> Any | None:
        """The estimate rendered by the most recent :meth:`pump`."""
        with self._lock:
            return self._last_result

    def on_result(self, result: Any) -> None:
        """Store the newest estimate (thread-safe; never renders)."""
        if getattr(result, "status", "ok") != "ok":
            return
        if hasattr(result, "source_estimate") and result.source_estimate is None:
            return
        now = time.perf_counter()
        replaced = False
        with self._lock:
            if self._pending is not None:
                self._dropped += 1
                replaced = True
            self._pending = result
            self._pending_perf = now
        if replaced:
            self._viewer.note_dropped()

    def set_view(self, view: str) -> None:
        """Orient the persistent viewer's camera (GUI/render thread only).

        Presentation only: no estimate, colour limit or statistic changes.
        """
        self._viewer.show_view(view)

    def drain(self) -> int:
        """Release queued engine results without rendering (GUI thread).

        Safe to call every GUI tick: frees ``(8196, 1000)`` arrays the
        engine enqueues in addition to the latest-only callback hand-off.
        """
        return self._drain_engine_queue()

    def pump(self) -> VisualizationTimings | None:
        """Render the newest pending estimate on the calling (GUI) thread.

        Returns the update timings, or ``None`` when nothing is pending.
        """
        self._drain_engine_queue()
        with self._lock:
            if self._pending is None:
                return None
            result = self._pending
            receipt = self._pending_perf
            self._pending = None
            self._pending_perf = None

        try:
            timings = self._viewer.update(result)
        except Exception as exc:
            with self._lock:
                self._n_errors += 1
            logger.error("Bridge failed to update viewer: %s", exc)
            raise

        latency = 0.0 if receipt is None else max(
            0.0, time.perf_counter() - receipt
        )
        timings = dataclasses.replace(timings, latency_s=latency)
        self._viewer.note_latency(latency)
        with self._lock:
            self._n_pumped += 1
            self._last_timings = timings
            self._last_result = result
        return timings

    def stop(self) -> None:
        """Discard any pending estimate and release queued engine results."""
        self._drain_engine_queue()
        with self._lock:
            self._pending = None
            self._pending_perf = None

    def close(self) -> None:
        """Discard pending work and close the viewer."""
        self.stop()
        self._viewer.close()

    def __enter__(self) -> "RealtimeCortexBridge":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
