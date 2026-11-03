"""fsaverage cortical surface and 3D visualization (Phase 9).

Re-exports the core 3D visualization components from :mod:`brain_sloreta.visualization`.
"""

from __future__ import annotations

from brain_sloreta.visualization import (
    CortexViewer,
    RealtimeCortexBridge,
    ViewerState,
    VisualizationConfig,
    VisualizationError,
    VisualizationStats,
    VisualizationTimings,
    reduce_source_window,
    resolve_local_subjects_dir,
    resolve_source_spaces,
)

__all__ = [
    "CortexViewer",
    "RealtimeCortexBridge",
    "ViewerState",
    "VisualizationConfig",
    "VisualizationError",
    "VisualizationStats",
    "VisualizationTimings",
    "reduce_source_window",
    "resolve_local_subjects_dir",
    "resolve_source_spaces",
]
