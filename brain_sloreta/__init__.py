"""Real-time EEG source localization (sLORETA) desktop application."""

__version__ = "0.1.0"

from brain_sloreta.config import ScientificConfig, default_config
from brain_sloreta.device import analyze_eeg
from brain_sloreta.eeg import CommonEEG
from brain_sloreta.logging_setup import get_logger
from brain_sloreta.model import (
    ForwardResult,
    InverseResult,
    ModelError,
    build_forward,
    build_inverse,
    prepare_anatomy,
    prepare_forward,
    prepare_inverse,
)
from brain_sloreta.realtime import (
    LslStreamSource,
    RealtimeEngine,
    RealtimeError,
    RealtimeState,
    RollingBuffer,
    WindowResult,
)
from brain_sloreta.sloreta import (
    SloretaEngine,
    SloretaError,
    SourceWindow,
    preprocess_window,
)
from brain_sloreta.visualization import (
    CortexViewer,
    RealtimeCortexBridge,
    ViewerState,
    VisualizationConfig,
    VisualizationError,
    VisualizationStats,
    VisualizationTimings,
)

__all__ = [
    "analyze_eeg",
    "build_forward",
    "build_inverse",
    "CommonEEG",
    "CortexViewer",
    "default_config",
    "ForwardResult",
    "get_logger",
    "InverseResult",
    "LslStreamSource",
    "RealtimeCortexBridge",
    "RealtimeEngine",
    "RealtimeError",
    "RealtimeState",
    "RollingBuffer",
    "ScientificConfig",
    "SloretaEngine",
    "SloretaError",
    "SourceWindow",
    "ViewerState",
    "VisualizationConfig",
    "VisualizationError",
    "VisualizationStats",
    "VisualizationTimings",
    "WindowResult",
    "preprocess_window",
]
