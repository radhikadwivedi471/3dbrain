"""Real-time scientific calculation: preprocessing + sLORETA source estimates.

The engine applies a **prepared** inverse operator to rolling EEG windows.
Model preparation never happens here (master spec sections 11–12).
"""

from __future__ import annotations

from dataclasses import dataclass

import mne
import numpy as np
from mne import Evoked, EvokedArray
from mne.minimum_norm import apply_inverse, prepare_inverse_operator
from numpy.typing import NDArray

from brain_sloreta.config import ScientificConfig, default_config
from brain_sloreta.logging_setup import get_logger

logger = get_logger("sloreta")


class SloretaError(RuntimeError):
    """Raised when sLORETA estimation fails on an EEG window."""


@dataclass(frozen=True)
class SourceWindow:
    """One source estimate for one EEG analysis window.

    Attributes
    ----------
    data
        Source activity, shape ``(n_sources, n_times)``, one value per
        cortical source (orientation-collapsed magnitude).
    times
        Window times in seconds relative to window start.
    t0
        Timestamp (seconds) of the first sample of the window.
    vertices
        Per-hemisphere source-space vertex numbers actually used by
        ``apply_inverse`` (``stc.vertices``), in row order. Consumers
        (e.g. visualization) must use these — never an assumed order.
    """

    data: np.ndarray
    times: np.ndarray
    t0: float
    vertices: tuple[np.ndarray, ...] | None = None


class SloretaEngine:
    """Applies a prepared sLORETA inverse operator to EEG windows.

    Parameters
    ----------
    inverse_result
        Prepared inverse operator (from ``model.prepare_inverse``).
    config
        Scientific configuration (method, regularization).

    Notes
    -----
    The inverse operator is derived **once** at construction with the exact
    arguments :func:`mne.minimum_norm.apply_inverse` would pass itself, and
    every window then runs with ``prepared=True``. MNE's default
    (``prepared=False``) re-runs that derivation for every estimate —
    rescaling the noise covariance, rebuilding the regularized inverse,
    projector and whitener, and for sLORETA recomputing ``noisenorm``
    through a Python loop over every candidate source. ``nave``, ``lambda2``
    and ``method`` never change between windows, so the derived operator is
    the same one; only the redundant work disappears.
    """

    def __init__(
        self,
        inverse_result: object,
        config: ScientificConfig | None = None,
    ) -> None:
        config = config or default_config()
        self._inverse_operator = inverse_result.inverse_operator  # type: ignore[attr-defined]
        self._info: mne.Info = inverse_result.info  # type: ignore[attr-defined]
        self._method = config.inverse_method
        self._lambda2 = config.lambda2
        #: ``nave`` for every window (see ``estimate_window``) — also the
        #: ``nave`` the operator is prepared with, so they cannot drift apart.
        self._nave = 1
        self._prepared = self._prepare_inverse()

    @property
    def ch_names(self) -> tuple[str, ...]:
        """Channel names (rows) expected by the engine."""
        return tuple(self._info["ch_names"])

    @property
    def method(self) -> str:
        """Inverse method name."""
        return self._method

    @property
    def prepared(self) -> bool:
        """True when the inverse operator was derived once for reuse.

        ``False`` means MNE prepares it on every window (per-window fallback).
        """
        return self._prepared

    def _prepare_inverse(self) -> bool:
        """Derive the inverse operator once instead of on every window.

        Returns True on success; any problem is logged and falls back to
        MNE's per-window preparation rather than failing a run.
        """
        try:
            prepared = prepare_inverse_operator(
                self._inverse_operator,
                nave=self._nave,
                lambda2=self._lambda2,
                method=self._method,
                # both defaults are what apply_inverse() passes itself:
                # method_params=None, copy="non-src"
                method_params=None,
                copy="non-src",
            )
        except Exception as exc:
            logger.warning(
                "Could not pre-prepare the inverse operator (%s); it will be "
                "prepared on every window instead.",
                exc,
            )
            return False
        if "colorer" not in prepared:
            logger.warning(
                "Prepared inverse operator has no 'colorer'; it will be "
                "prepared on every window instead."
            )
            return False
        self._inverse_operator = prepared
        return True

    def estimate_window(
        self,
        data: NDArray[np.floating],
        t0: float = 0.0,
    ) -> SourceWindow:
        """Estimate cortical source activity for one preprocessed window.

        Parameters
        ----------
        data
            EEG window, shape ``(n_channels, n_times)``, channels ordered
            as :attr:`ch_names`, sampled at the info sampling frequency.
        t0
            Timestamp of the first sample (for bookkeeping).

        Returns
        -------
        SourceWindow
            Orientation-collapsed sLORETA activity per cortical source.
        """
        data = np.asarray(data, dtype=float)
        expected = len(self._info["ch_names"])
        if data.ndim != 2 or data.shape[0] != expected:
            raise SloretaError(
                f"expected data shaped ({expected}, n_times), got {data.shape}."
            )
        if data.shape[1] < 2:
            raise SloretaError("window must contain at least 2 samples.")
        if not np.isfinite(data).all():
            raise SloretaError("EEG window contains non-finite values.")

        evoked = EvokedArray(data, self._info, tmin=0.0, nave=self._nave)
        if evoked.proj is False and len(evoked.info["projs"]) > 0:
            evoked.apply_proj()
        stc = self._apply(evoked)
        return SourceWindow(
            data=np.asarray(stc.data, dtype=float),
            times=np.asarray(stc.times, dtype=float),
            t0=float(t0),
            vertices=tuple(
                np.asarray(v, dtype=np.int64) for v in stc.vertices
            ),
        )

    def _apply(self, evoked: Evoked) -> mne.SourceEstimate:
        # MNE >= 1.11: pick_ori must be None, 'normal' or 'vector'.
        # With a loose-orientation (0.2) surface inverse, pick_ori=None
        # returns the standard scalar estimate per cortical source.
        try:
            stc = apply_inverse(
                evoked,
                self._inverse_operator,
                lambda2=self._lambda2,
                method=self._method,
                pick_ori=None,
                prepared=self._prepared,
            )
        except Exception as exc:
            raise SloretaError(f"sLORETA inverse application failed: {exc}") from exc
        return stc


def preprocess_window(
    data: NDArray[np.floating],
    sfreq: float,
    config: ScientificConfig | None = None,
) -> NDArray[np.floating]:
    """Bandpass-filter one EEG window (zero-phase, reflective padding).

    Notes
    -----
    Zero-phase filtering of a short window is appropriate for the V1
    engineering starting point (2 s windows); edge effects are mitigated by
    reflect-padding to 1 s on each side before filtering and trimming
    afterwards. A causal stateful filter may replace this after latency
    benchmarking (Phase 8).
    """
    config = config or default_config()
    data = np.asarray(data, dtype=float)
    if data.ndim != 2:
        raise SloretaError(f"expected 2-D data, got shape {data.shape}.")

    pad_samples = int(round(1.0 * sfreq))
    if pad_samples > 0 and data.shape[1] > 1:
        padded = np.pad(data, ((0, 0), (pad_samples, pad_samples)), mode="reflect")
    else:
        padded = data

    filtered = mne.filter.filter_data(
        padded,
        sfreq,
        l_freq=config.l_freq,
        h_freq=config.h_freq,
        method="fir",
        phase="zero",
        fir_design="firwin",
        verbose="error",
    )
    if pad_samples > 0 and data.shape[1] > 1:
        filtered = filtered[:, pad_samples:-pad_samples]
    return filtered


def bandpass_filter_epochs_or_raw(
    raw: mne.io.BaseRaw,
    config: ScientificConfig | None = None,
) -> mne.io.BaseRaw:
    """Offline helper: bandpass-filter an entire Raw (validation pipelines)."""
    config = config or default_config()
    raw = raw.copy().filter(
        l_freq=config.l_freq,
        h_freq=config.h_freq,
        fir_design="firwin",
        verbose="error",
    )
    return raw


def summarize_sources(source_window: SourceWindow) -> dict[str, float]:
    """Cheap summary statistics of one source window (for status/logging)."""
    data = source_window.data
    return {
        "max": float(np.max(data)),
        "mean": float(np.mean(data)),
        "argmax_source": float(np.argmax(np.max(data, axis=1))),
    }
