"""Phase 10: explicit GUI application state machine (pure logic, no Qt).

The MainWindow orchestrates existing components; this module decides which
state transitions are legal so scattered booleans never leak into the GUI.

States (master spec sections 3 + 14, union)::

    DISCONNECTED → CONNECTING → ANALYZING_DEVICE → PREPARING → READY
        → RUNNING → STOPPING → READY          (start/stop cycle)
    DISCONNECTED ↔ DISCOVERING                (stream refresh)
    any active state → ERROR → DISCONNECTED   (failure + reset)

Rules enforced here (not by the widgets):
* START is only legal from READY (no start when disconnected/running,
  no duplicate START).
* DISCONNECT is only legal from READY — never while workers are active
  (CONNECTING/ANALYZING_DEVICE/PREPARING) and never while RUNNING
  (STOP first).
* Only ERROR can be left towards DISCONNECTED apart from READY.
"""

from __future__ import annotations

from enum import Enum
from typing import Callable


class AppState(str, Enum):
    """Application states of the Phase 10 GUI (explicit, not booleans)."""

    DISCONNECTED = "disconnected"
    DISCOVERING = "discovering"
    CONNECTING = "connecting"
    ANALYZING_DEVICE = "analyzing_device"
    PREPARING = "preparing"
    READY = "ready"
    RUNNING = "running"
    STOPPING = "stopping"
    ERROR = "error"


class InvalidTransition(RuntimeError):
    """Raised when a widget/orchestrator requests an illegal transition."""


#: Allowed target states per source state (single source of truth).
TRANSITIONS: dict[AppState, frozenset[AppState]] = {
    AppState.DISCONNECTED: frozenset(
        {AppState.DISCOVERING, AppState.CONNECTING, AppState.ERROR}
    ),
    AppState.DISCOVERING: frozenset(
        {AppState.DISCONNECTED, AppState.CONNECTING, AppState.ERROR}
    ),
    AppState.CONNECTING: frozenset(
        {AppState.ANALYZING_DEVICE, AppState.ERROR}
    ),
    AppState.ANALYZING_DEVICE: frozenset(
        {AppState.PREPARING, AppState.ERROR}
    ),
    AppState.PREPARING: frozenset(
        {AppState.READY, AppState.ERROR}
    ),
    AppState.READY: frozenset(
        {AppState.RUNNING, AppState.DISCONNECTED, AppState.ERROR}
    ),
    AppState.RUNNING: frozenset({AppState.STOPPING, AppState.ERROR}),
    AppState.STOPPING: frozenset({AppState.READY, AppState.ERROR}),
    AppState.ERROR: frozenset({AppState.DISCONNECTED}),
}


class StateMachine:
    """Synchronous state machine with an optional transition observer.

    Parameters
    ----------
    initial
        Starting state (default ``DISCONNECTED``).
    on_transition
        Observer invoked as ``on_transition(old, new)`` *after* every
        accepted transition. Exceptions from the observer are not
        swallowed — the transition already happened.
    """

    def __init__(
        self,
        initial: AppState = AppState.DISCONNECTED,
        on_transition: Callable[[AppState, AppState], None] | None = None,
    ) -> None:
        self._state = initial
        self._on_transition = on_transition
        self._history: list[AppState] = [initial]

    @property
    def state(self) -> AppState:
        return self._state

    @property
    def history(self) -> tuple[AppState, ...]:
        return tuple(self._history)

    def can(self, target: AppState) -> bool:
        """True when ``target`` is reachable from the current state."""
        if target == self._state:
            return True
        return target in TRANSITIONS.get(self._state, frozenset())

    def go(self, target: AppState) -> AppState:
        """Transition to ``target`` or raise :class:`InvalidTransition`."""
        if target == self._state:
            return self._state
        allowed = TRANSITIONS.get(self._state, frozenset())
        if target not in allowed:
            raise InvalidTransition(
                f"illegal transition {self._state.value} -> {target.value} "
                f"(allowed from here: {sorted(s.value for s in allowed)})"
            )
        old = self._state
        self._state = target
        self._history.append(target)
        if self._on_transition is not None:
            self._on_transition(old, target)
        return self._state

    # -- convenience predicates (used by the MainWindow) -------------------

    @property
    def is_connected_session(self) -> bool:
        """True while a stream session exists (model ready or using it)."""
        return self._state in (
            AppState.READY,
            AppState.RUNNING,
            AppState.STOPPING,
        )

    @property
    def can_start(self) -> bool:
        return self._state is AppState.READY

    @property
    def can_stop(self) -> bool:
        return self._state is AppState.RUNNING

    @property
    def can_disconnect(self) -> bool:
        return self._state is AppState.READY
