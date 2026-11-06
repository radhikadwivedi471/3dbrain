"""Phase 10 unit tests: the explicit GUI state machine (pure logic, no Qt).

Covers the transition table of ``brain_sloreta.gui.state``: legal walks,
illegal START/duplicate START/DISCONNECT-while-busy, STOP cycles,
ERROR from any active state, the ERROR reset, observer ordering and
predicates used by the MainWindow.
"""

from __future__ import annotations

import pytest

from brain_sloreta.gui.state import (
    TRANSITIONS,
    AppState,
    InvalidTransition,
    StateMachine,
)


class TestInitialState:
    def test_starts_disconnected_with_history(self):
        m = StateMachine()
        assert m.state is AppState.DISCONNECTED
        assert m.history == (AppState.DISCONNECTED,)

    def test_table_covers_every_state(self):
        assert set(TRANSITIONS) == set(AppState)

    def test_no_transition_targets_unknown_states(self):
        for source, targets in TRANSITIONS.items():
            assert targets <= set(AppState), f"dangling target from {source}"


class TestHappyPath:
    def test_full_session_walk(self):
        m = StateMachine()
        walk = [
            AppState.DISCOVERING,
            AppState.DISCONNECTED,
            AppState.CONNECTING,
            AppState.ANALYZING_DEVICE,
            AppState.PREPARING,
            AppState.READY,
            AppState.RUNNING,
            AppState.STOPPING,
            AppState.READY,
            AppState.DISCONNECTED,
        ]
        for target in walk:
            assert m.can(target), f"expected legal: {m.state} -> {target}"
            m.go(target)
        assert m.state is AppState.DISCONNECTED
        assert m.history == (AppState.DISCONNECTED, *walk)

    def test_discover_walk(self):
        m = StateMachine()
        m.go(AppState.DISCOVERING)
        assert m.state is AppState.DISCOVERING
        m.go(AppState.DISCONNECTED)
        assert m.state is AppState.DISCONNECTED


class TestIllegalTransitions:
    def test_start_from_disconnected_rejected(self):
        m = StateMachine()
        assert not m.can_start
        assert not m.can(AppState.RUNNING)
        with pytest.raises(InvalidTransition):
            m.go(AppState.RUNNING)
        assert m.state is AppState.DISCONNECTED

    def test_duplicate_start_is_noop(self):
        m = StateMachine()
        m.go(AppState.CONNECTING)
        m.go(AppState.ANALYZING_DEVICE)
        m.go(AppState.PREPARING)
        m.go(AppState.READY)
        m.go(AppState.RUNNING)
        assert m.can_start is False
        assert m.go(AppState.RUNNING) is AppState.RUNNING  # idempotent
        assert not m.can(AppState.CONNECTING)
        with pytest.raises(InvalidTransition):
            m.go(AppState.CONNECTING)
        assert m.state is AppState.RUNNING

    def test_disconnect_while_running_rejected(self):
        m = StateMachine()
        for s in (
            AppState.CONNECTING,
            AppState.ANALYZING_DEVICE,
            AppState.PREPARING,
            AppState.READY,
            AppState.RUNNING,
        ):
            m.go(s)
        assert m.can_disconnect is False
        assert not m.can(AppState.DISCONNECTED)
        with pytest.raises(InvalidTransition):
            m.go(AppState.DISCONNECTED)
        assert m.state is AppState.RUNNING

    def test_disconnect_while_worker_busy_rejected(self):
        m = StateMachine()
        m.go(AppState.CONNECTING)
        assert m.can_disconnect is False
        with pytest.raises(InvalidTransition):
            m.go(AppState.DISCONNECTED)
        assert m.state is AppState.CONNECTING

    def test_stop_before_start_rejected(self):
        m = StateMachine()
        assert not m.can_stop
        with pytest.raises(InvalidTransition):
            m.go(AppState.STOPPING)

    def test_no_backward_from_ready_to_preparing(self):
        m = StateMachine()
        m.go(AppState.CONNECTING)
        m.go(AppState.ANALYZING_DEVICE)
        m.go(AppState.PREPARING)
        m.go(AppState.READY)
        assert not m.can(AppState.PREPARING)
        with pytest.raises(InvalidTransition):
            m.go(AppState.PREPARING)


class TestStartStopCycle:
    def test_ready_running_ready_repeat(self):
        m = StateMachine()
        m.go(AppState.CONNECTING)
        m.go(AppState.ANALYZING_DEVICE)
        m.go(AppState.PREPARING)
        m.go(AppState.READY)
        for _ in range(2):
            assert m.can_start
            m.go(AppState.RUNNING)
            assert m.can_stop and not m.can_start
            m.go(AppState.STOPPING)
            m.go(AppState.READY)
        assert m.state is AppState.READY
        assert m.can_disconnect


class TestErrorPaths:
    @pytest.mark.parametrize("state", sorted(AppState, key=lambda s: s.value))
    def test_error_from_every_state(self, state):
        m = StateMachine(state)
        if state is AppState.ERROR:
            # ERROR may only leave towards DISCONNECTED
            assert m.can(AppState.DISCONNECTED)
            assert not m.can(AppState.DISCOVERING)
            assert not m.can(AppState.RUNNING)
            return
        assert m.can(AppState.ERROR)
        m.go(AppState.ERROR)
        assert m.state is AppState.ERROR

    def test_error_reset_only_to_disconnected(self):
        m = StateMachine(AppState.ERROR)
        assert not m.can(AppState.DISCOVERING)
        assert not m.can(AppState.CONNECTING)
        assert not m.can(AppState.READY)
        m.go(AppState.DISCONNECTED)
        assert m.state is AppState.DISCONNECTED

    def test_error_from_ready_stops_start_stop(self):
        m = StateMachine(AppState.ERROR)
        assert not m.can_start and not m.can_stop and not m.can_disconnect


class TestPredicates:
    def test_connected_session_only_ready_running_stopping(self):
        m = StateMachine()
        assert not m.is_connected_session
        for s in (AppState.READY, AppState.RUNNING, AppState.STOPPING):
            m._state = s  # noqa: SLF001 - direct state setup for predicate
            assert m.is_connected_session
        for s in (
            AppState.DISCONNECTED,
            AppState.DISCOVERING,
            AppState.CONNECTING,
            AppState.ANALYZING_DEVICE,
            AppState.PREPARING,
            AppState.ERROR,
        ):
            m._state = s  # noqa: SLF001
            assert not m.is_connected_session

    def test_start_stop_disconnect_predicates(self):
        m = StateMachine(AppState.READY)
        assert m.can_start and m.can_disconnect and not m.can_stop
        m.go(AppState.RUNNING)
        assert not m.can_start and m.can_stop and not m.can_disconnect
        m.go(AppState.STOPPING)
        m.go(AppState.READY)
        assert m.can_start and m.can_disconnect


class TestObserver:
    def test_observer_receives_ordered_pairs(self):
        seen: list[tuple[AppState, AppState]] = []
        m = StateMachine(on_transition=lambda old, new: seen.append((old, new)))
        m.go(AppState.DISCOVERING)
        m.go(AppState.DISCONNECTED)
        m.go(AppState.CONNECTING)
        assert seen == [
            (AppState.DISCONNECTED, AppState.DISCOVERING),
            (AppState.DISCOVERING, AppState.DISCONNECTED),
            (AppState.DISCONNECTED, AppState.CONNECTING),
        ]

    def test_noop_transition_does_not_notify(self):
        seen: list[tuple[AppState, AppState]] = []
        m = StateMachine(on_transition=lambda old, new: seen.append((old, new)))
        m.go(AppState.DISCONNECTED)  # same state
        assert seen == []

    def test_history_records_every_accepted_transition(self):
        m = StateMachine()
        m.go(AppState.DISCOVERING)
        m.go(AppState.DISCONNECTED)
        assert m.history == (
            AppState.DISCONNECTED,
            AppState.DISCOVERING,
            AppState.DISCONNECTED,
        )
