"""Bind registry attempts to the flushed assistant request, never to the agent's next turn."""

from collections.abc import Mapping
from contextlib import contextmanager
from threading import Lock
from uuid import uuid4

from agent import turn_tool_tally
from agent.agent_init_session import agent_interface
from session_rules.turns import TOOL_CALL_UIDS, coalesce_tool_call_id, message_uid_or_none
from tools.context import CallIds, ToolNotStarted, before_tool_handler, is_interrupted

_INPROC_GUARD_LOCK = Lock()
_MAX_TRACKED_ATTEMPT_KEYS = 4096
_CLAIM_CLAIMED = "claimed"
_CLAIM_PERSIST_FAILED = "persist_failed"


class _DuplicateToolAttempt(RuntimeError):
    """Raised internally when a call already has a durable or in-process dispatch claim."""


def _agent_attempt_keys(agent) -> dict:
    """Per-agent ordered map of claimed tool-call keys to state (bounded; ignores mock auto-attrs)."""
    try:
        raw = vars(agent).get("_dispatched_tool_attempt_keys")
    except TypeError:
        return {}
    if isinstance(raw, dict):
        return raw
    keys: dict = {}
    try:
        agent._dispatched_tool_attempt_keys = keys
    except (AttributeError, TypeError):
        return {}
    return keys


def bind_attempt_recorder(dispatch):
    """Carry this request's recorder into ``dispatch`` wherever middleware runs it: a continuation resumed on
    a worker thread starts with an empty context, and a handler must not start there unrecorded."""
    record = before_tool_handler.get()
    if record is None:
        return dispatch

    def bound(*args, **kwargs):
        token = before_tool_handler.set(record)
        try:
            return dispatch(*args, **kwargs)
        finally:
            before_tool_handler.reset(token)

    return bound


@contextmanager
def record_tool_attempts(agent, request):
    lease = getattr(agent, "_active_session_turn_lease_holder", None)
    store = agent_interface(agent) if lease and not getattr(agent, "_persist_disabled", False) else None
    session_id = getattr(agent, "session_id", None)
    message_uid = message_uid_or_none(request)
    call_ids = {coalesce_tool_call_id(tc) for tc in request.get("tool_calls") or ()}
    calls = dict(request.get(TOOL_CALL_UIDS) or {})
    # Captured now: a timed-out worker refused after the turn ended must not book into the next turn.
    tally = getattr(agent, "_turn_tool_tally", None)
    has_message_uid = isinstance(message_uid, str) and bool(message_uid)
    lock = Lock()
    # Requests without message_uid are tracked only for this invocation (never keyed by id(request)
    # on the agent, because CPython recycles dict addresses across sequential turns).
    local_claims: dict[str, str] = {}
    closed = False
    failure = None

    def check_active() -> None:
        with lock:
            if closed or failure is not None:
                raise ToolNotStarted("Tool not started: request no longer active")
        if getattr(agent, "_interrupt_requested", False) or is_interrupted():
            raise ToolNotStarted("Tool not started: interrupted")

    def attempt_key(call_id: str) -> tuple:
        uid = calls.get(call_id)
        if isinstance(uid, str) and uid:
            return (session_id or "", message_uid, uid)
        return (session_id or "", message_uid, call_id)

    def _raise_for_existing_claim(state: str) -> None:
        if state == _CLAIM_PERSIST_FAILED:
            raise ToolNotStarted("Tool not started: could not record dispatch (previous attempt failed to persist)")
        raise ToolNotStarted("Tool not started: duplicate dispatch blocked for already-attempted call")

    def claim_once(call_id: str):
        if not has_message_uid:
            with lock:
                state = local_claims.get(call_id)
                if state is not None:
                    _raise_for_existing_claim(state)
                local_claims[call_id] = _CLAIM_CLAIMED
            return None
        key = attempt_key(call_id)
        with _INPROC_GUARD_LOCK:
            keys = _agent_attempt_keys(agent)
            state = keys.get(key)
            if state is not None:
                _raise_for_existing_claim(state)
            keys[key] = _CLAIM_CLAIMED
            while len(keys) > _MAX_TRACKED_ATTEMPT_KEYS:
                keys.pop(next(iter(keys)))
        return key

    def mark_persist_failed(call_id: str, key) -> None:
        if key is None:
            with lock:
                local_claims[call_id] = _CLAIM_PERSIST_FAILED
            return
        with _INPROC_GUARD_LOCK:
            keys = _agent_attempt_keys(agent)
            if key in keys:
                keys[key] = _CLAIM_PERSIST_FAILED

    def write(call_id: str) -> None:
        nonlocal failure
        check_active()
        key = claim_once(call_id)
        if store is None:
            return
        try:
            uid = calls.get(call_id)
            counts_fn = getattr(store.messages, "tool_attempt_counts", None)
            if has_message_uid and isinstance(uid, str) and callable(counts_fn):
                existing = counts_fn(session_id, message_uid)
                if isinstance(existing, Mapping) and existing.get(uid, 0) > 0:
                    raise _DuplicateToolAttempt("Tool not started: call already recorded as dispatched")
            if not (has_message_uid and isinstance(uid, str) and store.messages.record_tool_attempt(
                session_id, message_uid=message_uid, call_id=call_id, call_uid=uid,
                attempt_uid=uuid4().hex, turn_lease_holder=lease,
            )):
                raise RuntimeError("Tool request no longer matches the transcript")
        except _DuplicateToolAttempt as exc:
            # Duplicate-dispatch refusal is intentional idempotency, not a persistence failure.
            raise ToolNotStarted(str(exc)) from exc
        except Exception as exc:
            mark_persist_failed(call_id, key)
            from storage_errors import classify_persistence_error
            # Stop later segments now, but never publish a timed-out worker's error to a new turn.
            with lock:
                if not closed and failure is None:
                    failure = classify_persistence_error(exc)
                    agent._last_persistence_error_cause = failure
                    agent._incremental_persistence_failed = True
            raise ToolNotStarted("Tool not started: could not record dispatch") from exc
        check_active()

    def record(ids: CallIds) -> None:
        call_id = ids.tool_call_id
        if ids.session_id != session_id or not isinstance(call_id, str) or not call_id or call_id not in call_ids:
            return
        try:
            write(call_id)
        except ToolNotStarted:
            # Proof this handler never ran, so the turn-end warning only counts calls that may have.
            turn_tool_tally.count_not_started(tally)
            raise

    token = before_tool_handler.set(record)
    try:
        yield
    finally:
        with lock:
            closed = True
            if failure is not None:
                agent._last_persistence_error_cause = failure
        before_tool_handler.reset(token)
