"""Single-process FIFO run queue and per-session exclusivity lock."""

import asyncio
from collections import deque
from collections.abc import AsyncIterator, Callable, Coroutine
from typing import Literal

_TicketState = Literal["waiting", "admitted", "released"]


class Ticket:
    """Queue position handle returned by ``RunGate.try_join``."""

    def __init__(self, gate: "RunGate", state: _TicketState, owner: str | None = None) -> None:
        self._gate = gate
        self.owner = owner
        self._state: _TicketState = state

    async def wait(self) -> AsyncIterator[int]:
        """Yield ``ahead`` (waiting turns in front + 1) whenever it drops; return when admitted."""
        last_ahead: int | None = None
        while True:
            async with self._gate._cond:
                while True:
                    if self._state != "waiting":
                        return
                    ahead = self._gate._ahead_for(self)
                    if ahead is None:
                        return
                    if ahead != last_ahead:
                        last_ahead = ahead
                        break
                    self._gate._waiters += 1
                    try:
                        await self._gate._cond.wait()
                    finally:
                        self._gate._waiters -= 1
            # Yield outside _cond so the consumer never holds the gate lock across an await.
            yield last_ahead

    def release(self) -> None:
        """Release this ticket synchronously and idempotently, leaving the queue or freeing a slot."""
        self._gate._release_ticket(self)


class RunGate:
    """One ``asyncio.Condition`` over a FIFO waiting deque, plus exclusive per-session claims."""

    def __init__(self, max_concurrent: int, max_queue: int) -> None:
        if max_concurrent < 1:
            raise ValueError(f"max_concurrent must be at least 1, got {max_concurrent}")
        if max_queue < 0:
            raise ValueError(f"max_queue must be >= 0, got {max_queue}")
        self._max_concurrent = max_concurrent
        self._max_queue = max_queue
        self._cond = asyncio.Condition()
        self._active: set[Ticket] = set()
        self._waiting: deque[Ticket] = deque()
        self._sessions: set[str] = set()
        self._waiters = 0
        self._suggestion: asyncio.Task[list[str]] | None = None
        self._notify_task: asyncio.Task[None] | None = None

    @property
    def busy(self) -> bool:
        """Whether a turn is running or waiting."""
        return bool(self._active or self._waiting)

    async def suggest_if_idle(self, work: Callable[[], Coroutine[None, None, list[str]]]) -> list[str]:
        """Reserve no ticket. Only one background request, including its cache check, can run."""
        if self.busy or self._suggestion is not None:
            return []
        task = self._suggestion = asyncio.create_task(work())
        try:
            return await task
        except asyncio.CancelledError:
            if asyncio.current_task().cancelling():
                raise
            return []  # A real turn joined, including before work even started.
        finally:
            self._suggestion = None

    def claim_session(self, session_id: str) -> bool:
        """Claim exclusive execution rights for ``session_id``; return ``False`` if already busy."""
        if session_id in self._sessions:
            return False
        self._sessions.add(session_id)
        return True

    def release_session(self, session_id: str) -> None:
        """Release ``session_id`` idempotently."""
        self._sessions.discard(session_id)

    def is_waiting(self, owner: str) -> bool:
        """Whether a question of ``owner`` is in the queue and not yet being answered."""
        return any(ticket.owner == owner for ticket in self._waiting)

    def try_join(self, owner: str | None = None) -> Ticket | None:
        """Admit immediately if capacity allows, enqueue if space remains, or return ``None``."""
        if self._suggestion is not None and not self._suggestion.cancelling():
            self._suggestion.cancel()
        if not self._waiting and len(self._active) < self._max_concurrent:
            ticket = Ticket(self, "admitted", owner)
            self._active.add(ticket)
            return ticket
        if len(self._waiting) >= self._max_queue:
            return None
        ticket = Ticket(self, "waiting", owner)
        self._waiting.append(ticket)
        return ticket

    def _ahead_for(self, ticket: Ticket) -> int | None:
        for idx, queued in enumerate(self._waiting):
            if queued is ticket:
                return idx + 1
        return None

    def _release_ticket(self, ticket: Ticket) -> None:
        if ticket._state == "released":
            return
        if ticket._state == "waiting":
            ticket._state = "released"
            try:
                self._waiting.remove(ticket)
            except ValueError:
                pass
            self._wake_waiters()
            return

        # Promote the oldest waiter synchronously so later try_join() calls cannot jump the queue.
        ticket._state = "released"
        self._active.discard(ticket)
        while self._waiting and len(self._active) < self._max_concurrent:
            next_ticket = self._waiting.popleft()
            next_ticket._state = "admitted"
            self._active.add(next_ticket)
        self._wake_waiters()

    def _wake_waiters(self) -> None:
        if self._waiters <= 0:
            return
        if self._notify_task is not None and not self._notify_task.done():
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._notify_task = loop.create_task(self._notify_all())

    async def _notify_all(self) -> None:
        async with self._cond:
            self._cond.notify_all()
