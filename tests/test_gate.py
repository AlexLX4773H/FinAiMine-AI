import asyncio

import pytest

from agent.gate import RunGate, Ticket


def test_claim_session_is_exclusive():
    gate = RunGate(max_concurrent=1, max_queue=8)

    assert gate.claim_session("s1") is True
    assert gate.claim_session("s1") is False
    assert gate.claim_session("s2") is True

    gate.release_session("s1")
    gate.release_session("s1")  # idempotent
    assert gate.claim_session("s1") is True
    assert gate.claim_session("s2") is False


def test_gate_admits_in_order_and_reports_ahead():
    async def run() -> None:
        gate = RunGate(max_concurrent=1, max_queue=8)
        t1 = gate.try_join()
        t2 = gate.try_join()
        t3 = gate.try_join()
        assert isinstance(t1, Ticket)
        assert isinstance(t2, Ticket)
        assert isinstance(t3, Ticket)

        # First ticket is admitted immediately without yielding any queued ahead count.
        t1_ahead = [a async for a in t1.wait()]
        assert t1_ahead == []

        seen_order: list[str] = []
        t2_ahead: list[int] = []
        t3_ahead: list[int] = []
        t2_queued = asyncio.Event()
        t3_queued = asyncio.Event()

        async def wait_t2() -> None:
            async for a in t2.wait():
                t2_ahead.append(a)
                t2_queued.set()
            seen_order.append("t2")

        async def wait_t3() -> None:
            async for a in t3.wait():
                t3_ahead.append(a)
                t3_queued.set()
            seen_order.append("t3")

        task2 = asyncio.create_task(wait_t2())
        await t2_queued.wait()
        task3 = asyncio.create_task(wait_t3())
        await t3_queued.wait()

        assert t2_ahead == [1]
        assert t3_ahead == [2]

        # Releasing t1 admits t2 and drops t3's ahead from 2 to 1.
        t1.release()
        await task2
        # Give task3 a turn on the loop to receive its updated ahead=1 before t2 releases.
        await asyncio.sleep(0)
        assert seen_order == ["t2"]
        assert t3_ahead == [2, 1]

        t2.release()
        await task3
        assert seen_order == ["t2", "t3"]
        assert t3_ahead == [2, 1]

        t3.release()
        t3.release()  # idempotent

    asyncio.run(run())


def test_gate_refuses_beyond_max_queue():
    gate = RunGate(max_concurrent=1, max_queue=8)
    held: list[Ticket] = []

    for _ in range(9):  # 1 running + 8 waiting
        ticket = gate.try_join()
        assert ticket is not None
        held.append(ticket)

    assert gate.try_join() is None

    # Releasing the running ticket promotes the first waiter, freeing 1 queue slot.
    held[0].release()
    replacement = gate.try_join()
    assert replacement is not None
    assert gate.try_join() is None

    for ticket in held[1:] + [replacement]:
        ticket.release()

    # Zero-queue gate admits max_concurrent and rejects everything while busy.
    zero_gate = RunGate(max_concurrent=1, max_queue=0)
    first = zero_gate.try_join()
    assert first is not None
    assert zero_gate.try_join() is None
    first.release()
    second = zero_gate.try_join()
    assert second is not None
    second.release()


def test_ticket_release_while_waiting_leaves_the_queue():
    async def run() -> None:
        gate = RunGate(max_concurrent=1, max_queue=2)
        t1 = gate.try_join()
        t2 = gate.try_join()
        t3 = gate.try_join()
        assert t1 is not None and t2 is not None and t3 is not None
        assert gate.try_join() is None

        t2_ahead: list[int] = []
        t3_ahead: list[int] = []
        t2_queued = asyncio.Event()
        t3_queued = asyncio.Event()

        async def wait_t2() -> None:
            async for a in t2.wait():
                t2_ahead.append(a)
                t2_queued.set()

        async def wait_t3() -> None:
            async for a in t3.wait():
                t3_ahead.append(a)
                t3_queued.set()

        task2 = asyncio.create_task(wait_t2())
        await t2_queued.wait()
        task3 = asyncio.create_task(wait_t3())
        await t3_queued.wait()
        assert t3_ahead == [2]

        # t2 leaves the queue while still waiting: t3 moves from ahead=2 to ahead=1 and a queue slot opens.
        t2.release()
        await task2
        await asyncio.sleep(0)
        assert t3_ahead == [2, 1]

        t4 = gate.try_join()
        assert t4 is not None

        t1.release()
        await task3
        assert t3_ahead == [2, 1]

        t3.release()
        t4_ahead = [a async for a in t4.wait()]
        assert t4_ahead == []
        t4.release()

    asyncio.run(run())


def test_gate_rejects_invalid_limits():
    with pytest.raises(ValueError):
        RunGate(max_concurrent=0, max_queue=1)
    with pytest.raises(ValueError):
        RunGate(max_concurrent=1, max_queue=-1)


def test_is_waiting_is_about_the_owners_place_in_the_queue_only():
    gate = RunGate(max_concurrent=1, max_queue=3)
    running = gate.try_join("alice")
    assert not gate.is_waiting("alice")  # her question is being answered, not waiting
    queued = gate.try_join("alice")
    gate.try_join()
    assert gate.is_waiting("alice") and not gate.is_waiting("bob")
    assert running is not None and queued is not None
    running.release()
    assert not gate.is_waiting("alice")
    queued.release()
