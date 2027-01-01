import threading

import pytest

from core.state_store import StateStore, VersionConflict


@pytest.fixture
def state_path(tmp_path):
    return tmp_path / "state" / "user_state.db"


# ---- the store -------------------------------------------------------------------------


def test_stale_put_on_a_second_store_raises_with_the_stored_value(state_path):
    state_path.parent.mkdir(parents=True)
    first, second = StateStore(state_path), StateStore(state_path)
    assert first.put("alice", "watchlist", ["RELIANCE"], 0) == 1
    with pytest.raises(VersionConflict) as exc:
        second.put("alice", "watchlist", ["TCS"], 0)
    assert exc.value.value == ["RELIANCE"]
    assert exc.value.version == 1
    assert second.get("alice", "watchlist") == (["RELIANCE"], 1)
    assert second.put("alice", "watchlist", ["TCS"], 1) == 2


def test_concurrent_first_puts_have_exactly_one_winner(state_path):
    state_path.parent.mkdir(parents=True)
    threads = 8
    stores = [StateStore(state_path) for _ in range(threads)]
    barrier = threading.Barrier(threads)
    outcomes: list[object] = [None] * threads

    def worker(i: int) -> None:
        barrier.wait()
        try:
            outcomes[i] = stores[i].put("alice", "watchlist", [f"T{i}"], 0)
        except VersionConflict as conflict:
            outcomes[i] = conflict
        except BaseException as exc:  # a lock timeout or the like must fail the test, not vanish in a thread
            outcomes[i] = exc

    workers = [threading.Thread(target=worker, args=(i,)) for i in range(threads)]
    for t in workers:
        t.start()
    for t in workers:
        t.join()

    wins = [o for o in outcomes if o == 1]
    conflicts = [o for o in outcomes if isinstance(o, VersionConflict)]
    assert len(wins) == 1 and len(conflicts) == threads - 1
    winner = outcomes.index(1)
    assert stores[0].get("alice", "watchlist") == ([f"T{winner}"], 1)
    assert all(c.version == 1 and c.value == [f"T{winner}"] for c in conflicts)


def test_store_get_absent_and_stored_null(state_path):
    state_path.parent.mkdir(parents=True)
    store = StateStore(state_path)
    assert store.get("alice", "prefs") == (None, 0)
    assert store.put("alice", "prefs", None, 0) == 1
    assert store.get("alice", "prefs") == (None, 1)


def test_store_first_put_must_send_version_0(state_path):
    state_path.parent.mkdir(parents=True)
    store = StateStore(state_path)
    with pytest.raises(VersionConflict) as exc:
        store.put("alice", "prefs", {"a": 1}, 3)
    assert exc.value.value is None
    assert exc.value.version == 0
