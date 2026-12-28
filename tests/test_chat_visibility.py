"""Which saved answers are hidden once predictions are off (core/chat_visibility.py)."""

import pytest

from core.chat_store import ChatStore
from core.chat_visibility import HIDDEN_ANSWER_TEXT, without_predictions


@pytest.mark.parametrize(
    ("steps", "sources", "hidden"),
    [
        ([], [{"table": "gold_predictions", "as_of": None}], True),
        ([], [{"table": "gold_stock_features, gold_prediction_guesses"}], True),
        ([{"tool": "get_stock", "source": "gold_stock_features,gold_predictions"}], [], True),
        ([{"tool": "get_predictions"}], [{"table": []}, "junk"], True),
        ([{"tool": "get_stock", "source": "gold_stock_features"}, None], [{"table": None}], False),
        ([], [], False),
    ],
)
def test_answers_that_used_predictions_and_later_ones_are_hidden(tmp_path, steps, sources, hidden):
    store = ChatStore(tmp_path / "chat.db")
    sid = store.create_session("alice", None).id
    store.add_message("alice", sid, role="assistant", text="before")
    store.add_message("alice", sid, role="assistant", text="guess", steps=steps, sources=sources)
    store.add_message("alice", sid, role="user", text="again")
    store.add_message("alice", sid, role="assistant", text="repeat", predictions=True)
    store.add_message("alice", sid, role="assistant", text="written while off", predictions=False)

    shown = [m.text for m in without_predictions(store.messages("alice", sid))]
    guess, repeat = (HIDDEN_ANSWER_TEXT,) * 2 if hidden else ("guess", "repeat")
    assert shown == ["before", guess, "again", repeat, "written while off"]
