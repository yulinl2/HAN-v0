"""Tests for han.core.messages."""
import pytest
from han.core.messages import Message, INTENTS, make_message


def test_make_message_defaults():
    msg = make_message("A", "B", "plan", "hello world")
    assert msg.from_node == "A"
    assert msg.to_node == "B"
    assert msg.intent == "plan"
    assert msg.summary == "hello world"
    assert msg.certainty == 1.0
    assert msg.novelty_est == 1.0
    assert msg.cost_est == 0
    assert msg.evidence == []
    assert msg.diff_hint is None
    assert msg.episode_id == ""
    assert msg.step == 0
    assert msg.parents == []
    assert len(msg.id) == 8


def test_make_message_with_kwargs():
    msg = make_message("P", "C", "code", "def f(): pass", certainty=0.9, step=3)
    assert msg.certainty == 0.9
    assert msg.step == 3


def test_message_ids_are_unique():
    m1 = make_message("A", "B", "plan", "x")
    m2 = make_message("A", "B", "plan", "x")
    assert m1.id != m2.id


def test_intents_list():
    assert "plan" in INTENTS
    assert "code" in INTENTS
    assert "critique" in INTENTS
    assert "bootstrap" in INTENTS
