"""Tests for han.policies.scheduler."""
import pytest
from han.policies.scheduler import SchedulerPolicy
from han.core.graph import AtomGraph
from han.core.messages import make_message


@pytest.fixture
def scheduler():
    return SchedulerPolicy(early_stop_threshold=1.0, max_steps=14)


@pytest.fixture
def graph():
    return AtomGraph()


def test_empty_inbox_stops(scheduler, graph):
    inbox = {"Planner": [], "Coder": []}
    node, stop = scheduler(graph, inbox, step=1)
    assert stop is True
    assert node is None


def test_selects_node_with_messages(scheduler, graph):
    msg = make_message("A", "Planner", "plan", "test")
    inbox = {"Planner": [msg], "Coder": []}
    node, stop = scheduler(graph, inbox, step=1)
    assert node == "Planner"
    assert stop is False


def test_role_priority(scheduler, graph):
    msg = make_message("A", "Planner", "plan", "p")
    msg2 = make_message("A", "Coder", "code", "c")
    inbox = {"Planner": [msg], "Coder": [msg2]}
    node, stop = scheduler(graph, inbox, step=1)
    # Planner has lower index in ROLE_PRIORITY than Coder
    assert node == "Planner"


def test_budget_exhausted_stops(scheduler, graph):
    msg = make_message("A", "Planner", "plan", "p")
    inbox = {"Planner": [msg]}
    node, stop = scheduler(graph, inbox, step=14)
    assert stop is True
