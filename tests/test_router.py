"""Tests for han.policies.router."""
import pytest
from han.policies.router import RouterPolicy
from han.core.graph import AtomGraph, DEFAULT_EDGES
from han.atoms.base import AtomOutput


@pytest.fixture
def router():
    return RouterPolicy(candidate_edges=DEFAULT_EDGES, alpha=0.2)


@pytest.fixture
def graph():
    return AtomGraph()


def test_select_edges_returns_list(router):
    state = {"last_node": "Planner"}
    edges = router.select_edges(state, max_fanout=2)
    assert isinstance(edges, list)
    assert len(edges) <= 2


def test_select_edges_from_planner(router):
    state = {"last_node": "Planner"}
    edges = router.select_edges(state, max_fanout=2)
    # All selected edges should originate from Planner
    for u, v in edges:
        assert u == "Planner"


def test_router_callable(router, graph):
    output = AtomOutput(from_node="Planner", summary="a plan", intent="plan")
    targets = router(graph, output)
    assert isinstance(targets, list)
    # All targets should be valid successors of Planner in the graph
    valid = set(graph.successors("Planner"))
    for t in targets:
        assert t in valid


def test_update_increases_counts(router):
    router.update([("Planner", "Coder")], reward=1.0)
    idx = DEFAULT_EDGES.index(("Planner", "Coder"))
    assert router._counts[idx] == 1
    assert router._rewards[idx] == 1.0


def test_ucb_score_unvisited(router):
    score = router.ucb_score(0, total_steps=5)
    assert score == float("inf")
