"""Tests for han.core.graph."""
import pytest
from han.core.graph import AtomGraph, DEFAULT_EDGES


def test_default_graph():
    g = AtomGraph()
    assert len(g.active_edges) == len(DEFAULT_EDGES)
    assert "Planner" in g.nodes
    assert "Coder" in g.nodes


def test_successors():
    g = AtomGraph()
    assert "Coder" in g.successors("Planner")
    assert "Critic" in g.successors("Planner")


def test_predecessors():
    g = AtomGraph()
    assert "Planner" in g.predecessors("Coder")


def test_add_edge():
    g = AtomGraph()
    initial = len(g.active_edges)
    g.add_edge("Coder", "Planner")
    assert len(g.active_edges) == initial + 1
    assert ("Coder", "Planner") in g.active_edges


def test_add_edge_no_duplicate():
    g = AtomGraph()
    initial = len(g.active_edges)
    g.add_edge("Planner", "Coder")  # already exists
    assert len(g.active_edges) == initial


def test_remove_edge():
    g = AtomGraph()
    g.remove_edge("Planner", "Coder")
    assert ("Planner", "Coder") not in g.active_edges


def test_remove_nonexistent_edge():
    g = AtomGraph()
    # Should not raise
    g.remove_edge("X", "Y")


def test_to_dict():
    g = AtomGraph()
    d = g.to_dict()
    assert "nodes" in d
    assert "candidate_edges" in d
    assert "active_edges" in d
