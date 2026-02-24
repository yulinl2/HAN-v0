from __future__ import annotations
import copy
import random
from typing import List

from han.core.graph import AtomGraph


def clone_branch(graph: AtomGraph, node: str, suffix: str = "_clone") -> AtomGraph:
    """Clone all edges involving a node, creating a parallel branch."""
    new_graph = copy.deepcopy(graph)
    clone_name = node + suffix
    for u, v in list(new_graph.active_edges):
        if u == node:
            new_graph.add_edge(clone_name, v)
        if v == node:
            new_graph.add_edge(u, clone_name)
    return new_graph


def prune_node(graph: AtomGraph, node: str) -> AtomGraph:
    """Remove all edges involving a node."""
    new_graph = copy.deepcopy(graph)
    for edge in list(new_graph.active_edges):
        if edge[0] == node or edge[1] == node:
            new_graph.remove_edge(edge[0], edge[1])
    return new_graph


def fuse_nodes(graph: AtomGraph, node_a: str, node_b: str, fused_name: str) -> AtomGraph:
    """Merge two nodes into one, redirecting all edges."""
    new_graph = copy.deepcopy(graph)
    new_edges = []
    for u, v in list(new_graph.active_edges):
        u2 = fused_name if u in (node_a, node_b) else u
        v2 = fused_name if v in (node_a, node_b) else v
        if u2 != v2:
            new_edges.append((u2, v2))
        new_graph.remove_edge(u, v)
    for u, v in set(new_edges):
        new_graph.add_edge(u, v)
    return new_graph
