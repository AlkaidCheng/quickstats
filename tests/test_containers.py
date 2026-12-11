"""Unit tests for core.containers module."""

import pytest

from quickstats.core.containers import ManagedList
from quickstats.core.datatypes import Owned


class Node(Owned):
    def __init__(self, name):
        super().__init__()
        self.name = name


class Graph:
    pass


def reject(name):
    """Return an on_add callback that rejects the node called ``name``."""

    def on_add(node):
        if node.name == name:
            raise RuntimeError(f"rejected {name}")

    return on_add


@pytest.mark.parametrize("index", [0, 1, 2, -1, -5, 100])
def test_rejected_insert_leaves_the_list_unchanged(index):
    owner = Graph()
    a, b, x = Node("a"), Node("b"), Node("x")
    nodes = ManagedList([a, b], owner=owner, on_add=reject("x"))
    with pytest.raises(RuntimeError, match="rejected x"):
        nodes.insert(index, x)
    assert list(nodes) == [a, b]
    assert a.owner is owner and b.owner is owner
    assert x.owner is None


def test_slice_deletion_unlinks_the_removed_items():
    owner = Graph()
    a, b, c = Node("a"), Node("b"), Node("c")
    removed = []
    nodes = ManagedList([a, b, c], owner=owner, on_remove=removed.append)
    del nodes[0:2]
    assert list(nodes) == [c]
    assert removed == [a, b]
    assert a.owner is None and b.owner is None
    assert c.owner is owner


@pytest.mark.parametrize("value", [[Node("d")], Node("d")])
def test_slice_assignment_is_rejected_before_any_change(value):
    owner = Graph()
    a, b = Node("a"), Node("b")
    removed = []
    nodes = ManagedList([a, b], owner=owner, on_remove=removed.append)
    with pytest.raises(TypeError, match="slice assignment"):
        nodes[0:1] = value
    assert list(nodes) == [a, b]
    assert removed == []
    assert a.owner is owner
