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
