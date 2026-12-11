"""Unit tests for core.virtual_trees module."""

import pytest

from quickstats.core.virtual_trees import TVirtualTree


@pytest.mark.parametrize("existing", [[], ["first"]])
def test_merge_appends_the_other_tree_nodes(existing):
    """merge appends the other tree's top-level nodes to the current node,
    also when the current node has no children yet."""
    subtree = TVirtualTree()
    subtree.add_child("included")
    tree = TVirtualTree()
    for name in existing:
        tree.add_child(name)

    tree.merge(subtree)

    children = tree.root_node.children
    assert [child.name for child in children] == existing + ["included"]
    assert children[-1].parent is tree.root_node
    assert children[-1].level == 1
