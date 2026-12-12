"""Unit tests for quickstats.interface.root.RDataFrame."""
import array

import pytest

ROOT = pytest.importorskip("ROOT", reason="ROOT is not available in this environment")

from quickstats.interface.root import RDataFrame  # noqa: E402


def write_tree(path, treename, branch, values):
    """Write a tree with a single double branch holding ``values``."""
    file = ROOT.TFile(str(path), "RECREATE")
    tree = ROOT.TTree(treename, treename)
    value_buffer = array.array("d", [0.0])
    tree.Branch(branch, value_buffer, f"{branch}/D")
    for value in values:
        value_buffer[0] = value
        tree.Fill()
    file.Write()
    file.Close()


class TestFromFiles:

    def test_later_file_groups_are_added_as_friends(self, tmp_path):
        write_tree(tmp_path / "events.root", "events", "x", [1.0, 2.0])
        write_tree(tmp_path / "friend.root", "friend", "y", [3.0, 4.0])
        rdf = RDataFrame.from_files(
            [str(tmp_path / "events.root")],
            [f"{tmp_path / 'friend.root'}?#friend"],
            treename="events",
        )
        arrays = rdf.AsNumpy()
        assert sorted(arrays) == ["x", "y"]
        assert (arrays["x"].tolist(), arrays["y"].tolist()) == ([1.0, 2.0], [3.0, 4.0])
