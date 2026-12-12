"""Unit tests for quickstats.interface.root.TFile."""
import array

import pytest

ROOT = pytest.importorskip("ROOT", reason="ROOT is not available in this environment")

from quickstats.interface.root import TFile  # noqa: E402


def write_tree(path, treename, values):
    """Write a tree with a single ``x`` branch holding ``values``."""
    file = ROOT.TFile(str(path), "RECREATE")
    tree = ROOT.TTree(treename, treename)
    x = array.array("d", [0.0])
    tree.Branch("x", x, "x/D")
    for value in values:
        x[0] = value
        tree.Fill()
    file.Write()
    file.Close()


class TestGetTreeCompressionSummary:

    def test_without_a_tree_name_the_main_tree_is_summarized(self, tmp_path):
        path = tmp_path / "data.root"
        write_tree(path, "events", [float(value) for value in range(100)])
        file = TFile(str(path))
        assert file.get_tree_compression_summary() == file.get_tree_compression_summary("events")


class TestGet:

    def test_a_key_returns_the_stored_object(self, tmp_path):
        path = tmp_path / "data.root"
        write_tree(path, "events", [0.0, 1.0])
        assert TFile(str(path)).get("events").GetEntries() == 2

    def test_without_a_key_the_open_file_is_returned(self, tmp_path):
        path = tmp_path / "data.root"
        write_tree(path, "events", [0.0])
        file = TFile(str(path))
        assert file.get() is file.obj
        assert isinstance(file.get(), ROOT.TFile)
