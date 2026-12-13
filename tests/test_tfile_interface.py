"""Unit tests for quickstats.interface.root.TFile."""
import array
from pathlib import Path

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


def test_tree_discovery_reads_only_tree_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = str(tmp_path / "mixed.root")
    with ROOT.TFile(path, "RECREATE"):
        events = ROOT.TNtuple("events", "", "x")
        events.Fill(1.0)
        events.Fill(2.0)
        events.Write("alias")
        ROOT.TTree("metadata", "").Write()
        # The latest cycle replaces an older tree with a workspace.
        events.Write("model")
        ROOT.RooWorkspace("w").Write("model")
        ROOT.TNamed("unknown", "").Write()

    get = ROOT.TFile.Get
    class_name = ROOT.TKey.GetClassName

    def read_tree(file: "ROOT.TFile", name: str) -> "ROOT.TTree":
        assert name in {"alias", "metadata"}
        return get(file, name)

    def key_class(key: "ROOT.TKey") -> str:
        return "UnknownClass" if key.GetName() == "unknown" else class_name(key)

    monkeypatch.setattr(ROOT.TFile, "Get", read_tree)
    monkeypatch.setattr(ROOT.TKey, "GetClassName", key_class)
    with ROOT.TFile.Open(path) as file:
        assert [tree.GetEntries() for tree in TFile.get_trees(file)] == [2, 0]
        assert TFile.get_tree_names(file) == ["events", "metadata"]
        assert TFile._get_main_treename(file) == "events"
        assert file.IsOpen()
    assert TFile.get_tree_names(path) == ["events", "metadata"]
    assert TFile._get_main_treename(path) == "events"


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
