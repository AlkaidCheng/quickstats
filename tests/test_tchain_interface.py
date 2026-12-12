"""Unit tests for quickstats.interface.root.TChain."""
import array

import pytest

ROOT = pytest.importorskip("ROOT", reason="ROOT is not available in this environment")

from quickstats.interface.root import TChain  # noqa: E402


def write_trees(path, trees):
    """Write one tree with a single ``x`` branch per name in ``trees``."""
    file = ROOT.TFile(str(path), "RECREATE")
    for treename, values in trees.items():
        tree = ROOT.TTree(treename, treename)
        x = array.array("d", [0.0])
        tree.Branch("x", x, "x/D")
        for value in values:
            x[0] = value
            tree.Fill()
    file.Write()
    file.Close()


class TestAdd:

    def test_added_files_use_the_default_treename(self, tmp_path):
        write_trees(tmp_path / "a.root", {"events": [1.0, 2.0, 3.0]})
        write_trees(tmp_path / "b.root", {"events": [4.0, 5.0], "other": [6.0, 7.0, 8.0]})
        chain = TChain(str(tmp_path / "a.root"), default_treename="events")
        chain.add(str(tmp_path / "b.root"))
        assert chain.get_entries() == 5

    def test_a_tree_named_in_the_filename_overrides_the_default(self, tmp_path):
        write_trees(tmp_path / "a.root", {"events": [1.0, 2.0, 3.0]})
        write_trees(tmp_path / "b.root", {"events": [4.0, 5.0], "other": [6.0, 7.0, 8.0]})
        chain = TChain(str(tmp_path / "a.root"), default_treename="events")
        chain.add(f"{tmp_path / 'b.root'}?#other")
        assert chain.get_entries() == 6
