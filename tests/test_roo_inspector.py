"""
Tests for quickstats/components/roo_inspector.py
"""

import array

import pytest

ROOT = pytest.importorskip("ROOT", reason="ROOT is not available in this environment")

from quickstats.components.roo_inspector import RooInspector  # noqa: E402


class FailingColumnTypes:
    """A data frame whose column type lookup fails."""

    def __init__(self, rdf):
        self.rdf = rdf

    def GetColumnNames(self):
        return self.rdf.GetColumnNames()

    def GetColumnType(self, name):
        raise RuntimeError(f"no type for {name}")


@pytest.fixture
def inspector(tmp_path):
    """An inspector over a tree with one double branch x."""
    path = str(tmp_path / "tree.root")
    output_file = ROOT.TFile(path, "RECREATE")
    tree = ROOT.TTree("tree", "tree")
    x = array.array("d", [0.0])
    tree.Branch("x", x, "x/D")
    for value in range(3):
        x[0] = value
        tree.Fill()
    output_file.Write()
    output_file.Close()
    return RooInspector(path, treename="tree", verbosity="WARNING")


class TestGetColumnTypes:

    def test_column_types(self, inspector):
        assert inspector.get_column_types(["x"]) == {"x": "Double_t"}

    def test_failed_type_lookup_is_undefined(self, inspector):
        inspector.rdf = FailingColumnTypes(inspector.rdf)
        assert inspector.get_column_types(["x"]) == {"x": "undefined"}
