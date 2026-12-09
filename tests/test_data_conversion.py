import array

import pytest

ROOT = pytest.importorskip("ROOT", reason="ROOT is not available in this environment")

from quickstats.utils.data_conversion import root2rdataset  # noqa: E402


def test_root2rdataset(tmp_path):
    path = tmp_path / "data.root"
    file = ROOT.TFile(str(path), "RECREATE")
    tree = ROOT.TTree("tree", "tree")
    x = array.array("d", [0.0])
    weight = array.array("d", [0.0])
    tree.Branch("x", x, "x/D")
    tree.Branch("weight", weight, "weight/D")
    for x[0], weight[0] in [(1.0, 1.0), (2.0, 2.0)]:
        tree.Fill()
    file.Write()
    file.Close()
    dataset = root2rdataset(str(path), "tree", "x", weight_name="weight", dataset_name="data")
    assert (dataset.GetName(), dataset.numEntries(), dataset.sumEntries()) == ("data", 2, 3.0)
