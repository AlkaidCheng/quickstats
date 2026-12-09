import array

import pytest

ROOT = pytest.importorskip("ROOT", reason="ROOT is not available in this environment")

from quickstats.utils.root_utils import close_all_root_files, merge_root_files  # noqa: E402


def test_close_all_root_files_returns_to_groot(tmp_path):
    ROOT.TFile.Open(str(tmp_path / "file.root"), "RECREATE")
    close_all_root_files()
    assert ROOT.gDirectory.GetName() == ROOT.gROOT.GetName()


def write_tree(path, values):
    file = ROOT.TFile(str(path), "RECREATE")
    tree = ROOT.TTree("tree", "tree")
    x = array.array("d", [0.0])
    tree.Branch("x", x, "x/D")
    for value in values:
        x[0] = value
        tree.Fill()
    file.Write()
    file.Close()


@pytest.mark.parametrize("use_template", [True, False])
def test_merge_root_files_keeps_every_column(tmp_path, use_template):
    write_tree(tmp_path / "a.root", [1.0, 2.0])
    write_tree(tmp_path / "b.root", [3.0])
    target_path = tmp_path / "merged.root"
    merge_root_files(
        [str(tmp_path / "a.root"), str(tmp_path / "b.root")], str(target_path),
        treename="tree", multithread=False, keep_order=True, use_template=use_template,
        ignore_missing_columns=False, verbosity="WARNING",
    )
    rdf = ROOT.RDataFrame("tree", str(target_path))
    assert list(rdf.AsNumpy(["x"])["x"]) == [1.0, 2.0, 3.0]
