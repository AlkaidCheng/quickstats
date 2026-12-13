import array

import pytest

ROOT = pytest.importorskip("ROOT", reason="ROOT is not available in this environment")

from quickstats.utils.root_utils import close_all_root_files, merge_root_files, root_to_dict  # noqa: E402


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


def test_root_to_dict_preserves_tree_keys_and_skips_workspaces(tmp_path):
    path = str(tmp_path / "mixed.root")
    with ROOT.TFile(path, "RECREATE"):
        tree = ROOT.TNtuple("events", "", "x")
        tree.Fill(3.0)
        tree.Write("alias")
        ROOT.RooWorkspace("model").Write()

    assert root_to_dict(path) == {"alias": {"x": 3.0}}


def test_merge_rejects_ambiguous_tree_names(tmp_path):
    path = str(tmp_path / "mixed.root")
    write_tree(path, [1.0, 2.0])
    with ROOT.TFile(path, "UPDATE"):
        ROOT.TTree("metadata", "").Write()

    with pytest.raises(RuntimeError, match="multiple trees"):
        merge_root_files(path, str(tmp_path / "merged.root"))


@pytest.mark.parametrize("use_template", [True, False])
@pytest.mark.parametrize("treename", ["tree", None])
def test_merge_root_files_keeps_every_column(tmp_path, use_template, treename):
    write_tree(tmp_path / "a.root", [1.0, 2.0])
    write_tree(tmp_path / "b.root", [3.0])
    target_path = tmp_path / "merged.root"
    merge_root_files(
        [str(tmp_path / "a.root"), str(tmp_path / "b.root")], str(target_path),
        treename=treename, multithread=False, keep_order=True, use_template=use_template,
        ignore_missing_columns=False, verbosity="WARNING",
    )
    rdf = ROOT.RDataFrame("tree", str(target_path))
    assert list(rdf.AsNumpy(["x"])["x"]) == [1.0, 2.0, 3.0]
