import array
import sys

import numpy as np
import pytest

ROOT = pytest.importorskip("ROOT", reason="ROOT is not available in this environment")

from quickstats.core.modules import ModuleVersionError  # noqa: E402
from quickstats.utils.data_conversion import (  # noqa: E402
    UPROOT_MIN_VERSION,
    array2root,
    get_default_library,
    root2rdataset,
)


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


class TestUprootVersion:
    """array2root writes with uproot from UPROOT_MIN_VERSION on and with ROOT below it."""

    @pytest.fixture
    def uproot(self):
        return pytest.importorskip("uproot")

    @pytest.mark.parametrize("version, library", [
        ("5.6.0", "uproot"),
        (UPROOT_MIN_VERSION, "uproot"),
        ("4.2.0rc1", "root"),
        ("4.1.9", "root"),
    ])
    def test_the_default_library_follows_the_uproot_version(self, uproot, monkeypatch, capsys, version, library):
        monkeypatch.setattr(uproot, "__version__", version)
        assert get_default_library() == library
        assert ("uproot version too old (<4.2.0)" in capsys.readouterr().out) == (library == "root")

    def test_the_default_library_is_root_without_uproot(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "uproot", None)
        assert get_default_library() == "root"

    def test_writing_with_an_old_uproot_is_refused(self, uproot, monkeypatch, tmp_path):
        monkeypatch.setattr(uproot, "__version__", "4.1.9")
        path = tmp_path / "data.root"
        with pytest.raises(ModuleVersionError, match='"uproot" requires minimum version 4.2.0 but found 4.1.9'):
            array2root({"x": np.arange(3.0)}, str(path), "tree", library="uproot")
        assert not path.exists()

    def test_writing_without_uproot_raises_an_import_error(self, monkeypatch, tmp_path):
        monkeypatch.setitem(sys.modules, "uproot", None)
        with pytest.raises(ImportError):
            array2root({"x": np.arange(3.0)}, str(tmp_path / "data.root"), "tree", library="uproot")

    def test_writing_with_uproot(self, uproot, tmp_path):
        path = tmp_path / "data.root"
        array2root({"x": np.arange(3.0)}, str(path), "tree", library="uproot")
        with uproot.open(path) as file:
            assert file["tree"]["x"].array(library="np").tolist() == [0.0, 1.0, 2.0]
