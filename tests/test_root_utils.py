import pytest

ROOT = pytest.importorskip("ROOT", reason="ROOT is not available in this environment")

from quickstats.utils.root_utils import close_all_root_files  # noqa: E402


def test_close_all_root_files_returns_to_groot(tmp_path):
    ROOT.TFile.Open(str(tmp_path / "file.root"), "RECREATE")
    close_all_root_files()
    assert ROOT.gDirectory.GetName() == ROOT.gROOT.GetName()
