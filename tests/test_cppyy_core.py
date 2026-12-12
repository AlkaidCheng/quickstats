"""
Tests for quickstats/interface/cppyy/core.py
"""

import pytest

ROOT = pytest.importorskip("ROOT", reason="ROOT is not available in this environment")

from quickstats.interface.cppyy import is_null_ptr  # noqa: E402


@pytest.fixture
def workspace():
    ws = ROOT.RooWorkspace("w")
    ws.factory("Gaussian::pdf(x[0,10], mu[5,0,10], sigma[1])")
    return ws


class TestIsNullPtr:

    def test_null_pointers_returned_by_root(self, workspace):
        model_config = ROOT.RooStats.ModelConfig("ModelConfig", workspace)
        assert is_null_ptr(workspace.var("missing"))
        assert is_null_ptr(model_config.GetGlobalObservables())
        assert is_null_ptr(ROOT.nullptr)

    def test_objects_are_not_null(self, workspace):
        assert not is_null_ptr(workspace.var("x"))
        assert not is_null_ptr(ROOT.RooArgSet())
        assert not is_null_ptr(None)
