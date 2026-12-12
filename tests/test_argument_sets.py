"""
Tests for quickstats/workspace/argument_sets.py
"""

import pytest

ROOT = pytest.importorskip("ROOT", reason="ROOT is not available in this environment")

from quickstats.workspace.argument_sets import CoreArgSets  # noqa: E402
from quickstats.workspace.schema import GLOB_SET, NUIS_SET, OBS_SET, POI_SET  # noqa: E402


@pytest.fixture
def workspace():
    """A Gaussian model of x with mean mu, its observable and POI sets defined."""
    ws = ROOT.RooWorkspace("w")
    ws.factory("Gaussian::pdf(x[0,10], mu[5,0,10], sigma[1])")
    ws.defineSet(OBS_SET, "x")
    ws.defineSet(POI_SET, "mu")
    return ws


class TestFromWorkspace:

    def test_empty_sets_load(self, workspace):
        workspace.defineSet(NUIS_SET, ROOT.RooArgSet())
        workspace.defineSet(GLOB_SET, ROOT.RooArgSet())
        argsets = CoreArgSets.from_workspace(workspace)
        assert argsets.nuis_set.size() == 0
        assert argsets.glob_set.size() == 0

    def test_an_undefined_set_raises(self, workspace):
        workspace.defineSet(NUIS_SET, ROOT.RooArgSet())
        with pytest.raises(RuntimeError, match=f'Argument set "{GLOB_SET}" not defined'):
            CoreArgSets.from_workspace(workspace)
