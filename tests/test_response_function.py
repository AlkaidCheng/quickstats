"""
Tests for the ResponseFunction macro (quickstats/macros/ResponseFunction)
"""

import json

import pytest

ROOT = pytest.importorskip("ROOT", reason="ROOT is not available in this environment")

from quickstats.utils.root_utils import load_library  # noqa: E402


@pytest.fixture(scope="module")
def workspace():
    """A workspace holding a response function of alpha with nominal value 1,
    a -1 sigma variation of 0.9 and a +1 sigma variation of 1.1."""
    if ROOT.gSystem.Load("libRooFitHS3") < 0:
        pytest.skip("RooFitHS3 is not available")
    load_library("ResponseFunction")
    alpha = ROOT.RooRealVar("alpha", "alpha", 0.0, -5.0, 5.0)
    low = ROOT.RooRealVar("low", "low", 0.9)
    high = ROOT.RooRealVar("high", "high", 1.1)
    response = ROOT.ResponseFunction(
        "response", "response", ROOT.RooArgList(alpha),
        ROOT.std.vector["double"]([1.0]), ROOT.RooArgList(low), ROOT.RooArgList(high),
        ROOT.std.vector["int"]([4]),
    )
    ws = ROOT.RooWorkspace("w")
    ws.Import(response)
    return ws


class TestJSONRoundTrip:

    def test_exported_type(self, workspace):
        text = str(ROOT.RooJSONFactoryWSTool(workspace).exportJSONtoString())
        functions = json.loads(text)["functions"]
        assert [(function["name"], function["type"]) for function in functions] == [("response", "response")]

    def test_reimported_function_matches(self, workspace):
        text = str(ROOT.RooJSONFactoryWSTool(workspace).exportJSONtoString())
        reimported = ROOT.RooWorkspace("w_reimported")
        assert ROOT.RooJSONFactoryWSTool(reimported).importJSONfromString(text)
        for value in (-1.5, 0.0, 0.7):
            workspace.var("alpha").setVal(value)
            reimported.var("alpha").setVal(value)
            assert reimported.function("response").getVal() == pytest.approx(
                workspace.function("response").getVal())
