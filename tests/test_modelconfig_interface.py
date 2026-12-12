"""
Tests for quickstats/interface/root/ModelConfig.py
"""

from __future__ import annotations

import pytest

ROOT = pytest.importorskip("ROOT", reason="ROOT is not available in this environment")

from quickstats.interface.root import ModelConfig  # noqa: E402


@pytest.fixture
def workspace():
    """A Gaussian model of x with mean mu and width sigma, plus a parameter
    alpha that the model does not use."""
    ws = ROOT.RooWorkspace("w")
    ws.factory("Gaussian::pdf(x[0,10], mu[5,0,10], sigma[1,0.5,2])")
    ws.factory("alpha[0,-5,5]")
    return ws


def build_model_config(ws, nuisance_parameters: str):
    model_config = ROOT.RooStats.ModelConfig("ModelConfig", ws)
    model_config.SetPdf("pdf")
    model_config.SetParametersOfInterest("mu")
    model_config.SetObservables("x")
    model_config.SetNuisanceParameters(nuisance_parameters)
    model_config.SetGlobalObservables(ROOT.RooArgSet())
    return model_config


class TestSanityCheck:

    def test_a_complete_model_config_passes(self, workspace, capsys):
        model_config = build_model_config(workspace, "sigma")
        assert ModelConfig(verbosity="INFO").sanity_check(model_config)
        assert capsys.readouterr().out == ""

    def test_an_unused_nuisance_parameter_is_reported(self, workspace, capsys):
        model_config = build_model_config(workspace, "sigma,alpha")
        assert not ModelConfig(verbosity="INFO").sanity_check(model_config)
        assert 'pdf does not depend on nuisance parameter "alpha"' in capsys.readouterr().out

    def test_undefined_global_observables_are_reported(self, workspace, capsys):
        model_config = ROOT.RooStats.ModelConfig("ModelConfig", workspace)
        model_config.SetPdf("pdf")
        model_config.SetParametersOfInterest("mu")
        model_config.SetObservables("x")
        model_config.SetNuisanceParameters("sigma")
        assert not ModelConfig(verbosity="INFO").sanity_check(model_config)
        assert "global observables not defined in model config" in capsys.readouterr().out
