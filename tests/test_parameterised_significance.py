import json

import pytest

ROOT = pytest.importorskip("ROOT", reason="ROOT is not available in this environment")

from quickstats.concurrent import ParameterisedSignificance  # noqa: E402


def write_workspace(path):
    """Write a workspace holding a unit Gaussian of x with mean mu and one
    observed event at x = 5."""
    ws = ROOT.RooWorkspace("combWS")
    ws.factory("Gaussian::pdf(x[-10,10], mu[0,-10,10], sigma[1,0.5,2])")
    observables = ROOT.RooArgSet(ws.var("x"))
    ws.var("x").setVal(5)
    data = ROOT.RooDataSet("combData", "combData", observables)
    data.add(observables)
    ws.Import(data)
    model_config = ROOT.RooStats.ModelConfig("ModelConfig", ws)
    model_config.SetPdf("pdf")
    model_config.SetParametersOfInterest("mu")
    model_config.SetObservables("x")
    model_config.SetNuisanceParameters(ROOT.RooArgSet())
    model_config.SetGlobalObservables(ROOT.RooArgSet())
    ws.Import(model_config)
    ws.writeToFile(str(path))


def test_significance(tmp_path):
    input_path = tmp_path / "ws.root"
    write_workspace(input_path)
    outdir = tmp_path / "output"
    runner = ParameterisedSignificance(
        str(input_path), param_expr="sigma=1", outdir=str(outdir),
        parallel=0, cache=False, save_log=False, verbosity="WARNING",
    )
    runner.run()
    with open(outdir / "sigma.json") as file:
        result = json.load(file)
    assert result["significance"] == [pytest.approx(5.0, abs=1e-3)]
