import os
import tempfile
import unittest

import pytest

ROOT = pytest.importorskip("ROOT", reason="ROOT is not available in this environment")

from quickstats.components import ExtendedModel  # noqa: E402


def build_workspace(name):
    """Return a workspace holding a Gaussian model of x with mean mu and
    one observed event."""
    ws = ROOT.RooWorkspace(name)
    ws.factory("Gaussian::pdf(x[0,10], mu[5,0,10], sigma[1])")
    observables = ROOT.RooArgSet(ws.var("x"))
    data = ROOT.RooDataSet("combData", "combData", observables)
    data.add(observables)
    ws.Import(data)
    return ws


def build_model_config(name, ws):
    model_config = ROOT.RooStats.ModelConfig(name, ws)
    model_config.SetPdf("pdf")
    model_config.SetParametersOfInterest("mu")
    model_config.SetObservables("x")
    return model_config


class TestExtendedModelModelConfigWorkspace(unittest.TestCase):

    def test_model_config_without_workspace_is_attached(self):
        """A model config read without its workspace reference is attached
        to the workspace it is loaded from."""
        ws = build_workspace("w")
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = os.path.join(tmp_dir, "model_config.root")
            output_file = ROOT.TFile(path, "RECREATE")
            build_model_config("ModelConfig", ws).Write()
            output_file.Close()
            input_file = ROOT.TFile(path)
            ws.Import(input_file.Get("ModelConfig"))
            input_file.Close()

        model = ExtendedModel(ws, verbosity="WARNING")
        self.assertEqual(model.model_config.GetWS().GetName(), "w")
        self.assertEqual(model.pdf.GetName(), "pdf")

    def test_model_config_of_another_workspace_raises(self):
        other_ws = build_workspace("other")
        ws = build_workspace("w")
        ws.Import(build_model_config("ModelConfig", other_ws))
        with self.assertRaisesRegex(RuntimeError, 'attached to the workspace "other"') as context:
            ExtendedModel(ws, mc_name="ModelConfig", verbosity="WARNING")
        self.assertIn('uses the workspace "w"', str(context.exception))
        self.assertNotIn("explicitly", str(context.exception))

    def test_default_choice_asks_for_explicit_names(self):
        """When the model config was chosen by default among several, the
        error asks for the names explicitly."""
        other_ws = build_workspace("other")
        ws = build_workspace("w")
        ws.Import(build_model_config("ForeignModelConfig", other_ws))
        ws.Import(build_model_config("ModelConfig", ws))
        with self.assertRaisesRegex(RuntimeError, "specify both explicitly"):
            ExtendedModel(ws, verbosity="WARNING")
        self.assertIsNotNone(ExtendedModel(ws, mc_name="ModelConfig", verbosity="WARNING").pdf)


if __name__ == "__main__":
    unittest.main()
