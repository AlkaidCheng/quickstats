import gc
import os
import tempfile
import unittest
from pathlib import Path

import pytest

ROOT = pytest.importorskip("ROOT", reason="ROOT is not available in this environment")

from quickstats.components.workspaces import XMLWSCombiner  # noqa: E402


def write_channel_workspace(path):
    """Write a one-category channel whose nuisance parameter alpha carries
    a Gaussian constraint on the global observable glob_alpha."""
    ws = ROOT.RooWorkspace("w")
    x = ROOT.RooRealVar("x", "x", 0, 10)
    mu = ROOT.RooRealVar("mu", "mu", 1, 0, 5)
    alpha = ROOT.RooRealVar("alpha", "alpha", 0, -5, 5)
    glob_alpha = ROOT.RooRealVar("glob_alpha", "glob_alpha", 0, -5, 5)
    mean = ROOT.RooFormulaVar("mean", "5*@0+@1", ROOT.RooArgList(mu, alpha))
    sigma = ROOT.RooRealVar("sigma", "sigma", 1)
    model_pdf = ROOT.RooGaussian("model_pdf", "model_pdf", x, mean, sigma)
    constraint = ROOT.RooGaussian("alpha_constraint", "alpha_constraint",
                                  glob_alpha, alpha, ROOT.RooFit.RooConst(1))
    product = ROOT.RooProdPdf("product", "product", ROOT.RooArgList(model_pdf, constraint))
    category = ROOT.RooCategory("channel_cat", "channel_cat")
    category.defineType("SR")
    simpdf = ROOT.RooSimultaneous("simPdf", "simPdf", category)
    simpdf.addPdf(product, "SR")
    ws.Import(simpdf)

    observables = ROOT.RooArgSet(ws.var("x"), ws.cat("channel_cat"))
    data = ROOT.RooDataSet("obsData", "obsData", observables)
    for value in (4.0, 5.0, 6.0):
        ws.var("x").setVal(value)
        data.add(observables)
    ws.Import(data)

    model_config = ROOT.RooStats.ModelConfig("ModelConfig")
    model_config.SetWS(ws)
    model_config.SetPdf(ws.pdf("simPdf"))
    model_config.SetObservables(observables)
    model_config.SetParametersOfInterest(ROOT.RooArgSet(ws.var("mu")))
    model_config.SetNuisanceParameters(ROOT.RooArgSet(ws.var("alpha")))
    model_config.SetGlobalObservables(ROOT.RooArgSet(ws.var("glob_alpha")))
    ws.Import(model_config)
    ws.writeToFile(path)


COMBINATION_XML = """<!DOCTYPE Combination SYSTEM 'Combination.dtd'>
<Combination OutputFile="{output}" WorkspaceName="combWS" ModelConfigName="ModelConfig" DataName="combData">
  <POIList Combined="mu[1~0~5]"/>
  <Channel Name="chan" InputFile="{input}" WorkspaceName="w" ModelConfigName="ModelConfig" DataName="obsData" SimplifiedImport="true">
    <POIList Input="mu"/>
  </Channel>
</Combination>
"""


def test_combiner_releases_both_reloaded_workspaces(tmp_path: Path) -> None:
    from tests.test_extended_model_workspace import native_ref

    channel = tmp_path / "channel.root"
    write_channel_workspace(str(channel))
    config = tmp_path / "combination.xml"
    config.write_text(COMBINATION_XML.format(input=channel, output=tmp_path / "out.root"))
    combiner = XMLWSCombiner(str(config), unlimited_stack=False, verbosity="ERROR")
    combiner.create_combined_workspace(
        save_rename_ws=True, save_combine_ws=True, import_class_code=False
    )
    renamed = native_ref(combiner.tmp_ws)
    combined = native_ref(combiner.comb_ws)
    assert renamed.GetObject() and combined.GetObject()
    assert combiner.comb_ws.obj("ModelConfig").GetPdf().GetName() == "combPdf"
    assert combiner.comb_ws.data("combData").numEntries() == 3
    del combiner
    gc.collect()
    assert not renamed.GetObject()
    assert not combined.GetObject()


class TestXMLWSCombinerSimplifiedImport(unittest.TestCase):

    def test_constraint_takes_the_channel_suffix(self):
        """With SimplifiedImport, the global observable and its constraint
        pdf take the channel suffix in the combined workspace."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            input_path = os.path.join(tmp_dir, "chan.root")
            output_path = os.path.join(tmp_dir, "combined.root")
            write_channel_workspace(input_path)
            config_path = os.path.join(tmp_dir, "combination.xml")
            with open(config_path, "w") as config_file:
                config_file.write(COMBINATION_XML.format(output=output_path, input=input_path))
            combiner = XMLWSCombiner(config_path, unlimited_stack=False, verbosity="WARNING")
            combiner.create_combined_workspace()

            output_file = ROOT.TFile.Open(output_path)
            combined = output_file.Get("combWS")
            self.assertTrue(combined.pdf("alpha_constraint_chan"))
            self.assertTrue(combined.var("glob_alpha_chan"))
            output_file.Close()


if __name__ == "__main__":
    unittest.main()
