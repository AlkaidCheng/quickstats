import gc
import os
import tempfile
import unittest
from pathlib import Path

import pytest

ROOT = pytest.importorskip("ROOT", reason="ROOT is not available in this environment")

from quickstats.components.workspaces import XMLWSCombiner  # noqa: E402
from quickstats.interface.cppyy import is_null_ptr  # noqa: E402
from quickstats.interface.root import RooArgSet  # noqa: E402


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


def make_combiner(tmp_path: Path, xml: str = COMBINATION_XML) -> XMLWSCombiner:
    channel = tmp_path / "channel.root"
    write_channel_workspace(str(channel))
    config = tmp_path / "combination.xml"
    config.write_text(xml.format(input=channel, output=tmp_path / "out.root"))
    return XMLWSCombiner(str(config), unlimited_stack=False, verbosity="ERROR")


@pytest.mark.parametrize("cache", [False, True])
def test_combiner_releases_workspaces_and_snapshots(tmp_path: Path, cache: bool) -> None:
    from tests.test_extended_model_workspace import native_ref

    combiner = make_combiner(tmp_path)
    combiner.create_combined_workspace(
        save_rename_ws=cache, save_combine_ws=cache, import_class_code=False
    )
    renamed = native_ref(combiner.tmp_ws)
    combined = native_ref(combiner.comb_ws)
    nuisance = native_ref(combiner.tmp_nuis.find("alpha_chan"))
    global_obs = native_ref(combiner.tmp_glob.find("glob_alpha_chan"))
    observable = native_ref(combiner.comb_obs.find("x_chan"))
    refs = (renamed, combined, nuisance, global_obs, observable)
    assert all(ref.GetObject() for ref in refs)
    assert combiner.comb_ws.obj("ModelConfig").GetPdf().GetName() == "combPdf"
    assert combiner.comb_ws.data("combData").numEntries() == 3
    del combiner
    gc.collect()
    for ref in refs:
        assert is_null_ptr(ref.GetObject())


def test_shared_constraint_survives_both_channels(tmp_path: Path) -> None:
    channel = """
    <Channel Name="{name}" InputFile="{{input}}" WorkspaceName="w"
             ModelConfigName="ModelConfig" DataName="obsData">
      <POIList Input="mu"/>
      <RenameMap>
        <Syst OldName="alpha_constraint(alpha,glob_alpha)" NewName="common"/>
      </RenameMap>
    </Channel>"""
    xml = (
        '<Combination OutputFile="{output}"><POIList Combined="mu[1~0~5]"/>'
        + channel.format(name="one")
        + channel.format(name="two")
        + "</Combination>"
    )
    combiner = make_combiner(tmp_path, xml)
    combiner.create_combined_workspace(import_class_code=False)
    ws = combiner.comb_ws
    del combiner
    gc.collect()

    config = ws.obj("ModelConfig")
    nuisance = RooArgSet.get_single(config.GetNuisanceParameters())
    global_obs = RooArgSet.get_single(config.GetGlobalObservables())
    assert nuisance.GetName() == "common"
    assert global_obs.GetName() == "common_In"
    assert ws.pdf("common_Pdf").dependsOn(ws.var("common"))
    data = ws.data("combData")
    assert data.numEntries() == 6
    for name in ("one", "two"):
        label = f"combCat_{name}_SR"
        assert config.GetPdf().getPdf(label).dependsOn(ws.var(f"x_{name}"))
        values = []
        for i in range(data.numEntries()):
            row = data.get(i)
            if row.getCatLabel("combCat") == label:
                values.append(row.getRealValue(f"x_{name}"))
        assert values == [4.0, 5.0, 6.0]


def test_failed_combination_releases_observables(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.test_extended_model_workspace import native_ref

    combiner = make_combiner(tmp_path)
    refs = []

    def fail_after_selection(observables: "ROOT.RooArgSet") -> None:
        refs.append(native_ref(observables))
        raise RuntimeError("dataset creation failed")

    monkeypatch.setattr(combiner, "_get_obs_and_weight", fail_after_selection)
    with pytest.raises(RuntimeError, match="dataset creation failed"):
        combiner.create_combined_workspace(import_class_code=False)
    gc.collect()
    assert len(refs) == 1
    assert is_null_ptr(refs[0].GetObject())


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
