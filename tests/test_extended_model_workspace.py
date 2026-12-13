import gc
import os
import tempfile
import unittest
import weakref
from pathlib import Path
from typing import Any

import pytest

ROOT = pytest.importorskip("ROOT", reason="ROOT is not available in this environment")

from quickstats.components import ExtendedMinimizer, ExtendedModel  # noqa: E402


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


class TestWorkspaceComponentTags(unittest.TestCase):

    def setUp(self) -> None:
        self.ws = ROOT.RooWorkspace("w")
        self.ws.factory("Gaussian::signal(x[5,0,10], mean[5,0,10], sigma[1,0.1,3])")
        self.ws.factory("Gaussian::background(x, mean, width[2,0.1,5])")
        self.ws.factory("SUM::model(frac[0.6,0,1]*signal, background)")
        self.ws.factory("SUM::control(frac*signal, background)")
        self.ws.factory("RooRealSumPdf::binned({signal,background},{frac})")
        self.ws.factory("GaussModel::resolution(x, mean, sigma)")

    def test_binned_likelihood_tags_real_sums(self) -> None:
        ExtendedModel.activate_binned_likelihood(self.ws)
        self.assertTrue(self.ws.pdf("binned").getAttribute("BinnedLikelihood"))
        self.assertFalse(self.ws.pdf("model").getAttribute("BinnedLikelihood"))

    def test_measurement_checks_only_additive_pdfs(self) -> None:
        candidates = []

        def is_measurement(name: str) -> bool:
            candidates.append(name)
            return name == "model"

        ExtendedModel.set_measurement(self.ws, is_measurement)
        self.assertEqual(candidates, ["model", "control"])
        self.assertTrue(self.ws.pdf("model").getAttribute("MAIN_MEASUREMENT"))
        self.assertFalse(self.ws.pdf("control").getAttribute("MAIN_MEASUREMENT"))

    def test_cache_control_includes_resolution_models(self) -> None:
        ExtendedModel.deactivate_lv2_const_optimization(
            self.ws, lambda name: name in {"resolution", "mean"}
        )
        self.assertTrue(self.ws.pdf("resolution").getAttribute("NOCacheAndTrack"))
        self.assertFalse(self.ws.pdf("signal").getAttribute("NOCacheAndTrack"))
        self.assertFalse(self.ws.var("mean").getAttribute("NOCacheAndTrack"))


class TestExtendedModelModelConfigWorkspace(unittest.TestCase):

    def test_retained_config_keeps_its_workspace_alive(self) -> None:
        from quickstats.interface.root import RooWorkspace

        ws = build_workspace("w_config")
        config = RooWorkspace.create_model_config(ws, "ModelConfig")
        config.SetPdf("pdf")
        workspace_ref = weakref.ref(ws)
        self.assertTrue(ws.__python_owns__)

        del ws
        gc.collect()
        self.assertIsNotNone(workspace_ref())
        self.assertEqual(config.GetPdf().GetName(), "pdf")
        del config
        gc.collect()
        self.assertIsNone(workspace_ref())

    def test_model_releases_the_workspace_loaded_from_a_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "model.root")
            build_extended_workspace("w").writeToFile(path)
            model = ExtendedModel(path, verbosity="ERROR")
            self.assertTrue(model.workspace.__python_owns__)
            workspace_ref = weakref.ref(model.workspace)
            del model
            gc.collect()
            self.assertIsNone(workspace_ref())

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


def native_ref(obj: "ROOT.TObject") -> "ROOT.TRef":
    """Track native destruction without letting TRef change PyROOT ownership."""
    owned = obj.__python_owns__
    ref = ROOT.TRef(obj)
    ROOT.SetOwnership(obj, owned)
    return ref


def test_load_ws_config_keeps_its_workspace_alive(tmp_path: Path) -> None:
    path = str(tmp_path / "model.root")
    build_extended_workspace("w").writeToFile(path)
    file, ws, config = ExtendedModel.load_ws(path)
    file_ref = weakref.ref(file)
    workspace_ref = native_ref(ws)
    del file, ws
    gc.collect()
    assert file_ref() and file_ref().IsOpen()
    assert workspace_ref.GetObject()
    assert config.GetPdf().GetName() == "pdf"
    assert config.GetParametersOfInterest().find("mu").getVal() == 5.0

    del config
    gc.collect()
    assert not workspace_ref.GetObject()
    assert file_ref() is None


def test_failed_config_lookup_releases_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = str(tmp_path / "missing.root")
    build_workspace("w").writeToFile(path)
    refs = []
    get = ROOT.TFile.Get

    def track_read(file: "ROOT.TFile", name: str) -> "ROOT.TObject":
        obj = get(file, name)
        if isinstance(obj, ROOT.RooWorkspace):
            refs.append(native_ref(obj))
        return obj

    monkeypatch.setattr(ROOT.TFile, "Get", track_read)
    with pytest.raises(RuntimeError, match="no ModelConfig"):
        ExtendedModel.load_ws(path)
    gc.collect()
    assert len(refs) == 1
    assert not refs[0].GetObject()


def test_rebuild_preserves_snapshots_and_releases_workspaces(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.test_ws_combination import write_channel_workspace

    source = str(tmp_path / "source.root")
    output = str(tmp_path / "rebuilt.root")
    write_channel_workspace(source)
    model = ExtendedModel(source, data_name="obsData", verbosity="ERROR")
    for name, value in (("nominal", 1.0), ("shifted", 2.0)):
        model.workspace.var("mu").setVal(value)
        model.workspace.saveSnapshot(name, model.workspace.allVars())

    original = native_ref(model.workspace)
    rebuilt = []
    initialize = ROOT.RooWorkspace.__init__

    def track_workspace(ws: Any, *args: object) -> None:
        initialize(ws, *args)
        rebuilt.append(native_ref(ws))

    monkeypatch.setattr(ROOT.RooWorkspace, "__init__", track_workspace)
    model.save(output)
    gc.collect()
    assert original.GetObject()
    assert rebuilt and not any(ref.GetObject() for ref in rebuilt)
    del model
    gc.collect()
    assert not original.GetObject()

    saved = ExtendedModel(output, data_name="obsData", verbosity="ERROR")
    assert saved.workspace.getSnapshot("nominal").find("mu").getVal() == 1.0
    assert saved.workspace.getSnapshot("shifted").find("mu").getVal() == 2.0


class TestUndefinedArgumentSets(unittest.TestCase):

    def test_undefined_sets_load_as_empty_sets(self):
        """A model config without nuisance-parameter or global-observable sets
        loads both as empty sets."""
        ws = build_workspace("w_sets")
        ws.Import(build_model_config("ModelConfig", ws))
        model = ExtendedModel(ws, mc_name="ModelConfig", verbosity="ERROR")
        self.assertEqual(model.get_variables("nuisance_parameter").size(), 0)
        self.assertEqual(model.get_variables("global_observable").size(), 0)


def build_extended_workspace(name):
    """Return a workspace holding an extended Gaussian model of x with
    mean mu, 50 expected events and one observed event."""
    ws = ROOT.RooWorkspace(name)
    ws.factory("Gaussian::gauss(x[0,10], mu[5,0,10], sigma[1])")
    ws.factory("ExtendPdf::pdf(gauss, nevents[50,0,1000])")
    model_config = ROOT.RooStats.ModelConfig("ModelConfig")
    model_config.SetWS(ws)
    model_config.SetPdf("pdf")
    model_config.SetParametersOfInterest("mu")
    model_config.SetObservables("x")
    model_config.SetNuisanceParameters(ROOT.RooArgSet())
    model_config.SetGlobalObservables(ROOT.RooArgSet())
    ws.Import(model_config)
    observables = ROOT.RooArgSet(ws.var("x"))
    data = ROOT.RooDataSet("combData", "combData", observables)
    data.add(observables)
    ws.Import(data)
    return ws


class TestNLLLifetime(unittest.TestCase):

    def test_nll_keeps_its_workspace_alive_until_released(self) -> None:
        workspace = build_extended_workspace("w_nll")
        workspace_ref = weakref.ref(workspace)
        minimizer = ExtendedMinimizer(
            workspace.pdf("pdf"), workspace.data("combData"), verbosity="ERROR"
        )
        nll = minimizer.create_nll()
        initial = nll.getVal()

        del minimizer, workspace
        gc.collect()
        self.assertIsNotNone(workspace_ref())
        workspace_ref().var("mu").setVal(6.0)
        self.assertGreater(nll.getVal(), initial)

        del nll
        gc.collect()
        self.assertIsNone(workspace_ref())


def test_expanded_bounds_release_snapshots_but_keep_parameters() -> None:
    from quickstats.interface.root import RooArgSet

    low = ROOT.RooRealVar("low", "low", 0.5, 0.0, 10.0)
    high = ROOT.RooRealVar("high", "high", 9.5, 0.0, 10.0)
    parameters = ROOT.RooArgSet(low, high)
    outputs = [ROOT.RooArgSet() for _ in range(4)]
    refs = [native_ref(args) for args in outputs]
    RooArgSet.expand_parameters_range(parameters, 0.1, True, True, *outputs)

    assert outputs[0].first().getMin() == 0.0
    assert outputs[1].first().getMin() == -9.0
    assert outputs[2].first().getMax() == 10.0
    assert outputs[3].first().getMax() == 19.0
    clones = [native_ref(args.first()) for args in outputs]
    assert all(ref.GetObject() for ref in refs + clones)
    del outputs
    gc.collect()

    assert all(not ref.GetObject() for ref in refs + clones)
    assert parameters.find("low").getMin() == -9.0
    assert parameters.find("high").getMax() == 19.0
    assert parameters.__python_owns__


def test_ghost_and_blind_release_variables_after_histogram_import() -> None:
    import numpy as np

    from quickstats.interface.root import RooDataSet
    from quickstats.workspace import WSBuilder
    from quickstats.workspace.elements import Category, CountingData

    observable = ROOT.RooRealVar("x", "x", 0.5, 0.0, 1.0)
    observable.setBins(4)
    variables = ROOT.RooArgSet(observable)
    variables_ref = native_ref(variables)
    data = RooDataSet.from_numpy(
        {"x": np.array([0.1, 0.3, 0.8])},
        variables,
        apply_ghost=True,
        blind_condition=lambda x: x > 0.7,
    )
    del variables
    gc.collect()
    assert not variables_ref.GetObject()
    assert data.numEntries() == 3

    category = Category(
        Name="signal", Type="counting",
        Data=CountingData(Type="counting", Observable="x[0,1]", NumData=3),
    )
    ws = ROOT.RooWorkspace("w_hist")
    builder = WSBuilder(verbosity="ERROR", unlimited_stack=False)
    hist = builder._build_category_datahist(category, ws, data)
    hist_ref = native_ref(hist)
    builder.import_object(ws, hist)
    del hist
    gc.collect()

    assert not hist_ref.GetObject()
    stored = ws.data(category.data.default_hist_dataset_name)
    assert stored.sumEntries() == pytest.approx(data.sumEntries())


def test_floating_parameter_set_releases_only_the_container() -> None:
    ws = build_extended_workspace("w_parameters")
    minimizer = ExtendedMinimizer(ws.pdf("pdf"), ws.data("combData"), verbosity="ERROR")
    nll = minimizer.create_nll()
    initial = nll.getVal()
    parameters = minimizer.get_floating_nll_params()
    ref = native_ref(parameters)
    assert ref.GetObject()
    assert not parameters.find("sigma")
    parameters.find("mu").setVal(6.0)
    del parameters
    gc.collect()

    assert not ref.GetObject()
    assert ws.var("mu").getVal() == 6.0
    assert nll.getVal() > initial


def test_unfolded_constraints_borrow_the_workspace_pdf(tmp_path: Path) -> None:
    from tests.test_ws_combination import write_channel_workspace

    path = str(tmp_path / "channel.root")
    write_channel_workspace(path)
    model = ExtendedModel(path, data_name="obsData", verbosity="ERROR")
    constraints = model.unfold_constraints()
    ref = native_ref(constraints)
    assert ref.GetObject()
    assert constraints.find("alpha_constraint")
    del constraints
    gc.collect()

    assert not ref.GetObject()
    pdfs, nuisances, globals_ = model.pair_constraints(fmt="list")
    assert pdfs[0].dependsOn(nuisances[0])
    assert pdfs[0].dependsOn(globals_[0])


@pytest.mark.parametrize("method", ["baseline", "legacy"])
def test_asimov_releases_the_pdf_observable_set(
    method: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from quickstats.interface.root import RooAbsPdf

    ws = build_extended_workspace("w_asimov")
    pdf = ws.pdf("pdf")
    refs = []
    get_observables = pdf.getObservables

    def track_observables(args: "ROOT.RooArgSet") -> "ROOT.RooArgSet":
        observables = get_observables(args)
        refs.append(native_ref(observables))
        return observables

    monkeypatch.setattr(pdf, "getObservables", track_observables)
    inputs = ROOT.RooArgSet(ws.var("x"))
    data = RooAbsPdf.get_asimov_dataset(pdf, inputs, method=method)
    # ROOT 6.34 keeps the last normalization set passed to getVal alive.
    pdf.getVal(inputs)
    gc.collect()

    assert refs and all(not ref.GetObject() for ref in refs)
    assert data.numEntries() == ws.var("x").numBins()
    assert data.sumEntries() == pytest.approx(50.0, rel=1e-4)


def test_matching_globals_releases_constraint_sets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.test_ws_combination import write_channel_workspace

    path = str(tmp_path / "channel.root")
    write_channel_workspace(path)
    model = ExtendedModel(path, data_name="obsData", verbosity="ERROR")
    refs = []
    unfold = model.unfold_constraints

    def track_constraints() -> "ROOT.RooArgSet":
        constraints = unfold()
        refs.append(native_ref(constraints))
        return constraints

    monkeypatch.setattr(model, "unfold_constraints", track_constraints)
    model.workspace.var("alpha").setVal(1.25)
    model.match_globs()
    pairs = model.pair_constraints(constraint_type="gaussian", fmt="series", to_str=True)
    gc.collect()

    assert model.workspace.var("glob_alpha").getVal() == 1.25
    assert pairs == [("alpha_constraint", "alpha", "glob_alpha")]
    assert len(refs) == 2 and all(not ref.GetObject() for ref in refs)


@pytest.mark.parametrize("binned", [False, True])
def test_imported_toy_survives_release_of_the_generated_dataset(binned: bool) -> None:
    model = ExtendedModel(build_extended_workspace("w_import"), verbosity="ERROR")
    toy, = model.generate_toys(n_toys=1, seed=42, binned=binned, randomize_globs=False, do_import=True)
    ref = native_ref(toy)
    name, count = toy.GetName(), toy.sumEntries()
    assert count > 0 and ref.GetObject()
    del toy
    gc.collect()

    assert not ref.GetObject()
    assert model.workspace.data(name).sumEntries() == count


class TestGenerateToys(unittest.TestCase):

    def test_generates_one_dataset_per_seed(self):
        """Each seed gives one toy dataset drawn from the model pdf."""
        model = ExtendedModel(build_extended_workspace("w_toys"), mc_name="ModelConfig",
                              verbosity="WARNING")
        toys = model.generate_toys(n_toys=2, seed=[1, 2], binned=False,
                                   randomize_globs=False, do_import=False)
        self.assertEqual(len(toys), 2)
        refs = [native_ref(toy) for toy in toys]
        del model
        gc.collect()
        self.assertTrue(all(toy.numEntries() > 0 for toy in toys))
        del toys
        gc.collect()
        self.assertTrue(all(not ref.GetObject() for ref in refs))


if __name__ == "__main__":
    unittest.main()
