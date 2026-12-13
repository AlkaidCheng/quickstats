"""
Tests for quickstats/interface/root/RooAbsPdf.py
"""

from __future__ import annotations

import gc

import numpy as np
import pytest

from quickstats.components.modelling.pdf_fit_tool import PdfFitTool
from quickstats.concepts import Binning
from quickstats.interface.cppyy import is_null_ptr
from quickstats.interface.root.RooAbsPdf import RooAbsPdf
from quickstats.interface.root.RooDataSet import RooDataSet

ROOT = pytest.importorskip("ROOT", reason="ROOT is not available in this environment")


@pytest.fixture
def gaussian():
    """A Gaussian over an observable with 20 default bins and a named sub-range."""
    x = ROOT.RooRealVar("x", "x", 0.0, 10.0)
    x.setBins(20)
    x.setRange("sub", 2.0, 6.0)
    mean = ROOT.RooRealVar("mean", "mean", 5.0)
    sigma = ROOT.RooRealVar("sigma", "sigma", 1.0)
    pdf = ROOT.RooGaussian("gauss", "gauss", x, mean, sigma)
    return pdf, ROOT.RooArgSet(x), (x, mean, sigma)


class TestObservableOwnership:

    def test_shared_set_borrows_the_pdf_variable(self, gaussian: tuple) -> None:
        from tests.test_extended_model_workspace import native_ref

        pdf, observables, (x, _, _) = gaussian
        data = ROOT.RooDataSet("data", "", observables)
        shared = RooAbsPdf.get_common_observables(pdf, data, require_single=True)
        ref = native_ref(shared)
        assert [ROOT.addressof(var) for var in shared.get()] == [ROOT.addressof(x)]
        del shared
        gc.collect()

        assert is_null_ptr(ref.GetObject())
        assert pdf.dependsOn(x)

    def test_fit_returns_the_original_observable(self, gaussian: tuple) -> None:
        pdf, observables, (x, _, _) = gaussian
        data = ROOT.RooDataSet("data", "", observables)
        tool = PdfFitTool(pdf, data, verbosity="ERROR")
        assert tool.get_observable(data) is x

    @pytest.fixture
    def selections(self, gaussian: tuple, monkeypatch: pytest.MonkeyPatch) -> list:
        from tests.test_extended_model_workspace import native_ref

        pdf, _, _ = gaussian
        refs = []
        get_observables = pdf.getObservables

        def track_selection(args: ROOT.RooArgSet) -> ROOT.RooArgSet:
            selected = get_observables(args)
            refs.append(native_ref(selected))
            return selected

        monkeypatch.setattr(pdf, "getObservables", track_selection)
        return refs

    @pytest.mark.parametrize("count", [0, 2])
    def test_rejected_selection_is_released(
        self, gaussian: tuple, count: int, selections: list
    ) -> None:
        pdf, _, (x, mean, _) = gaussian
        y = ROOT.RooRealVar("y", "", 0.0, 1.0)
        variables = ROOT.RooArgSet(y) if count == 0 else ROOT.RooArgSet(x, mean)
        data = ROOT.RooDataSet("data", "", variables)
        message = "shares no observables" if count == 0 else "shares 2 observables"
        with pytest.raises(ValueError, match=message):
            RooAbsPdf.get_common_observables(pdf, data, require_single=True)
        gc.collect()
        # A live empty RooArgSet also evaluates to False.
        assert selections and all(is_null_ptr(ref.GetObject()) for ref in selections)

    def test_bin_evaluation_releases_selections(
        self, gaussian: tuple, selections: list
    ) -> None:
        pdf, observables, _ = gaussian
        values = RooAbsPdf.get_distribution_1d(pdf, observables, scale_by_expected=False)
        hist = RooAbsPdf.to_histogram1d(pdf, observables, scale_by_expected=False)
        gc.collect()
        assert len(selections) == 2
        assert all(is_null_ptr(ref.GetObject()) for ref in selections)
        np.testing.assert_allclose(hist.bin_content, values["y"])

    def test_parameter_error_releases_the_selection(
        self, gaussian: tuple, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from tests.test_extended_model_workspace import native_ref

        pdf, _, (x, mean, _) = gaussian
        refs = []
        get_parameters = pdf.getParameters

        def track_parameters(observable: ROOT.RooRealVar) -> ROOT.RooArgSet:
            parameters = get_parameters(observable)
            refs.append(native_ref(parameters))
            return parameters

        monkeypatch.setattr(pdf, "getParameters", track_parameters)
        with pytest.raises(RuntimeError, match="Missing value"):
            PdfFitTool._set_pdf_param_values(pdf, x, {})
        gc.collect()
        assert refs and all(is_null_ptr(ref.GetObject()) for ref in refs)
        assert pdf.dependsOn(mean)


class TestGetDistribution1D:

    def test_the_default_follows_the_observables_binning(self, gaussian):
        pdf, observables, _ = gaussian
        distribution = RooAbsPdf.get_distribution_1d(pdf, observables)
        np.testing.assert_allclose(distribution["x"], np.arange(0.25, 10.0, 0.5))

    @pytest.mark.parametrize("bin_range", [(2.0, 6.0), "sub"], ids=["tuple", "named"])
    def test_a_range_keeps_the_nominal_bin_width(self, gaussian, bin_range):
        pdf, observables, _ = gaussian
        distribution = RooAbsPdf.get_distribution_1d(pdf, observables, bin_range=bin_range)
        np.testing.assert_allclose(distribution["x"], np.arange(2.25, 6.0, 0.5))

    def test_nbins_divides_the_range(self, gaussian):
        pdf, observables, _ = gaussian
        distribution = RooAbsPdf.get_distribution_1d(pdf, observables, bin_range=(2.0, 6.0), nbins=4)
        np.testing.assert_allclose(distribution["x"], [2.5, 3.5, 4.5, 5.5])

    def test_a_nonuniform_default_binning_is_honoured(self):
        y = ROOT.RooRealVar("y", "y", 0.0, 10.0)
        edges = np.array([0.0, 1.0, 2.0, 4.0, 7.0, 10.0])
        y.setBinning(ROOT.RooBinning(len(edges) - 1, edges))
        mean = ROOT.RooRealVar("mean", "mean", 5.0)
        sigma = ROOT.RooRealVar("sigma", "sigma", 1.5)
        pdf = ROOT.RooGaussian("gauss", "gauss", y, mean, sigma)
        distribution = RooAbsPdf.get_distribution_1d(pdf, ROOT.RooArgSet(y))
        np.testing.assert_allclose(distribution["x"], [0.5, 1.5, 3.0, 5.5, 8.5])


class TestGetBinValues:

    @pytest.mark.parametrize("mode", ["CENTER", "SIMPSON", "EXACT"])
    def test_explicit_bins_leave_registered_binnings_unchanged(self, gaussian, mode):
        pdf, obs, (x, _, _) = gaussian
        edges = np.array([0.0, 4.0, 6.0, 10.0])
        x.setBinning(ROOT.RooBinning(3, edges), "coarse")
        expected = RooAbsPdf.get_bin_values(pdf, obs, "coarse", mode=mode)
        names = set(x.getBinningNames())

        for spec in (edges, 5, edges, 5):
            values = RooAbsPdf.get_bin_values(pdf, obs, spec, mode=mode)
            if isinstance(spec, int):
                assert values.shape == (5,)
            else:
                np.testing.assert_allclose(values, expected)

        assert set(x.getBinningNames()) == names
        assert x.getBins() == 20
        assert x.getBins("coarse") == 3
        assert (x.getMin("sub"), x.getMax("sub")) == (2.0, 6.0)

    @pytest.mark.parametrize(
        "bin_edges",
        [[0, 4, 6, 10], (0.0, 4.0, 6.0, 10.0), Binning([0.0, 4.0, 6.0, 10.0])],
        ids=["integer-list", "tuple", "binning"],
    )
    def test_every_spelling_of_the_edges_gives_the_same_values(self, gaussian, bin_edges):
        pdf, observables, _ = gaussian
        values = RooAbsPdf.get_bin_values(pdf, observables, bin_edges=bin_edges)
        expected = RooAbsPdf.get_bin_values(pdf, observables, bin_edges=[0.0, 4.0, 6.0, 10.0])
        np.testing.assert_allclose(values, expected)

    def test_a_number_of_bins_divides_the_observable_range(self, gaussian):
        pdf, observables, _ = gaussian
        values = RooAbsPdf.get_bin_values(pdf, observables, bin_edges=5)
        expected = RooAbsPdf.get_bin_values(pdf, observables, bin_edges=np.linspace(0.0, 10.0, 6))
        np.testing.assert_allclose(values, expected)

    def test_one_set_of_edges_bins_every_observable(self):
        x = ROOT.RooRealVar("x2", "x", 0.0, 10.0)
        y = ROOT.RooRealVar("y2", "y", 0.0, 10.0)
        mean = ROOT.RooRealVar("mean2", "mean", 5.0)
        sigma = ROOT.RooRealVar("sigma2", "sigma", 2.0)
        gauss_x = ROOT.RooGaussian("gauss_x", "gauss_x", x, mean, sigma)
        gauss_y = ROOT.RooGaussian("gauss_y", "gauss_y", y, mean, sigma)
        pdf = ROOT.RooProdPdf("gauss_xy", "gauss_xy", gauss_x, gauss_y)
        observables = ROOT.RooArgSet(x, y)
        values = RooAbsPdf.get_bin_values(pdf, observables, bin_edges=[0.0, 5.0, 10.0])
        expected = RooAbsPdf.get_bin_values(
            pdf, observables, bin_edges=[[0.0, 5.0, 10.0], [0.0, 5.0, 10.0]]
        )
        np.testing.assert_allclose(values, expected)

    def test_per_axis_binnings_match_the_named_grid(self):
        x = ROOT.RooRealVar("x", "x", 0.0, 10.0)
        y = ROOT.RooRealVar("y", "y", 0.0, 10.0)
        obs = ROOT.RooArgSet(x, y)
        pdf = ROOT.RooUniform("uniform", "", obs)
        edges = [np.array([0.0, 2.0, 10.0]), np.array([0.0, 1.0, 4.0, 10.0])]
        for var, axis in zip(obs.get(), edges):
            var.setBinning(ROOT.RooBinning(len(axis) - 1, axis), "grid")
        expected = RooAbsPdf.get_bin_values(pdf, obs, "grid")
        names = [set(var.getBinningNames()) for var in obs.get()]

        values = RooAbsPdf.get_bin_values(pdf, obs, edges)
        assert values.shape == (2, 3)
        np.testing.assert_allclose(values, expected)
        assert [set(var.getBinningNames()) for var in obs.get()] == names


class TestGetGofStats:

    def test_a_binning_name_selects_the_registered_binning(self, gaussian):
        pdf, observables, (x, _, _) = gaussian
        x.setBinning(ROOT.RooBinning(3, np.array([0.0, 4.0, 6.0, 10.0])), "coarse")
        data = pdf.generate(observables, 200)
        by_name = RooAbsPdf.get_gof_stats(pdf, data, binning="coarse")
        by_edges = RooAbsPdf.get_gof_stats(pdf, data, binning=[0.0, 4.0, 6.0, 10.0])
        assert by_name["nbins"] == 3
        assert by_name["chi2"] == pytest.approx(by_edges["chi2"])


class TestGetAsimovDataset:

    @pytest.mark.parametrize("method", ["baseline", "legacy"])
    def test_a_single_channel_pdf_matches_its_one_category_simultaneous(self, method):
        x = ROOT.RooRealVar("x", "x", 0.0, 10.0)
        x.setBins(10)
        mean = ROOT.RooRealVar("mean", "mean", 5.0)
        sigma = ROOT.RooRealVar("sigma", "sigma", 1.5)
        gauss = ROOT.RooGaussian("gauss", "gauss", x, mean, sigma)
        nsig = ROOT.RooRealVar("nsig", "nsig", 100.0)
        pdf = ROOT.RooExtendPdf("pdf", "pdf", gauss, nsig)
        channel = ROOT.RooCategory("channel", "channel")
        channel.defineType("SR", 0)
        simpdf = ROOT.RooSimultaneous("simpdf", "simpdf", channel)
        simpdf.addPdf(pdf, "SR")
        observables = ROOT.RooArgSet(x)

        single = RooAbsPdf.get_asimov_dataset(
            pdf, observables, dataset_name="asimov", method=method
        )
        simultaneous = RooAbsPdf.get_asimov_dataset(simpdf, observables, method=method)

        assert single.GetName() == "asimov"
        single_data = RooDataSet.to_numpy(single)
        simultaneous_data = RooDataSet.to_numpy(simultaneous)
        np.testing.assert_allclose(single_data["x"], simultaneous_data["x"])
        np.testing.assert_allclose(single_data["weight"], simultaneous_data["weight"])
