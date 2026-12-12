"""
Tests for quickstats/interface/root/RooAbsPdf.py
"""

from __future__ import annotations

import numpy as np
import pytest

from quickstats.concepts import Binning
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
