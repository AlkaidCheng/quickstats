"""
Tests for quickstats/interface/root/RooAbsPdf.py
"""

from __future__ import annotations

import numpy as np
import pytest

from quickstats.interface.root.RooAbsPdf import RooAbsPdf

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

    def test_integer_bin_edges_match_float_edges(self, gaussian):
        pdf, observables, _ = gaussian
        values = RooAbsPdf.get_bin_values(pdf, observables, bin_edges=[0, 4, 6, 10])
        expected = RooAbsPdf.get_bin_values(pdf, observables, bin_edges=[0.0, 4.0, 6.0, 10.0])
        np.testing.assert_allclose(values, expected)
