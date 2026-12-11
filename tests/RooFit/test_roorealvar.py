"""
Tests for quickstats/interface/root/RooRealVar.py
"""

from __future__ import annotations

import numpy as np
import pytest

from quickstats.interface.root.RooRealVar import RooRealVar

ROOT = pytest.importorskip("ROOT", reason="ROOT is not available in this environment")


@pytest.fixture
def uniform_var() -> "ROOT.RooRealVar":
    """A variable over [0, 10] with 20 default bins and a named sub-range."""
    var = ROOT.RooRealVar("x", "x", 0.0, 10.0)
    var.setBins(20)
    var.setRange("sub", 2.0, 6.0)
    return var


@pytest.fixture
def nonuniform_var() -> "ROOT.RooRealVar":
    """A variable whose default binning has irregular edges."""
    var = ROOT.RooRealVar("y", "y", 0.0, 10.0)
    edges = np.array([0.0, 1.0, 2.0, 4.0, 7.0, 10.0])
    var.setBinning(ROOT.RooBinning(len(edges) - 1, edges))
    return var


class TestParseBinning:

    def test_default_binning_is_the_variables_own(self, nonuniform_var):
        binning = RooRealVar.parse_binning(nonuniform_var)
        np.testing.assert_allclose(binning.bin_edges, [0.0, 1.0, 2.0, 4.0, 7.0, 10.0])

    def test_nbins_alone_divides_the_range_uniformly(self, nonuniform_var):
        binning = RooRealVar.parse_binning(nonuniform_var, nbins=5)
        np.testing.assert_allclose(binning.bin_edges, np.linspace(0.0, 10.0, 6))

    @pytest.mark.parametrize("bin_range", [(2.0, 6.0), "sub"], ids=["tuple", "named"])
    def test_a_range_keeps_the_nominal_bin_width(self, uniform_var, bin_range):
        binning = RooRealVar.parse_binning(uniform_var, bin_range=bin_range)
        np.testing.assert_allclose(binning.bin_edges, np.linspace(2.0, 6.0, 9))

    def test_explicit_nbins_wins_over_the_nominal_width(self, uniform_var):
        binning = RooRealVar.parse_binning(uniform_var, bin_range=(2.0, 6.0), nbins=4)
        np.testing.assert_allclose(binning.bin_edges, np.linspace(2.0, 6.0, 5))

    def test_an_unknown_named_range_is_refused(self, uniform_var):
        with pytest.raises(RuntimeError, match="does not contain a range named"):
            RooRealVar.parse_binning(uniform_var, bin_range="missing")


class TestNamedRanges:

    def test_each_name_keeps_its_own_range(self):
        named_ranges = {"SR": [5.0, 8.0], "SB": [1.0, 4.0]}
        variable = RooRealVar.create("x", range=[0.0, 10.0], named_ranges=named_ranges).new()
        assert (variable.getMin("SR"), variable.getMax("SR")) == (5.0, 8.0)
        assert (variable.getMin("SB"), variable.getMax("SB")) == (1.0, 4.0)


class TestRangeValidation:

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"range": [10.0, 0.0]},
            {"range": [0.0, 10.0], "value": 11.0},
            {"range": [0.0, 10.0], "named_ranges": {"SR": [8.0, 5.0]}},
            {"range": [0.0, 10.0], "named_ranges": {"SR": [1.0, 2.0, 3.0]}},
        ],
        ids=["reversed-range", "value-outside-range", "reversed-named-range", "three-bounds"],
    )
    def test_an_invalid_range_is_refused(self, kwargs):
        with pytest.raises(ValueError):
            RooRealVar.create("x", **kwargs)

    def test_a_named_range_may_be_unbounded(self):
        variable = RooRealVar.create("x", range=[0.0, 10.0], named_ranges={"all": [-np.inf, np.inf]})
        assert variable.named_ranges == {"all": (-np.inf, np.inf)}
