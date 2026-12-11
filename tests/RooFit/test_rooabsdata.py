"""
Tests for quickstats/interface/root/RooAbsData.py
"""

from __future__ import annotations

import numpy as np
import pytest

from quickstats.interface.root import TH1, TH2
from quickstats.interface.root.RooAbsData import RooAbsData
from quickstats.interface.root.TH3 import TH3

ROOT = pytest.importorskip("ROOT", reason="ROOT is not available in this environment")


@pytest.fixture
def dataset():
    x = ROOT.RooRealVar("x", "x", 0.0, 4.0)
    y = ROOT.RooRealVar("y", "y", 0.0, 2.0)
    z = ROOT.RooRealVar("z", "z", 0.0, 1.0)
    observables = ROOT.RooArgSet(x, y, z)
    data = ROOT.RooDataSet("data", "data", observables)
    for x_value, y_value, z_value in [(0.5, 0.5, 0.2), (1.5, 0.5, 0.2), (1.5, 1.5, 0.7), (3.5, 1.5, 0.7)]:
        x.setVal(x_value)
        y.setVal(y_value)
        z.setVal(z_value)
        data.add(observables)
    return data, (x, y, z)


class TestCreateHistogram:

    def test_one_observable_gives_a_th1(self, dataset):
        data, (x, _, _) = dataset
        histogram = RooAbsData.create_histogram(data, "h1", x, ROOT.RooFit.Binning(4))
        assert isinstance(histogram, TH1)
        np.testing.assert_array_equal(histogram.bin_content, [1, 2, 0, 1])

    def test_two_observables_give_a_th2(self, dataset):
        data, (x, y, _) = dataset
        histogram = RooAbsData.create_histogram(
            data, "h2", x, ROOT.RooFit.Binning(4), ROOT.RooFit.YVar(y, ROOT.RooFit.Binning(2))
        )
        assert isinstance(histogram, TH2)
        np.testing.assert_array_equal(histogram.bin_content, [[1, 1, 0, 0], [0, 1, 0, 1]])

    def test_three_observables_give_a_th3(self, dataset):
        data, (x, y, z) = dataset
        histogram = RooAbsData.create_histogram(
            data,
            "h3",
            x,
            ROOT.RooFit.Binning(4),
            ROOT.RooFit.YVar(y, ROOT.RooFit.Binning(2)),
            ROOT.RooFit.ZVar(z, ROOT.RooFit.Binning(2)),
        )
        assert isinstance(histogram, TH3)
        np.testing.assert_array_equal(
            histogram.bin_content,
            [[[1, 1, 0, 0], [0, 0, 0, 0]], [[0, 0, 0, 0], [0, 1, 0, 1]]],
        )
