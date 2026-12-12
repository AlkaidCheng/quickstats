"""
Tests for quickstats/interface/root/RooAbsData.py
"""

from __future__ import annotations

import gc
import types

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


@pytest.fixture
def channel_data():
    """A dataset over the categories SR, CR and VR, defined in that order,
    with two, one and no entries, and its category."""
    x = ROOT.RooRealVar("x", "", 0, 10)
    channel = ROOT.RooCategory("channel", "")
    for label in ("SR", "CR", "VR"):
        channel.defineType(label)
    data = ROOT.RooDataSet("obsData", "", ROOT.RooArgSet(x, channel))
    for label, value in (("SR", 1.0), ("SR", 2.0), ("CR", 3.0)):
        channel.setLabel(label)
        x.setVal(value)
        data.add(ROOT.RooArgSet(x, channel))
    return data, channel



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


class TestSplit:
    """A dataset splits into one dataset per category label, which stays
    usable after the result of ROOT's split is gone."""

    def test_every_label_maps_to_its_dataset(self, channel_data):
        data, channel = channel_data
        datasets = RooAbsData.split(data, channel)
        assert {label: dataset.numEntries() for label, dataset in datasets.items()} == \
               {'SR': 2, 'CR': 1, 'VR': 0}
        assert all(label == dataset.GetName() for label, dataset in datasets.items())

    def test_the_datasets_outlive_the_split_result(self, channel_data):
        data, channel = channel_data
        datasets = RooAbsData.split(data, channel)
        gc.collect()
        assert datasets['SR'].sumEntries() == 2.0

    def test_a_tlist_result_is_split_the_same_way(self, channel_data):
        """Before ROOT 6.38, split returns its datasets in a TList that owns
        none of them."""
        data, channel = channel_data
        tlist = ROOT.TList()
        for label in ("SR", "CR", "VR"):
            dataset = ROOT.RooDataSet(label, "", data.get())
            ROOT.SetOwnership(dataset, False)
            tlist.Add(dataset)
        stand_in = types.SimpleNamespace(split=lambda category, empty: tlist)
        datasets = RooAbsData.split(stand_in, channel)
        assert sorted(datasets) == ['CR', 'SR', 'VR']
