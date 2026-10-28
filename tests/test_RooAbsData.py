"""Tests for the RooAbsData helpers in quickstats.interface.root."""
import gc
import types

import pytest

from quickstats.interface.root import RooAbsData

ROOT = pytest.importorskip("ROOT", reason="ROOT is not available in this environment")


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
