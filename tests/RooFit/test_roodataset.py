"""
Tests for RooDataSet interface.

Run with:  pytest tests/interface/root/test_roodataset.py -v
"""

from __future__ import annotations

import numpy as np
import pytest

from quickstats.concepts import Binning

ROOT = pytest.importorskip("ROOT", reason="ROOT is not available in this environment")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_N_EVENTS       = 1000
_SEED           = 42
_UNIFORM_NBINS  = 10
_UNIFORM_LO     = 0.0
_UNIFORM_HI     = 1.0
_NONUNIFORM_EDGES = np.array([0.0, 0.1, 0.3, 0.6, 1.0])
_WEIGHT         = 2.0
_NAMED_BINNING  = "test_named_binning"


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def rng() -> np.random.Generator:
    return np.random.default_rng(_SEED)


@pytest.fixture
def x_obs() -> "ROOT.RooRealVar":
    x = ROOT.RooRealVar("x_ds", "x", 0.5, _UNIFORM_LO, _UNIFORM_HI)
    ROOT.SetOwnership(x, False)
    return x


@pytest.fixture
def x_obs_2d() -> tuple["ROOT.RooRealVar", "ROOT.RooRealVar"]:
    x = ROOT.RooRealVar("x_2d_ds", "x", 0.5, _UNIFORM_LO, _UNIFORM_HI)
    y = ROOT.RooRealVar("y_2d_ds", "y", 0.5, _UNIFORM_LO, _UNIFORM_HI)
    ROOT.SetOwnership(x, False)
    ROOT.SetOwnership(y, False)
    return x, y


@pytest.fixture
def dataset_1d(x_obs, rng) -> "ROOT.RooDataSet":
    data_points = rng.uniform(_UNIFORM_LO, _UNIFORM_HI, _N_EVENTS)
    ds = ROOT.RooDataSet.from_numpy(
        {"x_ds": data_points}, ROOT.RooArgSet(x_obs)
    )
    return ds


@pytest.fixture
def dataset_2d(x_obs_2d, rng) -> "ROOT.RooDataSet":
    x, y = x_obs_2d
    data = {
        "x_2d_ds": rng.uniform(_UNIFORM_LO, _UNIFORM_HI, _N_EVENTS),
        "y_2d_ds": rng.uniform(_UNIFORM_LO, _UNIFORM_HI, _N_EVENTS),
    }
    ds = ROOT.RooDataSet.from_numpy(data, ROOT.RooArgSet(x, y))
    return ds


@pytest.fixture
def weighted_dataset_1d(x_obs, rng) -> "ROOT.RooDataSet":
    """A dataset whose every entry carries a weight of two."""
    weight = ROOT.RooRealVar("w_ds", "w", 1.0, 0.0, 10.0)
    ROOT.SetOwnership(weight, False)
    variables = ROOT.RooArgSet(x_obs, weight)
    ds = ROOT.RooDataSet("wds", "wds", variables, ROOT.RooFit.WeightVar(weight))
    for value in rng.uniform(_UNIFORM_LO, _UNIFORM_HI, _N_EVENTS):
        x_obs.setVal(float(value))
        ds.add(ROOT.RooArgSet(x_obs), _WEIGHT)
    return ds


@pytest.fixture(scope="module")
def uniform_binning() -> Binning:
    return Binning(_UNIFORM_NBINS, (_UNIFORM_LO, _UNIFORM_HI))


@pytest.fixture(scope="module")
def nonuniform_binning() -> Binning:
    return Binning(_NONUNIFORM_EDGES)


@pytest.fixture
def named_binning(x_obs, nonuniform_binning) -> str:
    """Register a named binning on x_obs and return its name."""
    from quickstats.interface.root.RooAbsBinning import RooAbsBinning
    rbinning = RooAbsBinning.create(nonuniform_binning)
    x_obs.setBinning(rbinning, _NAMED_BINNING)
    return _NAMED_BINNING


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _bin_edges_from_datahist(dh: "ROOT.RooDataHist") -> np.ndarray:
    """Extract the bin edges of the first observable from a RooDataHist."""
    obs    = dh.get()
    obs_var = obs.first()
    binning = obs_var.getBinning()
    from quickstats.interface.cppyy.vectorize import view_to_array
    return view_to_array(binning.array(), binning.numBoundaries())


def _total_entries(dh: "ROOT.RooDataHist") -> float:
    return dh.sumEntries()


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestToRooDataHistNoBinning:
    """binning=None delegates to binnedClone with the observable's default binning."""

    NAMING_SPECS = [
        pytest.param({}, None, None, id="defaults_to_the_dataset_name"),
        pytest.param({"name": "myname", "title": "mytitle"}, "myname", "mytitle",
                     id="explicit_name_and_title"),
        pytest.param({"name": "onlyname"}, "onlyname", "onlyname",
                     id="title_defaults_to_name"),
    ]

    def test_returns_roo_datahist(self, dataset_1d):
        from quickstats.interface.root.RooDataSet import RooDataSet
        dh = RooDataSet.to_RooDataHist(dataset_1d)
        assert isinstance(dh, ROOT.RooDataHist)

    def test_preserves_total_entries(self, dataset_1d):
        from quickstats.interface.root.RooDataSet import RooDataSet
        dh = RooDataSet.to_RooDataHist(dataset_1d)
        assert _total_entries(dh) == pytest.approx(dataset_1d.sumEntries())

    @pytest.mark.parametrize("kwargs, expected_name, expected_title", NAMING_SPECS)
    def test_naming(self, dataset_1d, kwargs, expected_name, expected_title):
        """The name falls back to the dataset name and the title to the name."""
        from quickstats.interface.root.RooDataSet import RooDataSet
        dh = RooDataSet.to_RooDataHist(dataset_1d, **kwargs)
        assert dh.GetName()  == (expected_name or dataset_1d.GetName())
        assert dh.GetTitle() == (expected_title or dataset_1d.GetName())


class TestToRooDataHistBinningSpellings:
    """A Binning, an array, list or tuple of edges and a registered binning name select the same binning."""

    SPELLING_SPECS = [
        pytest.param(lambda binning, name: binning, id="binning_object"),
        pytest.param(lambda binning, name: binning.bin_edges, id="numpy_edges"),
        pytest.param(lambda binning, name: binning.bin_edges.tolist(), id="edge_list"),
        pytest.param(lambda binning, name: tuple(binning.bin_edges.tolist()), id="edge_tuple"),
        pytest.param(lambda binning, name: name, id="named_binning"),
    ]

    @pytest.mark.parametrize("as_argument", SPELLING_SPECS)
    def test_every_spelling_gives_the_same_binning(
        self, dataset_1d, nonuniform_binning, named_binning, as_argument
    ):
        """Every spelling of the same non-uniform binning gives the same bin count and edges."""
        from quickstats.interface.root.RooDataSet import RooDataSet
        binning = as_argument(nonuniform_binning, named_binning)
        dh = RooDataSet.to_RooDataHist(dataset_1d, binning)
        assert dh.numEntries() == nonuniform_binning.nbins
        assert np.allclose(_bin_edges_from_datahist(dh), nonuniform_binning.bin_edges)

    def test_uniform_binning_object_nbins(self, dataset_1d, uniform_binning):
        from quickstats.interface.root.RooDataSet import RooDataSet
        dh = RooDataSet.to_RooDataHist(dataset_1d, uniform_binning)
        assert dh.numEntries() == uniform_binning.nbins

    def test_a_number_of_bins_divides_the_observable_range(self, dataset_1d, uniform_binning):
        from quickstats.interface.root.RooDataSet import RooDataSet
        dh = RooDataSet.to_RooDataHist(dataset_1d, uniform_binning.nbins)
        assert np.allclose(_bin_edges_from_datahist(dh), uniform_binning.bin_edges)

    def test_preserves_total_entries(self, dataset_1d, nonuniform_binning):
        from quickstats.interface.root.RooDataSet import RooDataSet
        dh = RooDataSet.to_RooDataHist(dataset_1d, nonuniform_binning)
        assert _total_entries(dh) == pytest.approx(dataset_1d.sumEntries())


class TestToRooDataHistWeighted:
    """Binning a weighted dataset preserves its weight total."""

    def test_the_weighted_sum_survives_the_binning(
        self, weighted_dataset_1d, nonuniform_binning
    ):
        """A non-uniform binning redistributes the entries but keeps the weight total."""
        from quickstats.interface.root.RooDataSet import RooDataSet
        dh = RooDataSet.to_RooDataHist(weighted_dataset_1d, nonuniform_binning)
        assert weighted_dataset_1d.sumEntries() == pytest.approx(_WEIGHT * _N_EVENTS)
        assert _total_entries(dh) == pytest.approx(_WEIGHT * _N_EVENTS)
        assert dh.numEntries() == nonuniform_binning.nbins

    def test_the_weighted_sum_survives_the_default_binning(self, weighted_dataset_1d):
        """The weight total also survives the binnedClone path."""
        from quickstats.interface.root.RooDataSet import RooDataSet
        dh = RooDataSet.to_RooDataHist(weighted_dataset_1d)
        assert _total_entries(dh) == pytest.approx(_WEIGHT * _N_EVENTS)


class TestToRooDataHistMultiObservable:
    """Multi-observable datasets with list-of-binnings specification."""

    def test_single_binning_broadcast_to_all_obs(
        self, dataset_2d, nonuniform_binning
    ):
        from quickstats.interface.root.RooDataSet import RooDataSet
        dh = RooDataSet.to_RooDataHist(dataset_2d, nonuniform_binning)
        assert isinstance(dh, ROOT.RooDataHist)
        assert dh.numEntries() == nonuniform_binning.nbins ** 2

    def test_per_observable_binning_list(self, dataset_2d, nonuniform_binning, uniform_binning):
        from quickstats.interface.root.RooDataSet import RooDataSet
        dh = RooDataSet.to_RooDataHist(
            dataset_2d, [nonuniform_binning, uniform_binning]
        )
        assert isinstance(dh, ROOT.RooDataHist)
        assert dh.numEntries() == nonuniform_binning.nbins * uniform_binning.nbins

    def test_length_one_list_broadcasts(self, dataset_2d, nonuniform_binning):
        from quickstats.interface.root.RooDataSet import RooDataSet
        dh = RooDataSet.to_RooDataHist(dataset_2d, [nonuniform_binning])
        assert dh.numEntries() == nonuniform_binning.nbins ** 2

    def test_mismatched_binning_list_raises(self, dataset_2d, nonuniform_binning):
        from quickstats.interface.root.RooDataSet import RooDataSet
        with pytest.raises(ValueError, match="one binning per axis"):
            RooDataSet.to_RooDataHist(
                dataset_2d,
                [nonuniform_binning, nonuniform_binning, nonuniform_binning],
            )
