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


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def rng() -> np.random.Generator:
    return np.random.default_rng(_SEED)


@pytest.fixture(scope="module")
def x_obs() -> "ROOT.RooRealVar":
    x = ROOT.RooRealVar("x_ds", "x", 0.5, _UNIFORM_LO, _UNIFORM_HI)
    ROOT.SetOwnership(x, False)
    return x


@pytest.fixture(scope="module")
def x_obs_2d() -> tuple["ROOT.RooRealVar", "ROOT.RooRealVar"]:
    x = ROOT.RooRealVar("x_2d_ds", "x", 0.5, _UNIFORM_LO, _UNIFORM_HI)
    y = ROOT.RooRealVar("y_2d_ds", "y", 0.5, _UNIFORM_LO, _UNIFORM_HI)
    ROOT.SetOwnership(x, False)
    ROOT.SetOwnership(y, False)
    return x, y


@pytest.fixture(scope="module")
def dataset_1d(x_obs, rng) -> "ROOT.RooDataSet":
    data_points = rng.uniform(_UNIFORM_LO, _UNIFORM_HI, _N_EVENTS)
    ds = ROOT.RooDataSet.from_numpy(
        {"x_ds": data_points}, ROOT.RooArgSet(x_obs)
    )
    return ds


@pytest.fixture(scope="module")
def dataset_2d(x_obs_2d, rng) -> "ROOT.RooDataSet":
    x, y = x_obs_2d
    data = {
        "x_2d_ds": rng.uniform(_UNIFORM_LO, _UNIFORM_HI, _N_EVENTS),
        "y_2d_ds": rng.uniform(_UNIFORM_LO, _UNIFORM_HI, _N_EVENTS),
    }
    ds = ROOT.RooDataSet.from_numpy(data, ROOT.RooArgSet(x, y))
    return ds


@pytest.fixture(scope="module")
def uniform_binning() -> Binning:
    return Binning(_UNIFORM_NBINS, (_UNIFORM_LO, _UNIFORM_HI))


@pytest.fixture(scope="module")
def nonuniform_binning() -> Binning:
    return Binning(_NONUNIFORM_EDGES)


@pytest.fixture(scope="module")
def named_binning(x_obs, nonuniform_binning) -> str:
    """Register a named binning on x_obs and return its name."""
    from quickstats.interface.root.RooAbsBinning import RooAbsBinning
    rbinning = RooAbsBinning.create(nonuniform_binning)
    x_obs.setBinning(rbinning, "test_named_binning")
    return "test_named_binning"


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

    def test_returns_roo_datahist(self, dataset_1d):
        from quickstats.interface.root.RooDataSet import RooDataSet
        dh = RooDataSet.to_RooDataHist(dataset_1d)
        assert isinstance(dh, ROOT.RooDataHist)

    def test_preserves_total_entries(self, dataset_1d):
        from quickstats.interface.root.RooDataSet import RooDataSet
        dh = RooDataSet.to_RooDataHist(dataset_1d)
        assert _total_entries(dh) == pytest.approx(dataset_1d.sumEntries())

    def test_default_name(self, dataset_1d):
        from quickstats.interface.root.RooDataSet import RooDataSet
        dh = RooDataSet.to_RooDataHist(dataset_1d)
        assert dh.GetName() == dataset_1d.GetName()

    def test_custom_name_and_title(self, dataset_1d):
        from quickstats.interface.root.RooDataSet import RooDataSet
        dh = RooDataSet.to_RooDataHist(dataset_1d, name="myname", title="mytitle")
        assert dh.GetName()  == "myname"
        assert dh.GetTitle() == "mytitle"

    def test_title_defaults_to_name(self, dataset_1d):
        from quickstats.interface.root.RooDataSet import RooDataSet
        dh = RooDataSet.to_RooDataHist(dataset_1d, name="onlyname")
        assert dh.GetTitle() == "onlyname"


class TestToRooDataHistBinningObject:
    """Passing a Binning object applies it to the observable."""

    def test_nonuniform_binning_object_nbins(self, dataset_1d, nonuniform_binning):
        from quickstats.interface.root.RooDataSet import RooDataSet
        dh = RooDataSet.to_RooDataHist(dataset_1d, nonuniform_binning)
        assert dh.numEntries() == nonuniform_binning.nbins

    def test_nonuniform_binning_object_edges(self, dataset_1d, nonuniform_binning):
        from quickstats.interface.root.RooDataSet import RooDataSet
        dh = RooDataSet.to_RooDataHist(dataset_1d, nonuniform_binning)
        assert np.allclose(_bin_edges_from_datahist(dh), nonuniform_binning.bin_edges)

    def test_uniform_binning_object_nbins(self, dataset_1d, uniform_binning):
        from quickstats.interface.root.RooDataSet import RooDataSet
        dh = RooDataSet.to_RooDataHist(dataset_1d, uniform_binning)
        assert dh.numEntries() == uniform_binning.nbins

    def test_preserves_total_entries(self, dataset_1d, nonuniform_binning):
        from quickstats.interface.root.RooDataSet import RooDataSet
        dh = RooDataSet.to_RooDataHist(dataset_1d, nonuniform_binning)
        assert _total_entries(dh) == pytest.approx(dataset_1d.sumEntries())


class TestToRooDataHistNumpyArray:
    """Passing a numpy array of bin edges is equivalent to passing a Binning."""

    def test_numpy_array_edges_match(self, dataset_1d, nonuniform_binning):
        from quickstats.interface.root.RooDataSet import RooDataSet
        dh = RooDataSet.to_RooDataHist(dataset_1d, nonuniform_binning.bin_edges)
        assert np.allclose(_bin_edges_from_datahist(dh), nonuniform_binning.bin_edges)

    def test_numpy_array_nbins(self, dataset_1d, nonuniform_binning):
        from quickstats.interface.root.RooDataSet import RooDataSet
        dh = RooDataSet.to_RooDataHist(dataset_1d, nonuniform_binning.bin_edges)
        assert dh.numEntries() == nonuniform_binning.nbins

    def test_numpy_array_matches_binning_object(self, dataset_1d, nonuniform_binning):
        from quickstats.interface.root.RooDataSet import RooDataSet
        dh_arr     = RooDataSet.to_RooDataHist(dataset_1d, nonuniform_binning.bin_edges)
        dh_binning = RooDataSet.to_RooDataHist(dataset_1d, nonuniform_binning)
        arr     = _bin_edges_from_datahist(dh_arr)
        binning = _bin_edges_from_datahist(dh_binning)
        assert np.allclose(arr, binning)


class TestToRooDataHistEdgeList:
    """Passing a plain Python list of floats is treated as bin edges."""

    def test_list_edges_match(self, dataset_1d, nonuniform_binning):
        from quickstats.interface.root.RooDataSet import RooDataSet
        edge_list = nonuniform_binning.bin_edges.tolist()
        dh = RooDataSet.to_RooDataHist(dataset_1d, edge_list)
        assert np.allclose(_bin_edges_from_datahist(dh), nonuniform_binning.bin_edges)

    def test_list_nbins(self, dataset_1d, nonuniform_binning):
        from quickstats.interface.root.RooDataSet import RooDataSet
        dh = RooDataSet.to_RooDataHist(dataset_1d, nonuniform_binning.bin_edges.tolist())
        assert dh.numEntries() == nonuniform_binning.nbins

    def test_list_matches_numpy_array(self, dataset_1d, nonuniform_binning):
        from quickstats.interface.root.RooDataSet import RooDataSet
        dh_list = RooDataSet.to_RooDataHist(
            dataset_1d, nonuniform_binning.bin_edges.tolist()
        )
        dh_arr  = RooDataSet.to_RooDataHist(dataset_1d, nonuniform_binning.bin_edges)
        assert np.allclose(
            _bin_edges_from_datahist(dh_list),
            _bin_edges_from_datahist(dh_arr),
        )


class TestToRooDataHistNamedBinning:
    """Passing a string uses a pre-registered named binning."""

    def test_named_binning_nbins(self, dataset_1d, named_binning, nonuniform_binning):
        from quickstats.interface.root.RooDataSet import RooDataSet
        dh = RooDataSet.to_RooDataHist(dataset_1d, named_binning)
        assert dh.numEntries() == nonuniform_binning.nbins

    def test_named_binning_edges(self, dataset_1d, named_binning, nonuniform_binning):
        from quickstats.interface.root.RooDataSet import RooDataSet
        dh = RooDataSet.to_RooDataHist(dataset_1d, named_binning)
        assert np.allclose(_bin_edges_from_datahist(dh), nonuniform_binning.bin_edges)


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
        with pytest.raises(ValueError, match="number of observables"):
            RooDataSet.to_RooDataHist(
                dataset_2d,
                [nonuniform_binning, nonuniform_binning, nonuniform_binning],
            )
