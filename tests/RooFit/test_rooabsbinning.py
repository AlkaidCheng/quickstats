"""
Tests for quickstats/interface/root/RooAbsBinning.py

Run with:  pytest tests/interface/root/test_roo_abs_binning.py -v
"""

from __future__ import annotations

import numpy as np
import pytest

from quickstats.concepts import Binning, Range

ROOT = pytest.importorskip("ROOT", reason="ROOT is not available in this environment")


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_UNIFORM_EDGES    = np.linspace(0.0, 1.0, 11)
_NONUNIFORM_EDGES = np.array([0.0, 0.1, 0.3, 0.6, 1.0])


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def uniform_binning() -> Binning:
    return Binning(10, (0.0, 1.0))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _edges_from_root_binning(rb: "ROOT.RooAbsBinning") -> np.ndarray:
    """Extract bin edges from a ROOT RooAbsBinning as a numpy array."""
    from quickstats.interface.cppyy.vectorize import view_to_array
    return view_to_array(rb.array(), rb.numBoundaries())


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

CREATE_SPECS = [
    pytest.param({"binning": Binning(10, (0.0, 1.0))}, ROOT.RooUniformBinning,
                 _UNIFORM_EDGES, id="uniform_binning_object"),
    pytest.param({"binning": Binning(_NONUNIFORM_EDGES)}, ROOT.RooBinning,
                 _NONUNIFORM_EDGES, id="nonuniform_binning_object"),
    pytest.param({"binning": _UNIFORM_EDGES}, ROOT.RooAbsBinning,
                 _UNIFORM_EDGES, id="numpy_edges"),
    pytest.param({"binning": [0.0, 0.5, 1.0]}, ROOT.RooAbsBinning,
                 np.array([0.0, 0.5, 1.0]), id="list_of_edges"),
    pytest.param({"bin_range": (0.0, 1.0), "nbins": 5}, ROOT.RooUniformBinning,
                 np.linspace(0.0, 1.0, 6), id="bin_range_and_nbins"),
    pytest.param({"bin_range": Range(0.0, 1.0), "nbins": 4}, ROOT.RooUniformBinning,
                 np.linspace(0.0, 1.0, 5), id="range_object_and_nbins"),
    pytest.param({"bin_range": (2.0, 8.0), "nbins": 6}, ROOT.RooUniformBinning,
                 np.linspace(2.0, 8.0, 7), id="offset_bin_range"),
]


@pytest.mark.parametrize("kwargs, expected_type, expected_edges", CREATE_SPECS)
def test_create_from_every_spelling(kwargs, expected_type, expected_edges):
    """Each accepted specification gives a ROOT binning with the stated type, bin count, edges and bounds."""
    from quickstats.interface.root.RooAbsBinning import RooAbsBinning
    rb = RooAbsBinning.create(**kwargs)
    assert isinstance(rb, expected_type)
    assert rb.numBins() == len(expected_edges) - 1
    assert np.allclose(_edges_from_root_binning(rb), expected_edges)
    assert rb.lowBound()  == pytest.approx(expected_edges[0])
    assert rb.highBound() == pytest.approx(expected_edges[-1])


def test_name_is_assigned(uniform_binning):
    from quickstats.interface.root.RooAbsBinning import RooAbsBinning
    rb = RooAbsBinning.create(uniform_binning, name="mybinning")
    assert rb.GetName() == "mybinning"


def test_no_name_does_not_raise(uniform_binning):
    from quickstats.interface.root.RooAbsBinning import RooAbsBinning
    rb = RooAbsBinning.create(uniform_binning)
    assert rb is not None


INCOMPLETE_SPECS = [
    pytest.param({}, "binning", id="no_arguments"),
    pytest.param({"bin_range": (0.0, 1.0)}, "nbins", id="bin_range_without_nbins"),
    pytest.param({"nbins": 10}, "bin_range", id="nbins_without_bin_range"),
]


@pytest.mark.parametrize("kwargs, match", INCOMPLETE_SPECS)
def test_incomplete_specifications_are_refused(kwargs, match):
    """An incomplete specification raises ValueError naming the missing argument."""
    from quickstats.interface.root.RooAbsBinning import RooAbsBinning
    with pytest.raises(ValueError, match=match):
        RooAbsBinning.create(**kwargs)


class TestToBinning:
    """to_binning converts a ROOT binning back into a Binning."""

    ROUND_TRIP_SPECS = [
        pytest.param(Binning(10, (0.0, 1.0)), id="uniform"),
        pytest.param(Binning(_NONUNIFORM_EDGES), id="nonuniform"),
        pytest.param(Binning(6, (2.0, 8.0)), id="offset_uniform"),
    ]

    @pytest.mark.parametrize("binning", ROUND_TRIP_SPECS)
    def test_round_trip_preserves_the_binning(self, binning):
        """A Binning converted to a ROOT binning and back compares equal to the original."""
        from quickstats.interface.root.RooAbsBinning import RooAbsBinning
        assert RooAbsBinning.to_binning(RooAbsBinning.create(binning)) == binning

    def test_returns_a_binning(self, uniform_binning):
        """The conversion returns a quickstats Binning."""
        from quickstats.interface.root.RooAbsBinning import RooAbsBinning
        binning = RooAbsBinning.to_binning(RooAbsBinning.create(uniform_binning))
        assert isinstance(binning, Binning)

    def test_edges_match_the_root_binning(self):
        """The bin count and edges are read off the ROOT binning."""
        from quickstats.interface.root.RooAbsBinning import RooAbsBinning
        rb = ROOT.RooBinning(len(_NONUNIFORM_EDGES) - 1, _NONUNIFORM_EDGES)
        binning = RooAbsBinning.to_binning(rb)
        assert binning.nbins == len(_NONUNIFORM_EDGES) - 1
        assert np.allclose(binning.bin_edges, _NONUNIFORM_EDGES)

    def test_a_uniform_root_binning_is_reported_as_uniform(self):
        """A RooUniformBinning converts to a uniform Binning with the same bin count."""
        from quickstats.interface.root.RooAbsBinning import RooAbsBinning
        binning = RooAbsBinning.to_binning(ROOT.RooUniformBinning(0.0, 1.0, 10))
        assert binning.is_uniform()
        assert binning.nbins == 10
