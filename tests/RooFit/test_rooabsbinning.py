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
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def uniform_binning() -> Binning:
    return Binning(10, (0.0, 1.0))


@pytest.fixture
def nonuniform_binning() -> Binning:
    return Binning(np.array([0.0, 0.1, 0.3, 0.6, 1.0]))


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

class TestRooAbsBinningCreate:

    # --- From Binning object ---

    def test_uniform_binning_returns_roo_uniform_binning(self, uniform_binning):
        from quickstats.interface.root.RooAbsBinning import RooAbsBinning
        rb = RooAbsBinning.create(uniform_binning)
        assert isinstance(rb, ROOT.RooUniformBinning)

    def test_nonuniform_binning_returns_roo_binning(self, nonuniform_binning):
        from quickstats.interface.root.RooAbsBinning import RooAbsBinning
        rb = RooAbsBinning.create(nonuniform_binning)
        assert isinstance(rb, ROOT.RooBinning)

    def test_uniform_binning_nbins(self, uniform_binning):
        from quickstats.interface.root.RooAbsBinning import RooAbsBinning
        rb = RooAbsBinning.create(uniform_binning)
        assert rb.numBins() == uniform_binning.nbins

    def test_nonuniform_binning_nbins(self, nonuniform_binning):
        from quickstats.interface.root.RooAbsBinning import RooAbsBinning
        rb = RooAbsBinning.create(nonuniform_binning)
        assert rb.numBins() == nonuniform_binning.nbins

    def test_uniform_binning_edges(self, uniform_binning):
        from quickstats.interface.root.RooAbsBinning import RooAbsBinning
        rb = RooAbsBinning.create(uniform_binning)
        assert np.allclose(_edges_from_root_binning(rb), uniform_binning.bin_edges)

    def test_nonuniform_binning_edges(self, nonuniform_binning):
        from quickstats.interface.root.RooAbsBinning import RooAbsBinning
        rb = RooAbsBinning.create(nonuniform_binning)
        assert np.allclose(_edges_from_root_binning(rb), nonuniform_binning.bin_edges)

    def test_uniform_binning_range(self, uniform_binning):
        from quickstats.interface.root.RooAbsBinning import RooAbsBinning
        rb = RooAbsBinning.create(uniform_binning)
        lo, hi = uniform_binning.bin_range
        assert rb.lowBound() == pytest.approx(lo)
        assert rb.highBound() == pytest.approx(hi)

    # --- From raw array-like ---

    def test_accepts_numpy_array(self):
        from quickstats.interface.root.RooAbsBinning import RooAbsBinning
        edges = np.linspace(0.0, 1.0, 11)
        rb = RooAbsBinning.create(edges)
        assert rb.numBins() == 10

    def test_accepts_list_of_edges(self):
        from quickstats.interface.root.RooAbsBinning import RooAbsBinning
        rb = RooAbsBinning.create([0.0, 0.5, 1.0])
        assert rb.numBins() == 2

    # --- From bin_range + nbins ---

    def test_bin_range_and_nbins_returns_roo_uniform_binning(self):
        from quickstats.interface.root.RooAbsBinning import RooAbsBinning
        rb = RooAbsBinning.create(bin_range=(0.0, 1.0), nbins=5)
        assert isinstance(rb, ROOT.RooUniformBinning)

    def test_bin_range_and_nbins_nbins(self):
        from quickstats.interface.root.RooAbsBinning import RooAbsBinning
        rb = RooAbsBinning.create(bin_range=(0.0, 1.0), nbins=5)
        assert rb.numBins() == 5

    def test_bin_range_and_nbins_bounds(self):
        from quickstats.interface.root.RooAbsBinning import RooAbsBinning
        rb = RooAbsBinning.create(bin_range=(2.0, 8.0), nbins=6)
        assert rb.lowBound()  == pytest.approx(2.0)
        assert rb.highBound() == pytest.approx(8.0)

    def test_bin_range_as_range_object(self):
        from quickstats.interface.root.RooAbsBinning import RooAbsBinning
        rb = RooAbsBinning.create(bin_range=Range(0.0, 1.0), nbins=4)
        assert rb.numBins() == 4

    # --- Name parameter ---

    def test_name_is_assigned(self, uniform_binning):
        from quickstats.interface.root.RooAbsBinning import RooAbsBinning
        rb = RooAbsBinning.create(uniform_binning, name="mybinning")
        assert rb.GetName() == "mybinning"

    def test_no_name_does_not_raise(self, uniform_binning):
        from quickstats.interface.root.RooAbsBinning import RooAbsBinning
        rb = RooAbsBinning.create(uniform_binning)
        assert rb is not None

    # --- Error cases ---

    def test_no_args_raises(self):
        from quickstats.interface.root.RooAbsBinning import RooAbsBinning
        with pytest.raises(ValueError, match="binning"):
            RooAbsBinning.create()

    def test_bin_range_without_nbins_raises(self):
        from quickstats.interface.root.RooAbsBinning import RooAbsBinning
        with pytest.raises(ValueError, match="nbins"):
            RooAbsBinning.create(bin_range=(0.0, 1.0))

    def test_nbins_without_bin_range_raises(self):
        from quickstats.interface.root.RooAbsBinning import RooAbsBinning
        with pytest.raises(ValueError, match="bin_range"):
            RooAbsBinning.create(nbins=10)
