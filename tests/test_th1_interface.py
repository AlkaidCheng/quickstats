"""Unit tests for quickstats.interface.root.TH1: rebinning a wrapper built
from numpy arrays, repeated in the same process, the rebin helper of
quickstats.maths.histograms that goes through it, and the RDataFrame
histogram model."""
import numpy as np
import pytest

ROOT = pytest.importorskip('ROOT', reason='ROOT is not available in this environment')

from quickstats.interface.root import TH1  # noqa: E402
from quickstats.maths.histograms import rebin_dataset  # noqa: E402


def _wrapper(nbins=12, low=0.0, high=6.0):
    edges = np.linspace(low, high, nbins + 1)
    content = np.arange(1, nbins + 1, dtype=float)
    return TH1.from_numpy_histogram(content, edges, bin_error=np.sqrt(content))


class TestRebin:
    """TH1.rebin merges the bins in place, leaving the content sum intact."""

    def test_rebin_to_a_bin_count(self):
        h = _wrapper(nbins=12)
        total = h.bin_content.sum()
        h.rebin(4)
        assert h.bin_content.shape == (4,)
        assert h.bin_low_edge == pytest.approx(np.linspace(0.0, 6.0, 5))
        assert h.bin_content == pytest.approx([6.0, 15.0, 24.0, 33.0])
        assert h.bin_content.sum() == pytest.approx(total)
        assert h.bin_center == pytest.approx([0.75, 2.25, 3.75, 5.25])
        assert h.bin_width == pytest.approx(np.full(4, 1.5))

    def test_rebin_adds_the_errors_in_quadrature(self):
        h = _wrapper(nbins=12)
        h.rebin(4)
        assert h.bin_error == pytest.approx(np.sqrt([6.0, 15.0, 24.0, 33.0]))

    def test_rebin_to_explicit_edges(self):
        h = _wrapper(nbins=12)
        edges = np.array([0.0, 1.0, 3.0, 6.0])
        h.rebin(edges)
        assert h.bin_low_edge == pytest.approx(edges)
        assert h.bin_content == pytest.approx([3.0, 18.0, 57.0])

    def test_rebin_twice_in_a_row(self):
        h = _wrapper(nbins=12)
        total = h.bin_content.sum()
        h.rebin(6)
        assert h.bin_content.shape == (6,)
        assert h.bin_content.sum() == pytest.approx(total)
        h.rebin(2)
        assert h.bin_content.shape == (2,)
        assert h.bin_low_edge == pytest.approx([0.0, 3.0, 6.0])
        assert h.bin_content == pytest.approx([21.0, 57.0])
        assert h.bin_content.sum() == pytest.approx(total)

    def test_rebinning_several_wrappers_in_one_process(self):
        for nbins in (2, 3, 4, 6):
            h = _wrapper(nbins=12)
            total = h.bin_content.sum()
            h.rebin(nbins)
            assert h.bin_content.shape == (nbins,)
            assert h.bin_content.sum() == pytest.approx(total)

    def test_rebin_leaves_no_histogram_in_the_root_directory(self):
        def temporaries():
            return [o.GetName() for o in ROOT.gDirectory.GetList()
                    if o.GetName() in ('temp', 'temp_2')]
        for _ in range(5):
            h = _wrapper(nbins=12)
            h.rebin(4)
        assert temporaries() == []


class TestRebinDatasetHelper:
    """quickstats.maths.histograms.rebin_dataset rebins bin centres and
    contents through the TH1 wrapper."""

    def test_rebin_dataset(self):
        x = np.linspace(0.25, 5.75, 12)
        y = np.arange(1, 13, dtype=float)
        x_new, y_new = rebin_dataset(x, y, 4)
        assert x_new == pytest.approx([0.75, 2.25, 3.75, 5.25])
        assert y_new == pytest.approx([6.0, 15.0, 24.0, 33.0])
        assert y_new.sum() == pytest.approx(y.sum())

    def test_rebin_dataset_twice_in_a_row(self):
        x = np.linspace(0.25, 5.75, 12)
        y = np.arange(1, 13, dtype=float)
        x1, y1 = rebin_dataset(x, y, 6)
        x2, y2 = rebin_dataset(x1, y1, 2)
        assert x2 == pytest.approx([1.5, 4.5])
        assert y2 == pytest.approx([21.0, 57.0])


class TestCreateModel:

    @pytest.mark.parametrize(
        "bin_range",
        [(0.0, 2.0), [0.0, 2.0], np.array([0.0, 2.0])],
        ids=["tuple", "list", "array"],
    )
    def test_a_range_sets_the_axis(self, bin_range):
        model = TH1.create_model(bins=4, bin_range=bin_range)
        assert (model.fNbinsX, model.fXLow, model.fXUp) == (4, 0.0, 2.0)

    @pytest.mark.parametrize(
        "bin_range",
        [(2.0, 0.0), (0.0, np.inf), (0.0, 1.0, 2.0)],
        ids=["reversed", "infinite", "three-values"],
    )
    def test_an_invalid_range_raises(self, bin_range):
        with pytest.raises(ValueError):
            TH1.create_model(bins=4, bin_range=bin_range)
