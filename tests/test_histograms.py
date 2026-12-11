"""Unit tests for quickstats.maths.histograms."""
import numpy as np
import pytest

from quickstats.maths.histograms import get_histogram_bins

SAMPLE = np.array([[1, 2], [3, 4], [5, 6]])


class TestHistogramBins:
    """get_histogram_bins returns the bin edges of each dimension of a
    sample whose rows are points."""

    def test_bin_counts_and_bin_edges_per_dimension(self):
        x_edges, y_edges = get_histogram_bins(SAMPLE, bins=[2, [0, 3, 6]], dimensions=2)
        assert x_edges == pytest.approx([1, 3, 5])
        assert y_edges == pytest.approx([0, 3, 6])

    def test_a_range_sets_the_outer_edges_of_its_dimension(self):
        x_edges, y_edges = get_histogram_bins(
            SAMPLE, bins=[2, 2], bin_range=[(0, 8), None], dimensions=2)
        assert x_edges == pytest.approx([0, 4, 8])
        assert y_edges == pytest.approx([2, 4, 6])

    def test_a_one_dimensional_sample(self):
        sample = np.array([0.1, 0.4, 0.9])
        (edges,) = get_histogram_bins(sample, bins=np.int64(2))
        assert edges == pytest.approx([0.1, 0.5, 0.9])
        (edges,) = get_histogram_bins(sample, bins=2, bin_range=[(0, 1)])
        assert edges == pytest.approx([0, 0.5, 1])

    def test_a_sequence_of_coordinate_arrays(self):
        x_edges, y_edges = get_histogram_bins([SAMPLE[:, 0], SAMPLE[:, 1]], bins=[2, 2], dimensions=2)
        assert x_edges == pytest.approx([1, 3, 5])
        assert y_edges == pytest.approx([2, 4, 6])
