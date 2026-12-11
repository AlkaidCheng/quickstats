"""Unit tests for quickstats.maths.histograms."""
import numpy as np
import pytest

from quickstats.maths.histograms import get_histogram_bin_edges, histogram

SAMPLE = np.array([[1, 2], [3, 4], [5, 6]])


class TestHistogramBinEdges:

    def test_bin_counts_and_bin_edges_per_dimension(self):
        x_edges, y_edges = get_histogram_bin_edges(SAMPLE, bins=[2, [0, 3, 6]])
        assert x_edges == pytest.approx([1, 3, 5])
        assert y_edges == pytest.approx([0, 3, 6])

    def test_a_range_sets_the_outer_edges_of_its_dimension(self):
        x_edges, y_edges = get_histogram_bin_edges(
            SAMPLE, bins=[2, 2], bin_range=[(0, 8), None])
        assert x_edges == pytest.approx([0, 4, 8])
        assert y_edges == pytest.approx([2, 4, 6])

    def test_a_one_dimensional_sample(self):
        sample = np.array([0.1, 0.4, 0.9])
        (edges,) = get_histogram_bin_edges(sample, bins=np.int64(2))
        assert edges == pytest.approx([0.1, 0.5, 0.9])
        (edges,) = get_histogram_bin_edges(sample, bins=2, bin_range=[(0, 1)])
        assert edges == pytest.approx([0, 0.5, 1])

    def test_a_sequence_of_coordinate_arrays(self):
        x_edges, y_edges = get_histogram_bin_edges([SAMPLE[:, 0], SAMPLE[:, 1]], bins=[2, 2])
        assert x_edges == pytest.approx([1, 3, 5])
        assert y_edges == pytest.approx([2, 4, 6])


class TestBinnedDatasetErrors:
    """Bin centers with bin contents as weights get the square root of each
    content as its sumw2 error."""

    def test_unsorted_bin_centers(self):
        content, _, errors = histogram(
            np.array([1.5, 0.5, 3.5, 2.5]), weights=np.array([9.0, 4.0, 25.0, 16.0]),
            bins=4, bin_range=(0, 4), evaluate_error=True, error_mode='sumw2')
        assert content == pytest.approx([4, 9, 16, 25])
        assert errors == pytest.approx([2, 3, 4, 5])

    def test_some_bins_missing(self):
        content, _, errors = histogram(
            np.array([0.5, 2.5]), weights=np.array([4.0, 16.0]),
            bins=4, bin_range=(0, 4), evaluate_error=True, error_mode='sumw2', normalize=True)
        assert content == pytest.approx([0.2, 0, 0.8, 0])
        assert errors == pytest.approx([0.1, 0, 0.2, 0])
