"""Unit tests for quickstats.maths.statistics."""
import numpy as np
import pytest

from quickstats.maths.statistics import (
    get_hist_comparison_data, get_stacked_hist_data, histogram, histogram2d,
)

SAMPLE_A = np.array([0.1, 0.4, 0.6, 0.9])
SAMPLE_B = np.array([0.2, 0.3, 0.7])


def test_hist_comparison_difference():
    reference = {'x': np.array([0.25, 0.75]), 'y': np.array([1.0, 2.0])}
    target = {'x': np.array([0.25, 0.75]), 'y': np.array([2.0, 5.0])}
    comparison = get_hist_comparison_data(reference, target, mode='difference')
    assert comparison['y'] == pytest.approx([1.0, 3.0])


class TestBinRange:

    x = np.array([0.5, 1.5, 2.5])
    edges = np.array([0.0, 1.0, 2.0, 3.0])

    @pytest.mark.parametrize("bin_range", [(3, 0), (0, 1, 3)])
    def test_a_range_that_is_not_an_ordered_pair_raises_with_bin_edges(self, bin_range):
        with pytest.raises(ValueError, match="range"):
            histogram(self.x, bins=self.edges, bin_range=bin_range,
                      underflow=True, overflow=True)
        with pytest.raises(ValueError, match="range"):
            histogram2d(self.x, self.x, bins=[self.edges, self.edges],
                        bin_range=[bin_range, None], underflow=True, overflow=True)


class TestStackedHistData:

    def test_unmerged_samples_without_weights(self):
        hist_data = get_stacked_hist_data([SAMPLE_A, SAMPLE_B], bins=2,
                                          bin_range=(0, 1), merge=False)
        assert hist_data['y'][0] == pytest.approx([2 / 7, 2 / 7])
        assert hist_data['y'][1] == pytest.approx([2 / 7, 1 / 7])

    def test_merged_samples_with_unit_weights_for_none(self):
        weights = [np.array([1.0, 2.0, 1.0, 1.0]), None]
        hist_data = get_stacked_hist_data([SAMPLE_A, SAMPLE_B], weights=weights,
                                          bins=2, bin_range=(0, 1))
        assert hist_data['y'] == pytest.approx([5 / 8, 3 / 8])

    @pytest.mark.parametrize('merge', [True, False])
    def test_one_weights_entry_per_sample(self, merge):
        with pytest.raises(ValueError):
            get_stacked_hist_data([SAMPLE_A, SAMPLE_B], weights=[np.ones(4)],
                                  bins=2, bin_range=(0, 1), merge=merge)
