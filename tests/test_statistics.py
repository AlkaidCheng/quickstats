"""Unit tests for quickstats.maths.statistics."""
import numpy as np
import pytest

from quickstats.maths.statistics import get_stacked_hist_data

SAMPLE_A = np.array([0.1, 0.4, 0.6, 0.9])
SAMPLE_B = np.array([0.2, 0.3, 0.7])


class TestStackedHistData:

    def test_unmerged_samples_without_weights(self):
        hist_data = get_stacked_hist_data([SAMPLE_A, SAMPLE_B], bins=2,
                                          bin_range=(0, 1), merge=False)
        assert hist_data['y'][0] == pytest.approx([2 / 7, 2 / 7])
        assert hist_data['y'][1] == pytest.approx([2 / 7, 1 / 7])
