"""Tests for TestStatisticDistributionPlot's quantile-line styling."""
import matplotlib
matplotlib.use('Agg')

import numpy as np
import pytest
import matplotlib.pyplot as plt

from quickstats.plots import TestStatisticDistributionPlot as DistributionPlot


def make_data():
    rng = np.random.default_rng(1)
    null = np.abs(rng.normal(size=200))
    alt = np.abs(rng.normal(size=200))
    return {
        'null': {'teststat': null, 'weight': np.ones(200), 'size': 200},
        'alt': {'teststat': alt, 'weight': np.ones(200), 'size': 200},
        'observed': {'teststat': 1.0},
        'expected': {'teststat': [1.0, 1.5, 2.0, 0.25, 0.5]},
    }


@pytest.fixture
def data():
    return make_data()


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close('all')


class TestQuantileStyles:
    """The line extent derives from the ymax parameter via setdefault, so a
    user 'quantile' styles entry may carry ymin/ymax without colliding."""

    def test_a_user_ymax_does_not_collide_and_wins(self, data):
        plot = DistributionPlot(data, styles={'quantile': {'ymax': 0.5}})
        ax = plot.draw_frame()
        handles = plot.draw_quantiles(ax, data)
        assert handles
        for handle in handles.values():
            assert tuple(handle.get_ydata()) == (0, 0.5)

    def test_the_default_extent_is_unchanged(self, data):
        plot = DistributionPlot(data)
        ax = plot.draw_frame()
        handles = plot.draw_quantiles(ax, data)
        for key, handle in handles.items():
            assert tuple(handle.get_ydata()) == (0, 0.7)
            # only the m2sigma line escapes clipping
            assert handle.get_clip_on() is (key != 'm2sigma')
