"""Tests for HistogramPlot's input forms."""
import matplotlib
matplotlib.use('Agg')

import numpy as np
import pytest

from quickstats.concepts import Histogram1D, StackedHistogram
from quickstats.plots import HistogramPlot


EDGES = np.linspace(0.0, 10.0, 11)


def _hist(content):
    return Histogram1D(bin_content=np.asarray(content, dtype=float), bin_edges=EDGES)


@pytest.fixture(autouse=True)
def _close():
    yield
    import matplotlib.pyplot as plt
    plt.close('all')


class TestInputForms:
    """The three documented input forms all draw with defaults."""

    def test_single_unnamed_histogram_draws(self):
        ax = HistogramPlot(_hist(np.full(10, 5.0))).draw()
        assert len(ax.patches) > 0

    def test_named_histograms_draw(self):
        ax = HistogramPlot({'a': _hist(np.full(10, 5.0)),
                            'b': _hist(np.full(10, 3.0))}).draw()
        assert len(ax.patches) > 0

    def test_stacked_histogram_draws_with_per_component_colors(self):
        stack = StackedHistogram({'s1': _hist(np.full(10, 3.0)),
                                  's2': _hist(np.full(10, 2.0))})
        ax = HistogramPlot({'stk': stack}).draw()
        facecolors = {patch.get_facecolor() for patch in ax.patches}
        assert len(facecolors) >= 2

    def test_a_user_stacked_key_does_not_collide(self):
        stack = StackedHistogram({'s1': _hist(np.full(10, 3.0)),
                                  's2': _hist(np.full(10, 2.0))})
        plot = HistogramPlot({'stk': stack},
                             styles={'hist': {'stacked': False}})
        ax = plot.draw()
        assert len(ax.patches) > 0
