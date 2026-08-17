"""Tests for TwoAxis1DPlot's combined legend."""
import matplotlib
matplotlib.use('Agg')

import pandas as pd
import pytest

from quickstats.plots import TwoAxis1DPlot


@pytest.fixture
def frame():
    return pd.DataFrame({'x': [1.0, 2.0, 3.0],
                         'y': [1.0, 4.0, 9.0]})


@pytest.fixture(autouse=True)
def _close():
    yield
    import matplotlib.pyplot as plt
    plt.close('all')


def _legend_texts(ax):
    legend = ax.get_legend()
    if legend is None:
        return []
    return [text.get_text() for text in legend.get_texts()]


class TestCombinedLegend:
    """The combined legend lives on the secondary (topmost) axes so no
    secondary-axis artist paints over it."""

    def test_legend_drawn_on_secondary_axes(self, frame):
        plot = TwoAxis1DPlot({'a': frame, 'b': frame})
        ax1, ax2 = plot.draw('x', 'y',
                             targets_first=['a'], targets_second=['b'])
        assert ax1.get_legend() is None
        assert _legend_texts(ax2) == ['a', 'b']

    def test_legend_order_preserved(self, frame):
        plot = TwoAxis1DPlot({'a': frame, 'b': frame})
        _, ax2 = plot.draw('x', 'y',
                           targets_first=['a'], targets_second=['b'],
                           legend_order=['b', 'a'])
        assert _legend_texts(ax2) == ['b', 'a']
