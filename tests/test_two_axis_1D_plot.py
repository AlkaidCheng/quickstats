"""Tests for TwoAxis1DPlot's combined legend and axis-assignment validation."""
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
                             datasets_first=['a'], datasets_second=['b'])
        assert ax1.get_legend() is None
        assert _legend_texts(ax2) == ['a', 'b']

    def test_legend_order_preserved(self, frame):
        plot = TwoAxis1DPlot({'a': frame, 'b': frame})
        _, ax2 = plot.draw('x', 'y',
                           datasets_first=['a'], datasets_second=['b'],
                           legend_order=['b', 'a'])
        assert _legend_texts(ax2) == ['b', 'a']


class TestDatasetAssignment:
    """A dataset belongs to exactly one axis, once, and must be a dataset of
    the data; a bad assignment raises before anything is drawn instead of
    failing mid-draw on the legend registry or on data access."""

    def test_disjoint_datasets_draw(self, frame):
        plot = TwoAxis1DPlot({'A': frame, 'B': frame})
        ax1, ax2 = plot.draw('x', 'y', ['A'], ['B'])
        assert ax1.lines and ax2.lines

    def test_a_dataset_on_both_axes_raises(self, frame):
        plot = TwoAxis1DPlot({'A': frame, 'B': frame})
        with pytest.raises(ValueError, match='both axes'):
            plot.draw('x', 'y', ['A'], ['A'])

    def test_a_duplicated_dataset_raises(self, frame):
        plot = TwoAxis1DPlot({'A': frame, 'B': frame})
        with pytest.raises(ValueError, match="duplicated dataset.*datasets_first"):
            plot.draw('x', 'y', ['A', 'A'], ['B'])

    def test_the_error_names_the_dataset(self, frame):
        plot = TwoAxis1DPlot({'A': frame, 'B': frame})
        with pytest.raises(ValueError, match="'A'"):
            plot.draw('x', 'y', ['A'], ['A', 'B'])

    def test_an_unknown_dataset_name_raises(self, frame):
        plot = TwoAxis1DPlot({'A': frame, 'B': frame})
        with pytest.raises(ValueError, match="unknown dataset name.*'nope'"):
            plot.draw('x', 'y', ['A'], ['nope'])

    def test_a_single_dataframe_rejects_both_axes_too(self, frame):
        # the lone dataset of single-frame data is addressed by a literal
        # None entry; it may still sit on only one axis
        plot = TwoAxis1DPlot(frame)
        with pytest.raises(ValueError, match='both axes'):
            plot.draw('x', 'y', [None], [None])
